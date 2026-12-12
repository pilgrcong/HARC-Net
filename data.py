"""Portable paired RGB data and deterministic per-image augmentation.

CSV image paths are relative to the project root, never the working directory.
``train`` is the parent view of ``inner`` and ``outer``; pass either
``(train, val)`` or ``(inner, outer, val)`` to ``validate_disjoint``.
Exact-content checks catch byte copies and differently encoded identical RGB
pixels; they cannot certify that different pictures depict different scenes.
"""

from __future__ import annotations

import csv
import hashlib
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
ImageRecord = dict[str, Any]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_fingerprint(path: str | Path) -> dict[str, Any]:
    """Hash both the stored file and its decoded, shape-qualified RGB pixels."""
    path = Path(path)
    with Image.open(path) as image:
        if image.format not in {"JPEG", "PNG"}:
            raise ValueError(f"Unsupported image format {image.format}: {path}")
        rgb = image.convert("RGB")
        width, height = rgb.size
        digest = hashlib.sha256()
        digest.update(f"RGB:{width}x{height}:".encode("ascii"))
        digest.update(rgb.tobytes())
        image_format = image.format
    return {"file_sha256": sha256_file(path), "rgb_sha256": digest.hexdigest(),
            "width": width, "height": height, "format": image_format,
            "bytes": path.stat().st_size}


def _manifest_path_and_root(manifest: str | Path, project_root: str | Path | None):
    root = Path(project_root).expanduser().resolve() if project_root is not None else None
    path = Path(manifest).expanduser()
    if not path.is_absolute():
        path = (root or ROOT) / path
    path = path.resolve()
    if root is None:
        # Supports relocation even when this module is imported from elsewhere.
        if path.parent.name == "manifests" and path.parents[2].name == "data":
            root = path.parents[3]
        else:
            root = ROOT
    return path, root


def _resolve_image(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _check_records(records: Sequence[Mapping[str, Any]], root: Path) -> list[ImageRecord]:
    result: list[ImageRecord] = []
    seen_inputs: set[str] = set()
    seen_targets: set[str] = set()
    seen_names: set[str] = set()
    for entry in records:
        row = dict(entry)
        for role in ("input", "target"):
            value = str(row.get(role) or "").strip()
            if not value:
                raise ValueError(f"Image record is missing {role}: {entry}")
            path = _resolve_image(value, root)
            if not path.is_file():
                raise FileNotFoundError(f"Missing {role} image: {path}")
            row[role] = str(path)
        if Path(row["input"]).name != Path(row["target"]).name:
            raise ValueError(f"Paired basenames differ: {row['input']} vs {row['target']}")
        name = str(row.get("name") or Path(row["input"]).name).strip()
        if name != Path(row["input"]).name:
            raise ValueError(f"Name must equal paired basename: {name}")
        if row["input"] in seen_inputs or row["target"] in seen_targets or name in seen_names:
            raise ValueError(f"Duplicate input, target or name within manifest: {name}")
        seen_inputs.add(row["input"])
        seen_targets.add(row["target"])
        seen_names.add(name)
        row["name"] = name
        # Scope fallback identifiers by the physical input directory. A shared
        # basename alone does not identify the same scene across datasets.
        row["scene_id"] = str(row.get("scene_id") or f"{Path(row['input']).parent}:{Path(name).stem}").strip()
        result.append(row)
    if not result:
        raise ValueError("Manifest must not be empty")
    return result


def load_manifest(manifest: str | Path, project_root: str | Path | None = None) -> list[ImageRecord]:
    path, root = _manifest_path_and_root(manifest, project_root)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"input", "target"}.issubset(reader.fieldnames):
            raise ValueError(f"CSV requires input,target columns: {path}")
        rows = []
        for line, entry in enumerate(reader, start=2):
            if not any(str(value or "").strip() for value in entry.values()):
                continue
            row = dict(entry)
            row.update(source=str(path), row=line)
            rows.append(row)
    return _check_records(rows, root)


def _get_records(manifest, project_root=None) -> list[ImageRecord]:
    if isinstance(manifest, (str, Path)):
        return load_manifest(manifest, project_root)
    return _check_records(manifest, Path(project_root).resolve() if project_root else ROOT)


def validate_disjoint(*manifests, project_root=None, verify_content: bool = True) -> dict[str, int]:
    """Reject scene/path/byte/RGB leakage across mutually exclusive views.

    Accepts ``validate_disjoint(inner, outer, val)`` or a named mapping. Copies
    within a split are allowed; duplicate-connected groups must stay together.
    ``train`` with its ``inner``/``outer`` subset is a parent-view misuse and
    produces an explicit error rather than claiming the data is corrupted.
    """
    if len(manifests) == 1 and isinstance(manifests[0], Mapping):
        named = list(manifests[0].items())
    elif len(manifests) == 1 and isinstance(manifests[0], Sequence) and not isinstance(manifests[0], (str, Path)):
        named = [(Path(p).stem, p) for p in manifests[0]]
    else:
        named = [(Path(p).stem if isinstance(p, (str, Path)) else f"split_{i}", p)
                 for i, p in enumerate(manifests)]
    if len(named) < 2:
        raise ValueError("At least two mutually exclusive split manifests are required")
    labels = [str(label) for label, _ in named]
    if len(set(labels)) != len(labels):
        raise ValueError("Split labels must be unique")
    if "train" in labels and {"inner", "outer"}.intersection(labels):
        raise ValueError("train is the parent view of inner/outer; use (train,val) or (inner,outer,val)")
    owners: dict[tuple[str, str], tuple[str, str]] = {}
    fingerprint_cache: dict[str, dict[str, Any]] = {}
    counts = {}
    for label, manifest in named:
        label = str(label)
        records = _get_records(manifest, project_root)
        counts[label] = len(records)
        for row in records:
            keys = [("scene", row["scene_id"], row["input"])]
            for role in ("input", "target"):
                path = row[role]
                keys.append(("path", path, path))
                if verify_content:
                    if path not in fingerprint_cache:
                        fingerprint_cache[path] = image_fingerprint(path)
                    fp = fingerprint_cache[path]
                    keys.extend((kind, fp[f"{kind}_sha256"], path) for kind in ("file", "rgb"))
            for kind, value, path in keys:
                old_label, old_path = owners.setdefault((kind, value), (label, path))
                if old_label != label:
                    raise ValueError(f"{kind} leakage between {old_label} and {label}: {old_path} == {path}")
    return counts


def _read_rgb(path: str) -> torch.Tensor:
    with Image.open(path) as image:
        if image.format not in {"PNG", "JPEG"}:
            raise ValueError(f"Only JPEG/PNG supported: {path}")
        array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class PairedImageDataset(Dataset):
    """Aligned RGB float tensors in [0,1], with reproducible paired D4/crop.

    ``set_epoch`` must be called before workers start; do not use persistent
    workers across epochs. The transform consumes no global RNG. None/0 crop
    preserves native dimensions; no interpolation or resizing is performed.
    Images smaller than the requested training crop are padded jointly at the
    right/bottom, using the original DEA reflect/replicate padding rule.
    """
    def __init__(self, manifest, project_root=None, crop_size=256, augment=True):
        self.records = _get_records(manifest, project_root)
        if crop_size is not None and (not isinstance(crop_size, int) or isinstance(crop_size, bool) or crop_size < 0):
            raise ValueError("crop_size must be a nonnegative integer or None")
        self.crop_size = crop_size or None
        self.augment = bool(augment)
        self.epoch = 0
        self.seed = 42

    def set_epoch(self, epoch: int, seed: int = 42):
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        self.epoch, self.seed = epoch, seed
        return self

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        x, y = _read_rgb(row["input"]), _read_rgb(row["target"])
        if x.shape != y.shape:
            raise ValueError(f"Paired shapes differ for {row['name']}: {tuple(x.shape)} vs {tuple(y.shape)}")
        if self.augment or self.crop_size is not None:
            key = f"{self.seed}\0{self.epoch}\0{index}\0{row['scene_id']}\0{row['name']}".encode("utf-8")
            rng = random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))
            if self.augment:
                if rng.random() < 0.5:
                    x, y = x.flip(-1), y.flip(-1)
                if rng.random() < 0.5:
                    x, y = x.flip(-2), y.flip(-2)
                if rng.random() < 0.5:
                    x, y = x.transpose(-2, -1), y.transpose(-2, -1)
            if self.crop_size is not None:
                h, w = x.shape[-2:]
                c = self.crop_size
                pad_h, pad_w = max(0, c - h), max(0, c - w)
                if pad_h or pad_w:
                    mode = "reflect" if pad_h < h and pad_w < w else "replicate"
                    padding = (0, pad_w, 0, pad_h)
                    x = F.pad(x.unsqueeze(0), padding, mode=mode).squeeze(0)
                    y = F.pad(y.unsqueeze(0), padding, mode=mode).squeeze(0)
                    h, w = x.shape[-2:]
                top = rng.randrange(h - c + 1) if h > c else 0
                left = rng.randrange(w - c + 1) if w > c else 0
                x, y = x[:, top:top+c, left:left+c], y[:, top:top+c, left:left+c]
        return x.contiguous(), y.contiguous(), row["name"]
