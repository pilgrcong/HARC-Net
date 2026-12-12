"""Copy/audit local EUVP, group exact duplicates, and write portable manifests.

Example initial setup::
    python prepare_data.py --source /path/to/EUVP \
      --preferred-inner /path/to/verified/inner.csv \
      --preferred-outer /path/to/verified/outer.csv

Subsequent ``python prepare_data.py`` audits only this project's local data and
uses its saved membership. No other project is needed after the first setup.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data import image_fingerprint, sha256_file, validate_disjoint

ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EXPECTED_COUNTS = {"train": 1985, "test": 200}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def physical_copy(source: Path, destination: Path) -> dict:
    """Idempotent byte-verified copy, refusing to overwrite different data."""
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must be separate, non-nested directories")
    if not source.is_dir():
        raise FileNotFoundError(source)
    if destination.exists() and any(p.is_symlink() for p in destination.rglob("*")):
        raise ValueError("Destination contains a symlink; a physical dataset copy is required")
    source_paths = sorted(source.rglob("*"))
    if any(p.is_symlink() for p in source_paths):
        raise ValueError("Source symlinks are not accepted by the verified physical-copy procedure")
    file_proofs, copied_files, copied_bytes = [], 0, 0
    for path in source_paths:
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if not path.is_file():
            raise ValueError(f"Unsupported source entry: {path}")
        digest = sha256_file(path)
        size = path.stat().st_size
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if not target.is_file() or target.is_symlink() or sha256_file(target) != digest:
                raise ValueError(f"Existing destination differs; refusing overwrite: {target}")
        else:
            with path.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            copied_files += 1
            copied_bytes += size
        if sha256_file(target) != digest or target.stat().st_size != size:
            raise ValueError(f"Copy verification failed: {relative}")
        # Establish that the source was stable while it was copied.
        if sha256_file(path) != digest:
            raise ValueError(f"Source changed during copy: {relative}")
        file_proofs.append({"path": relative.as_posix(), "bytes": size, "sha256": digest})
    content = hashlib.sha256(json.dumps(file_proofs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"passed": True, "physical_copy": True, "source": str(source),
            "destination": str(destination), "source_files": len(file_proofs),
            "source_bytes": sum(p["bytes"] for p in file_proofs),
            "copied_files_this_invocation": copied_files, "copied_bytes_this_invocation": copied_bytes,
            "all_source_bytes_verified": True, "source_unchanged_during_copy": True,
            "content_inventory_sha256": content, "files": file_proofs}


def discover_pairs(project_root: Path, split: str, expected_count: int | None = None) -> list[dict]:
    count = EXPECTED_COUNTS[split] if expected_count is None else expected_count
    directory = project_root / "data" / "EUVP" / split
    inputs, targets = directory / f"input-{count}", directory / f"gt-{count}"
    maps = []
    for path in (inputs, targets):
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f"Missing or symbolic dataset directory: {path}")
        entries = sorted(path.iterdir())
        if any(not p.is_file() or p.is_symlink() or p.suffix.lower() not in IMAGE_SUFFIXES for p in entries):
            raise ValueError(f"Unexpected entry/symlink in image directory: {path}")
        maps.append({p.name: p for p in entries})
    if len(maps[0]) != count or len(maps[1]) != count or maps[0].keys() != maps[1].keys():
        raise ValueError(f"{split} requires {count} exact basename pairs; input={len(maps[0])}, target={len(maps[1])}")
    return [{"name": name,
             "input": maps[0][name].relative_to(project_root).as_posix(),
             "target": maps[1][name].relative_to(project_root).as_posix(),
             "scene_id": f"EUVP_{split}_{Path(name).stem}"}
            for name in sorted(maps[0])]


def content_inventory(project_root: Path, rows: list[dict]) -> dict:
    inventory = {}
    for row in rows:
        shapes = []
        for role in ("input", "target"):
            relative = row[role]
            if relative not in inventory:
                inventory[relative] = image_fingerprint(project_root / relative)
            fp = inventory[relative]
            shapes.append((fp["width"], fp["height"]))
        if shapes[0] != shapes[1]:
            raise ValueError(f"Pair dimensions differ: {row['name']} {shapes}")
        if "/test/" in row["input"] and shapes[0] != (256, 256):
            raise ValueError(f"Expected test native 256x256, refusing resize: {row['name']} {shapes[0]}")
    return inventory


def duplicate_groups(rows: list[dict], inventory: dict) -> list[list[str]]:
    """Connected components of shared file bytes OR shared decoded RGB pixels."""
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    owners = {}
    for i, row in enumerate(rows):
        for role in ("input", "target"):
            fp = inventory[row[role]]
            for key in ("file_sha256", "rgb_sha256"):
                owner = owners.setdefault((key, fp[key]), i)
                union(i, owner)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row["name"])
    return sorted((sorted(names) for names in groups.values()), key=lambda names: names[0])


def cross_content_leaks(train: list[dict], val: list[dict], inventory: dict) -> list[dict]:
    lookup = {}
    for row in train:
        for role in ("input", "target"):
            for key in ("file_sha256", "rgb_sha256"):
                lookup.setdefault((key, inventory[row[role]][key]), []).append(row[role])
    leaks = []
    for row in val:
        for role in ("input", "target"):
            for key in ("file_sha256", "rgb_sha256"):
                earlier = lookup.get((key, inventory[row[role]][key]))
                if earlier:
                    leaks.append({"kind": key, "train": earlier, "test": row[role]})
    return leaks


def grouped_split(groups: list[list[str]], inner_ratio: float, seed: int) -> tuple[list[str], list[str]]:
    """Seeded group-level subset sum; exact requested counts when feasible."""
    if not 0 < inner_ratio < 1:
        raise ValueError("inner ratio must lie strictly between 0 and 1")
    ordered = [list(g) for g in groups]
    random.Random(seed).shuffle(ordered)
    total = sum(map(len, ordered))
    inner_goal = round(total * inner_ratio)
    outer_goal = total - inner_goal
    cap = min(total, outer_goal + max(map(len, ordered)))
    # Parent links preserve the first deterministic subset attaining each sum.
    reachable = {0: None}
    for i, group in enumerate(ordered):
        additions = {}
        for subtotal in list(reachable):
            new = subtotal + len(group)
            if new <= cap and new not in reachable and new not in additions:
                additions[new] = (subtotal, i)
        reachable.update(additions)
        if outer_goal in reachable:
            break
    selected = min(reachable, key=lambda n: (abs(n - outer_goal), n))
    selected_ids = set()
    while selected:
        previous, group_id = reachable[selected]
        selected_ids.add(group_id)
        selected = previous
    inner = sorted(name for i, group in enumerate(ordered) if i not in selected_ids for name in group)
    outer = sorted(name for i, group in enumerate(ordered) if i in selected_ids for name in group)
    if not inner or not outer:
        raise ValueError("Duplicate groups prevent a nonempty inner/outer split")
    return inner, outer


def _validate_membership(membership: dict, groups: list[list[str]], names: set[str]):
    inner, outer = membership.get("inner", []), membership.get("outer", [])
    if len(set(inner)) != len(inner) or len(set(outer)) != len(outer):
        raise ValueError("Repeated membership names")
    if set(inner).intersection(outer) or set(inner).union(outer) != names:
        raise ValueError("Membership must partition every training pair exactly once")
    if not inner or not outer:
        raise ValueError("Both training subsets must be nonempty")
    for group in groups:
        if set(group).intersection(inner) and set(group).intersection(outer):
            raise ValueError(f"Duplicate-connected group crosses inner/outer: {group}")


def _preferred_membership(inner_path: Path, outer_path: Path) -> dict:
    result = {"provenance": {"type": "independently_reverified_previous_membership", "manifests": {}}}
    for split, path in (("inner", inner_path), ("outer", outer_path)):
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"input", "target"}.issubset(reader.fieldnames):
                raise ValueError(f"Preferred CSV lacks input,target: {path}")
            names = []
            for row in reader:
                name = Path(row["input"]).name
                if name != Path(row["target"]).name:
                    raise ValueError(f"Preferred pair basenames differ: {path}")
                names.append(name)
        result[split] = sorted(names)
        result["provenance"]["manifests"][split] = {"path_at_initial_setup": str(path.resolve()), "sha256": sha256_file(path)}
    return result


def write_manifest(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=["input", "target", "name", "scene_id"])
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def prepare(project_root: Path = ROOT, source: Path | None = None, seed: int = 42,
            inner_ratio: float = 0.8, preferred_inner: Path | None = None,
            preferred_outer: Path | None = None) -> dict:
    project_root = Path(project_root).resolve()
    if not 0 < inner_ratio < 1:
        raise ValueError("inner ratio must lie strictly between 0 and 1")
    if bool(preferred_inner) != bool(preferred_outer):
        raise ValueError("Both preferred inner and outer manifests must be provided together")
    local = project_root / "data" / "EUVP"
    if source is not None:
        copy_receipt = physical_copy(Path(source), local)
        atomic_json(project_root / "reports" / "data_copy.json", copy_receipt)
    else:
        copy_file = project_root / "reports" / "data_copy.json"
        copy_receipt = json.loads(copy_file.read_text()) if copy_file.exists() else None
    train = discover_pairs(project_root, "train")
    val = discover_pairs(project_root, "test")
    inventory = content_inventory(project_root, train + val)
    leaks = cross_content_leaks(train, val, inventory)
    if leaks:
        atomic_json(project_root / "reports" / "data_leak_failure.json",
                    {"passed": False, "leaks": leaks, "train_test_membership_changed": False})
        raise ValueError(f"Found {len(leaks)} exact-content train/test overlaps; membership was not changed")
    groups = duplicate_groups(train, inventory)
    all_names = {r["name"] for r in train}
    membership_path = local / "split_membership.json"
    reason = None
    candidate = None
    if preferred_inner is not None:
        candidate = _preferred_membership(Path(preferred_inner), Path(preferred_outer))
    elif membership_path.exists():
        previous = json.loads(membership_path.read_text(encoding="utf-8"))
        if previous.get("seed") == seed and previous.get("inner_ratio") == inner_ratio:
            candidate = previous
        else:
            reason = "Requested seed/ratio differs from saved membership; rebuilt by duplicate groups"
    if candidate is not None:
        try:
            _validate_membership(candidate, groups, all_names)
            requested_inner = round(len(train) * inner_ratio)
            if len(candidate["inner"]) != requested_inner:
                raise ValueError("Preferred/saved membership count differs from requested ratio")
        except ValueError as exc:
            reason = f"Preferred/saved membership rejected: {exc}; rebuilt by duplicate groups"
            candidate = None
    reused = candidate is not None
    if candidate is None:
        inner, outer = grouped_split(groups, inner_ratio, seed)
        candidate = {"inner": inner, "outer": outer,
                     "provenance": {"type": "seeded_duplicate_group_subset_sum"}}
    candidate.update(schema_version=1, seed=seed, inner_ratio=inner_ratio)
    _validate_membership(candidate, groups, all_names)
    inventory_hash = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    candidate["local_image_inventory_sha256"] = inventory_hash
    atomic_json(membership_path, candidate)
    row_lookup = {r["name"]: r for r in train}
    by_split = {"train": train, "inner": [row_lookup[n] for n in sorted(candidate["inner"])],
                "outer": [row_lookup[n] for n in sorted(candidate["outer"])], "val": val}
    paths = {s: local / "manifests" / f"{s}.csv" for s in by_split}
    for split, rows in by_split.items():
        write_manifest(paths[split], rows)
    exclusive_counts = validate_disjoint({s: paths[s] for s in ("inner", "outer", "val")}, project_root=project_root)
    train_test_counts = validate_disjoint({s: paths[s] for s in ("train", "val")}, project_root=project_root)
    duplicate_details = []
    for names in groups:
        if len(names) <= 1:
            continue
        fingerprints = {n: {r: inventory[row_lookup[n][r]] for r in ("input", "target")} for n in names}
        group_sha = hashlib.sha256(json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        duplicate_details.append({"names": names, "split": "inner" if names[0] in candidate["inner"] else "outer",
                                  "group_sha256": group_sha, "fingerprints": fingerprints})
    formats = Counter(fp["format"] for fp in inventory.values())
    resolutions = Counter(f"{fp['width']}x{fp['height']}" for fp in inventory.values())
    copy_matches = None
    if copy_receipt is not None:
        copy_matches = all((local / proof["path"]).is_file() and
                           not (local / proof["path"]).is_symlink() and
                           sha256_file(local / proof["path"]) == proof["sha256"]
                           for proof in copy_receipt["files"])
        if not copy_matches:
            raise ValueError("Local data no longer matches original physical-copy receipt")
    report = {
        "schema_version": 1, "passed": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root_at_audit": str(project_root), "dataset_root": "data/EUVP",
        "seed": seed, "inner_ratio": inner_ratio, "counts": {s: len(rows) for s, rows in by_split.items()},
        "all_training_pairs_used_once": True, "test_membership_changed": False,
        "fixed_membership_reused": reused, "membership_rebuild_reason": reason,
        "membership_provenance": candidate["provenance"],
        "manifests": {s: {"path": p.relative_to(project_root).as_posix(), "sha256": sha256_file(p)} for s, p in paths.items()},
        "split_membership_sha256": sha256_file(membership_path),
        "image_inventory_sha256": inventory_hash,
        "images": len(inventory), "image_bytes": sum(fp["bytes"] for fp in inventory.values()),
        "formats": dict(formats), "resolutions": dict(resolutions), "resized": False,
        "resolutions_by_view": {split: dict(Counter(
            f"{inventory[r['input']]['width']}x{inventory[r['input']]['height']}" for r in rows))
            for split, rows in by_split.items()},
        "physical_copy": bool(copy_receipt and copy_receipt["physical_copy"]),
        "physical_copy_matches_receipt": copy_matches,
        "copied_source_bytes": copy_receipt["source_bytes"] if copy_receipt else None,
        "no_dataset_symlinks": not any(p.is_symlink() for p in local.rglob("*")),
        "disjoint_checks": {"inner_outer_val": exclusive_counts, "train_val": train_test_counts,
                            "file_sha256": True, "decoded_rgb_sha256": True, "cross_role_content": True},
        "duplicates": {"training_groups": len(groups), "duplicate_groups": len(duplicate_details),
                       "largest_group": max(map(len, groups)), "all_groups_kept_on_one_side": True,
                       "groups": duplicate_details},
        "scene_identity_limit": "Identifiers and exact content checks do not prove visually distinct scenes",
        "runtime_external_project_dependencies": [],
        "augmentation": {"paired": True, "operations": ["horizontal_flip", "vertical_flip", "transpose", "crop"],
                         "small_image_padding": "DEA right/bottom reflect; replicate only if reflection is invalid",
                         "training_320x240_to_256crop": "pad the 240 dimension by 16 then crop; no resize",
                         "per_seed_epoch_index_scene_name": True, "global_rng_consumed": False,
                         "set_epoch_before_workers": True, "persistent_workers": False}
    }
    if not report["no_dataset_symlinks"]:
        raise ValueError("Dataset contains a symlink")
    atomic_json(project_root / "reports" / "data_image_inventory.json", inventory)
    atomic_json(project_root / "reports" / "data_prepare.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, help="Physically copy this EUVP directory before local audit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratio", type=float, default=0.8, help="Fraction of training pairs assigned to inner")
    parser.add_argument("--preferred-inner", type=Path)
    parser.add_argument("--preferred-outer", type=Path)
    args = parser.parse_args()
    report = prepare(args.project_root, args.source, args.seed, args.ratio, args.preferred_inner, args.preferred_outer)
    print(json.dumps({"passed": report["passed"], "counts": report["counts"],
                      "duplicate_groups": report["duplicates"]["duplicate_groups"],
                      "fixed_membership_reused": report["fixed_membership_reused"],
                      "physical_copy": report["physical_copy"],
                      "report": str(args.project_root.resolve() / "reports" / "data_prepare.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
