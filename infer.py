"""Native-resolution checkpoint inference; paired metrics and UIEB-best-only U45."""
from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from config import ROOT, load_config, resolve_path
from data import PairedImageDataset
from evaluate import extract_model_state
from metrics import Evaluator, atomic_json, file_sha256, json_safe, save_prediction_png
from models import TRLCModel


DATASET_KEYS = {"EUVP", "UIEB", "LSUI", "U45"}
MODEL_DEFAULTS = {"base_dim": 32, "num_heads": 4, "regional_grid": 8, "ablation": "full"}


def get_dataset_spec(name):
    """Import the portable project registry only when the CLI needs it."""
    from datasets import get_dataset_spec as lookup
    return lookup(name)


def _canonical_dataset(value):
    text = str(value).strip().upper()
    aliases = {"EUVP-200": "EUVP", "EUVP_200": "EUVP"}
    text = aliases.get(text, text)
    return text if text in DATASET_KEYS else None


def stored_config(checkpoint):
    if not isinstance(checkpoint, Mapping):
        return None
    metadata = checkpoint.get("metadata")
    configs = [checkpoint.get("config"), metadata.get("config") if isinstance(metadata, Mapping) else None]
    configs = [dict(c) for c in configs if isinstance(c, Mapping)]
    model_configs = [dict(c["model"]) for c in configs if isinstance(c.get("model"), Mapping)]
    if len(model_configs) > 1 and any(c != model_configs[0] for c in model_configs[1:]):
        raise ValueError("Conflicting model architecture in checkpoint config and metadata.config")
    return next((c for c in configs if isinstance(c.get("model"), Mapping)), configs[0] if configs else None)


def checkpoint_training_dataset(checkpoint, declared=None):
    """Identify training data from metadata, never from the checkpoint filename."""
    candidates = set()
    containers = [checkpoint] if isinstance(checkpoint, Mapping) else []
    metadata = checkpoint.get("metadata") if containers else None
    if isinstance(metadata, Mapping):
        containers.append(metadata)
    for container in containers:
        for key in ("trained_dataset", "training_dataset", "checkpoint_dataset"):
            if container.get(key) is not None:
                value = _canonical_dataset(container[key])
                if value:
                    candidates.add(value)
        config = container.get("config")
        data = config.get("data") if isinstance(config, Mapping) else None
        if isinstance(data, Mapping):
            for key in ("dataset", "dataset_name"):
                if data.get(key) is not None:
                    value = _canonical_dataset(data[key])
                    if value:
                        candidates.add(value)
            for key in ("root", "train", "inner", "outer"):
                value = data.get(key)
                if isinstance(value, str):
                    for part in Path(value.replace("\\", "/")).parts:
                        canonical = _canonical_dataset(part)
                        if canonical:
                            candidates.add(canonical)
    if len(candidates) > 1:
        raise ValueError(f"Conflicting training-dataset provenance: {sorted(candidates)}")
    known = next(iter(candidates), None)
    explicit = _canonical_dataset(declared) if declared is not None else None
    if declared is not None and explicit not in DATASET_KEYS - {"U45"}:
        raise ValueError("--trained-dataset must name EUVP, UIEB or LSUI")
    if known and explicit and known != explicit:
        raise ValueError("--trained-dataset cannot override checkpoint provenance")
    return known or explicit, "checkpoint_metadata" if known else "explicit_declaration" if explicit else "unknown"


def checkpoint_epoch(checkpoint):
    if not isinstance(checkpoint, Mapping):
        return None
    metadata = checkpoint.get("metadata")
    for container in [checkpoint, metadata if isinstance(metadata, Mapping) else {}]:
        for key in ("completed_epochs", "epoch"):
            value = container.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
        # TRLC next_epoch is the zero-based index of the next epoch.
        value = container.get("next_epoch")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def validate_u45_checkpoint(checkpoint, path, trained_dataset, provenance, selection=None):
    if trained_dataset != "UIEB":
        raise ValueError("U45 inference requires UIEB-trained weights; unknown/EUVP/LSUI provenance is rejected")
    if selection is not None and selection != "best":
        raise ValueError("U45 permits only the UIEB best checkpoint")
    metadata = checkpoint.get("metadata") if isinstance(checkpoint, Mapping) else None
    containers = [checkpoint, metadata if isinstance(metadata, Mapping) else {}]
    recorded = set()
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        for key in ("checkpoint_selection", "selection"):
            if container.get(key) is not None:
                recorded.add(str(container[key]).lower())
        if isinstance(container.get("is_best"), bool):
            recorded.add("best" if container["is_best"] else "not_best")
        if container.get("purpose") == "preflight" or container.get("checkpoint_not_for_formal_training"):
            raise ValueError("A preflight checkpoint cannot be used as UIEB best for U45")
    if any(value != "best" for value in recorded):
        raise ValueError("Checkpoint metadata says it is not best; a CLI label cannot override this")
    path = Path(path)
    if path.stem.lower() in {"last", "latest", "initial", "safe", "preflight", "interrupted"}:
        raise ValueError("U45 rejects non-best checkpoint filenames, including last.pt")
    if provenance == "checkpoint_metadata":
        if path.name != "best.pt" and "best" not in recorded:
            raise ValueError("U45 requires UIEB best.pt or an explicitly best checkpoint in its metadata")
        recorded_epochs = {checkpoint_epoch(container) for container in containers if isinstance(container, Mapping)}
        recorded_epochs.discard(None)
        if len(recorded_epochs) > 1:
            raise ValueError("Conflicting stored model epochs in checkpoint and metadata")
        epoch = checkpoint_epoch(checkpoint)
        for container in containers:
            best_epoch = container.get("best_epoch") if isinstance(container, Mapping) else None
            if isinstance(best_epoch, int) and not isinstance(best_epoch, bool) and epoch is not None and epoch != best_epoch:
                raise ValueError("Stored model epoch differs from best_epoch; this is not the selected best weight")
    elif provenance != "explicit_declaration" or selection != "best":
        raise ValueError("Weights without provenance require BOTH --trained-dataset UIEB and --checkpoint-selection best")


class UnpairedImageDataset(Dataset):
    """Native RGB tensors in CSV order; there is no fabricated target."""
    def __init__(self, manifest, project_root=ROOT):
        self.manifest = Path(manifest).resolve()
        root = Path(project_root).resolve()
        self.records = []
        names, inputs = set(), set()
        with self.manifest.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"input", "name"}.issubset(reader.fieldnames):
                raise ValueError("Unpaired manifest requires input and name columns")
            for entry in reader:
                value, name = str(entry.get("input") or "").strip(), str(entry.get("name") or "").strip()
                if not value or not name:
                    raise ValueError("Unpaired manifest has an empty input/name")
                path = Path(value)
                path = (path if path.is_absolute() else root / path).resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                if path in inputs or name in names:
                    raise ValueError("Duplicate unpaired input or name")
                if str(entry.get("target") or "").strip():
                    raise ValueError("U45 manifest must not supply a ground-truth target")
                names.add(name); inputs.add(path)
                self.records.append({**entry, "input": str(path), "name": name})
        if not self.records:
            raise ValueError("Empty unpaired inference manifest")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["input"]) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous(), record["name"]


class NativeShapeBatchSampler(Sampler):
    """Contiguous equal-shape batches preserve the complete manifest order."""
    def __init__(self, dataset, batch_size):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("Inference batch_size must be a positive integer")
        self.batches = []
        current, previous = [], None
        for index, record in enumerate(dataset.records):
            with Image.open(record["input"]) as image:
                size = image.size
            if min(size) < 16:
                raise ValueError("TRLC native input height/width must be at least16")
            if record.get("target"):
                with Image.open(record["target"]) as target:
                    if target.size != size:
                        raise ValueError(f"Paired native sizes differ: {record['name']}")
            if current and (previous != size or len(current) == batch_size):
                self.batches.append(current); current = []
            current.append(index); previous = size
        if current:
            self.batches.append(current)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def infer_unpaired(model, loader, output_dir, device):
    """Image-only inference: never constructs metrics or an LPIPS network."""
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise FileExistsError(f"Use a fresh inference directory: {output}")
    predictions = output / "predictions"
    predictions.mkdir(exist_ok=True)
    if any(predictions.iterdir()):
        raise FileExistsError("Prediction directory must be empty")
    records, rows = loader.dataset.records, []
    model.eval()
    with torch.inference_mode():
        for inputs, names in loader:
            inputs = inputs.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=False):
                prediction = model(inputs.float())
            if not isinstance(prediction, torch.Tensor) or prediction.shape != inputs.shape:
                raise ValueError("Inference output must match the native RGB input size")
            for image, name in zip(prediction, names):
                index = len(rows)
                if index >= len(records) or str(name) != records[index]["name"]:
                    raise ValueError("Unpaired loader order/count differs from the manifest")
                record = records[index]
                path = predictions / f"{index:03d}_{Path(record['name']).stem}.png"
                save_prediction_png(image, path)
                rows.append({"index": index, "name": record["name"], "input": record["input"],
                             "input_sha256": file_sha256(record["input"]), "prediction": str(path),
                             "prediction_sha256": file_sha256(path), "width": image.shape[-1], "height": image.shape[-2]})
    if len(rows) != len(records):
        raise ValueError(f"Incomplete inference: expected{len(records)}, generated{len(rows)}")
    csv_path = output / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return {"passed": True, "images": len(rows), "sample_names": [r["name"] for r in rows],
            "prediction_dir": str(predictions), "prediction_manifest": str(csv_path),
            "metrics": {"state": "skipped", "reason": "U45 image-only inference by policy; no paired GT or quality metrics enabled"},
            "metrics_initialized": False, "lpips_initialized": False,
            "skipped_metrics": ["PSNR", "SSIM", "LPIPS", "PCQI", "UIQM", "UCIQE", "NIQE"],
            "protocol": {"native_resolution": True, "resized": False,
                         "prediction_domain": "saved8-bitPNG:round(clamp(rawRGB,0,1)*255)"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=str.upper, choices=sorted(DATASET_KEYS))
    parser.add_argument("--weights", "--checkpoint", dest="weights")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run-dir", help="Read best.pt under this training run")
    group.add_argument("--uieb-run", help="For U45 only: read this UIEB run's best.pt")
    parser.add_argument("--trained-dataset", type=str.upper, choices=["EUVP", "UIEB", "LSUI"],
                        help="Explicit provenance for metadata-free weights; cannot override recorded data")
    parser.add_argument("--checkpoint-selection", choices=["best", "last", "other"],
                        help="Explicit best selection required for metadata-free U45 weights")
    parser.add_argument("--config", help="Fallback architecture/settings; checkpoint architecture takes precedence")
    parser.add_argument("--output", help="Fresh output directory")
    parser.add_argument("--device", help="Default: checkpoint/config training.device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--metrics", action="store_true", help="Paired datasets already compute all4; forbidden for U45")
    args = parser.parse_args(argv)
    if args.dataset == "U45" and args.metrics:
        parser.error("U45 is image-only: --metrics is forbidden")
    if args.uieb_run and args.dataset != "U45":
        parser.error("--uieb-run is only valid for U45")
    if args.weights and (args.run_dir or args.uieb_run):
        parser.error("Choose --weights OR a run directory")
    spec = get_dataset_spec(args.dataset)
    if spec.get("key") != args.dataset:
        raise ValueError("Dataset registry key does not match --dataset")
    if args.dataset == "U45" and (spec.get("paired") or spec.get("trainable")):
        raise ValueError("U45 must be registered as unpaired and non-trainable")
    run = resolve_path(args.uieb_run or args.run_dir or spec["checkpoint_run"]).resolve()
    weights = resolve_path(args.weights).resolve() if args.weights else run / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"No {spec['checkpoint_dataset']} checkpoint found: {weights}; train that dataset first or provide its existing weights")
    # Trusted training checkpoints also contain optimizer and NumPy RNG state.
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    trained_dataset, provenance = checkpoint_training_dataset(checkpoint, args.trained_dataset)
    if args.dataset == "U45":
        validate_u45_checkpoint(checkpoint, weights, trained_dataset, provenance, args.checkpoint_selection)
    config_path = args.config or spec.get("config")
    if config_path is None:
        config_path = get_dataset_spec(spec["checkpoint_dataset"])["config"]
    cfg = load_config(config_path) if config_path else load_config()
    saved = stored_config(checkpoint)
    model_cfg = dict(MODEL_DEFAULTS)
    model_cfg.update(saved["model"] if saved and isinstance(saved.get("model"), Mapping) else cfg["model"])
    settings = saved if saved else cfg
    training, data = settings.get("training", {}), settings.get("data", {})
    device = torch.device(args.device or training.get("device", cfg["training"]["device"]))
    batch_size = args.batch_size if args.batch_size is not None else data.get("validation_batch_size", cfg["data"]["validation_batch_size"])
    workers = args.workers if args.workers is not None else data.get("workers", cfg["data"]["workers"])
    threads = args.cpu_threads if args.cpu_threads is not None else training.get("cpu_threads", cfg["training"].get("cpu_threads", 4))
    if batch_size <= 0 or workers < 0 or threads <= 0:
        parser.error("batch_size/threads must be positive; workers must be nonnegative")
    torch.set_num_threads(threads)
    torch.manual_seed(settings.get("seed", cfg["seed"]))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu")
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = TRLCModel(**model_cfg)
    model.load_state_dict(extract_model_state(checkpoint), strict=True)
    model.to(device).eval()
    manifest = resolve_path(spec["test"] if spec["paired"] else spec["input_csv"]).resolve()
    dataset = (PairedImageDataset(manifest, project_root=ROOT, crop_size=None, augment=False)
               if spec["paired"] else UnpairedImageDataset(manifest))
    if args.dataset == "U45" and len(dataset) != 45:
        raise ValueError(f"U45 requires all45 manifest images, found{len(dataset)}")
    sampler = NativeShapeBatchSampler(dataset, batch_size)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=workers, pin_memory=device.type == "cuda")
    output = (resolve_path(args.output).resolve() if args.output else
              run / "inference" / f"{args.dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}")
    if spec["paired"]:
        # A native-size dataset may have mixed shapes; no resized contact sheet.
        result = Evaluator(device=device, lpips=True).evaluate(model, loader, output, save_images=True, preview_count=0)
        result["metrics"] = {"state": "completed", "names": ["PSNR", "SSIM", "LPIPS", "PCQI"]}
        result["metrics_initialized"] = result["lpips_initialized"] = True
    else:
        result = infer_unpaired(model, loader, output, device)
    result.update(purpose="inference_only", training_started=False, dataset=args.dataset,
                  checkpoint_dataset=trained_dataset, checkpoint_dataset_provenance=provenance,
                  cross_dataset_evaluation=bool(trained_dataset and trained_dataset != args.dataset),
                  checkpoint=str(weights), checkpoint_sha256=file_sha256(weights),
                  checkpoint_epoch=checkpoint_epoch(checkpoint), checkpoint_selection="best" if args.dataset == "U45" else args.checkpoint_selection or weights.stem,
                  model_config=model_cfg, model_config_source="checkpoint" if saved and isinstance(saved.get("model"), Mapping) else "config",
                  model_config_overrides_cli=bool(saved and saved.get("model") != cfg["model"]),
                  manifest=str(manifest), manifest_sha256=file_sha256(manifest),
                  native_resolution=True, resized=False, device=str(device),
                  requested_batch_size=batch_size, shape_batches=len(sampler),
                  actual_batch_sizes=[len(indices) for indices in sampler.batches], all_manifest_images_processed=result["images"] == len(dataset))
    atomic_json(output / "result.json", result)
    import json
    keys = ["purpose", "dataset", "checkpoint_dataset", "checkpoint_epoch", "images", "prediction_dir", "metrics", "native_resolution"]
    keys += [k for k in ("psnr", "ssim", "lpips", "pcqi") if k in result]
    print(json.dumps(json_safe({key: result[key] for key in keys}), ensure_ascii=False, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
