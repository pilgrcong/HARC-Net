#!/usr/bin/env python3
"""Train DEA + TRLC. Default: 500-epoch approximate bilevel optimization.

Use --preflight to run one real paired update and a complete validation, then exit.
The parent isolates CUDA workers so a certified OOM can restart at batch24.
"""
import argparse
from copy import deepcopy
import csv
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from config import ROOT, load_config, resolve_path, training_identity
from datasets import apply_training_dataset, validate_training_dataset, dataset_from_config, DATASETS
from utils import atomic_json, append_jsonl, atomic_checkpoint, cpu_tree, capture_rng, restore_rng
from utils import seed_everything, sha256, source_signature, timestamp, rewrite_csv

OOM_EXIT = 75


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--dataset", choices=DATASETS, help="Select local training data; U45 is rejected because it is inference-only")
    p.add_argument("--output", help="New run directory; defaults to the selected configuration")
    p.add_argument("--device")
    p.add_argument("--batch-size", type=int, help="Override BOTH inner and outer batch sizes")
    p.add_argument("--epochs", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--ablation", choices=["full", "no_local", "single_scale5", "uniform_scales", "fixed_strength"])
    p.add_argument("--mode", choices=["bilevel_gn", "direct", "joint"])
    p.add_argument("--resume", nargs="?", const="auto", help="Resume last.pt/interrupted.pt or an explicit checkpoint")
    p.add_argument("--preflight", action="store_true", help="One paired update + all validation images; never start 500 epochs")
    p.add_argument("--max-steps", type=int, help="Stop after this many NEW paired updates and save a resumable checkpoint")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--oom-resume", action="store_true", help=argparse.SUPPRESS)
    return p


def selected_config(args):
    overrides = {"data": {}, "model": {}, "training": {}, "optimization": {}}
    if args.batch_size is not None:
        overrides["data"].update(batch_size=args.batch_size, outer_batch_size=args.batch_size)
    if args.workers is not None:
        overrides["data"]["workers"] = args.workers
    if args.ablation:
        overrides["model"]["ablation"] = args.ablation
    if args.mode:
        overrides["optimization"]["mode"] = args.mode
    if args.epochs is not None:
        overrides["training"]["epochs"] = args.epochs
    if args.device:
        overrides["training"]["device"] = args.device
    if args.output:
        overrides["training"]["output"] = args.output
    config = load_config(args.config, overrides)
    if args.dataset:
        config = apply_training_dataset(config, args.dataset)
        if args.output:
            config["training"]["output"] = args.output
    validate_training_dataset(config)
    if args.preflight and not args.output:
        config["training"]["output"] = "reports/preflight_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    return config


def register_run(output, config):
    """Only register formal runs; scratch preflights never appear as real training."""
    import fcntl
    directory = ROOT / "runs"
    directory.mkdir(exist_ok=True)
    with (directory / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = directory / "index.json"
        document = json.loads(index.read_text()) if index.exists() else {"runs": []}
        relative = os.path.relpath(output, ROOT)
        if relative.startswith(".."):
            return
        item = {"path": relative, "name": config["experiment"]["name"],
                "dataset": dataset_from_config(config),
                "ablation": config["model"]["ablation"], "mode": config["optimization"]["mode"]}
        document["runs"] = [r for r in document["runs"] if r["path"] != relative] + [item]
        document["updated_at"] = timestamp()
        atomic_json(index, document)


def dataset_signature(datasets, config):
    signature = {"manifests": {}, "images": {}}
    for name in ("inner", "outer", "val"):
        manifest = resolve_path(config["data"][name])
        signature["manifests"][name] = sha256(manifest)
        for row in datasets[name].records:
            for key in ("input", "target"):
                path = Path(row[key]).resolve()
                relative = str(path.relative_to(ROOT))
                if relative not in signature["images"]:
                    signature["images"][relative] = sha256(path)
    return signature


def shuffled_indices(length, epoch, seed, stream=0, cycle=0):
    import torch
    generator = torch.Generator().manual_seed(seed + 1000003 * epoch + 10007 * stream + 97 * cycle)
    return torch.randperm(length, generator=generator).tolist()


def loader_for(dataset, indices, batch_size, workers, seed, device, offset=0):
    import torch
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size,
        sampler=indices[offset * batch_size:], num_workers=workers,
        generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda",
        drop_last=False, persistent_workers=False)


class OuterStream:
    def __init__(self, dataset, config, epoch, device, position=None):
        self.dataset, self.config, self.epoch, self.device = dataset, config, epoch, device
        self.cycle = (position or {}).get("cycle", 0)
        self.batch = (position or {}).get("batch", 0)
        self._build()

    def _build(self):
        seed, data = self.config["seed"], self.config["data"]
        self.dataset.set_epoch(self.epoch * 100000 + self.cycle, seed=seed)
        indices = shuffled_indices(len(self.dataset), self.epoch, seed, stream=1, cycle=self.cycle)
        self.loader = loader_for(self.dataset, indices, data["outer_batch_size"], data["workers"],
                                 seed + 1234 + self.cycle, self.device, self.batch)
        self.iterator = iter(self.loader)

    def next(self):
        try:
            value = next(self.iterator)
        except StopIteration:
            self.cycle += 1
            self.batch = 0
            self._build()
            value = next(self.iterator)
        self.batch += 1
        return value

    def position(self):
        return {"cycle": self.cycle, "batch": self.batch}


def prune_old_predictions(output, latest_epoch, best_epoch, count, images=200):
    """Keep full best/latest outputs and fixed preview samples for older epochs."""
    for directory in (output / "validation").glob("epoch_*"):
        epoch = int(directory.name.split("_")[-1])
        if epoch in (latest_epoch, best_epoch):
            continue
        predictions = directory / "predictions"
        paths = sorted(predictions.glob("*.png"))
        for path in paths[count:]:
            path.unlink()
        atomic_json(directory / "retention.json", {"scores_images": images,
            "retained_prediction_pngs": min(len(paths), count),
            "full_prediction_set_retained": False,
            "note": "All scores were computed from PNG; historical PNGs pruned except fixed samples; full best/latest remain"})


def repair_logs(output, checkpoint):
    """Discard log rows beyond the restored complete optimizer state."""
    if (output / "steps.jsonl").exists():
        rows = [json.loads(line) for line in (output / "steps.jsonl").read_text().splitlines() if line]
        rows = [r for r in rows if r["global_step"] <= checkpoint["global_step"]]
        temporary = output / "steps.jsonl.tmp"
        temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        temporary.replace(output / "steps.jsonl")
    rows = json.loads((output / "metrics.json").read_text()) if (output / "metrics.json").exists() else []
    rows = [r for r in rows if r["epoch"] <= checkpoint["completed_epochs"]]
    atomic_json(output / "metrics.json", rows)
    rewrite_csv(output / "metrics.csv", rows)
    for directory in (output / "validation").glob("epoch_*"):
        if int(directory.name.split("_")[-1]) > checkpoint["completed_epochs"]:
            shutil.rmtree(directory)
    best_epoch = checkpoint.get("best_epoch")
    if best_epoch:
        import torch
        weights = output / "best.pt"
        if not weights.exists():
            raise ValueError("Restored run has no matching best.pt")
        best = torch.load(weights, map_location="cpu", weights_only=False)
        if best.get("completed_epochs") != best_epoch:
            if checkpoint["completed_epochs"] == best_epoch and checkpoint.get("next_step", 0) == 0:
                atomic_checkpoint(weights, checkpoint)
            else:
                raise ValueError("best.pt differs from restored best epoch; recover from the matching archived epoch checkpoint")
        directory = output / "validation" / f"epoch_{best_epoch:04d}"
        source = directory / "predictions"
        if not source.is_dir() or not (directory / "per_image.csv").exists():
            raise ValueError("Restored best epoch lacks its frozen validation predictions")
        with resolve_path(checkpoint["config"]["data"]["val"]).open(newline="") as handle:
            expected_rows = list(csv.DictReader(handle))
        with (directory / "per_image.csv").open(newline="") as handle:
            measured_rows = list(csv.DictReader(handle))
        expected_names = [row.get("name") or Path(row["input"]).name for row in expected_rows]
        if [row["name"] for row in measured_rows] != expected_names:
            raise ValueError("Best per-image CSV is incomplete or differs from the validation manifest")
        expected_pngs = [Path(row["prediction"]).name for row in measured_rows]
        if len(set(expected_pngs)) != len(expected_rows) or set(p.name for p in source.glob("*.png")) != set(expected_pngs):
            raise ValueError("Best prediction pack is incomplete or contains unexpected images")
        for row in measured_rows:
            if sha256(source / Path(row["prediction"]).name) != row["prediction_sha256"]:
                raise ValueError("Best PNG content differs from the measured prediction")
        target = output / "best_predictions"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        shutil.copy2(directory / "per_image.csv", output / "best_per_image.csv")
    else:
        (output / "best.pt").unlink(missing_ok=True)
        (output / "best_per_image.csv").unlink(missing_ok=True)
        if (output / "best_predictions").exists():
            shutil.rmtree(output / "best_predictions")
    return rows


def run_worker(args, config):
    import fcntl
    import torch
    from data import PairedImageDataset, validate_disjoint
    from models import TRLCModel, architecture_metadata
    from losses import L1SSIMLoss, OuterMSELoss
    from metrics import Evaluator
    from engine import split_parameters, step

    output = resolve_path(config["training"]["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another trainer already owns this output directory")
    stop = {"requested": False, "signal": None}
    def request_stop(number, _):
        stop.update(requested=True, signal=number)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.set_num_threads(config["training"]["cpu_threads"])
    device = torch.device(config["training"]["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu for CPU checks")
        torch.cuda.set_device(device)
    seed_everything(config["seed"])
    data = config["data"]
    manifests = {key: resolve_path(data[key]) for key in ("inner", "outer", "val")}
    validate_disjoint(*manifests.values())
    datasets = {key: PairedImageDataset(path, project_root=ROOT,
        crop_size=None if key == "val" else data["crop_size"],
        augment=False if key == "val" else data["augment"]) for key, path in manifests.items()}
    signatures = dataset_signature(datasets, config)
    sources = source_signature(ROOT)
    model = TRLCModel(**config["model"]).to(device)
    metadata = architecture_metadata(model)
    theta, phi = split_parameters(model)
    options = config["optimization"]
    opt_theta = torch.optim.Adam(tuple(model.parameters()) if options["mode"] == "joint" else tuple(theta.values()),
                                 lr=options["learning_rate"], weight_decay=options["weight_decay"])
    opt_phi = None if options["mode"] == "joint" else torch.optim.Adam(tuple(phi.values()),
                lr=options["outer_learning_rate"], weight_decay=options["weight_decay"])
    inner_criterion = L1SSIMLoss(l1=config["loss"]["l1"], ssim=config["loss"]["ssim"]).to(device)
    outer_criterion = OuterMSELoss(weight=config["loss"]["outer_mse_weight"]).to(device)
    # Validate cached metric weights before any optimizer update.
    evaluator = Evaluator(device=str(device), lpips=True)
    validation_loader = torch.utils.data.DataLoader(datasets["val"], batch_size=data["validation_batch_size"],
        shuffle=False, num_workers=data["workers"], drop_last=False,
        generator=torch.Generator().manual_seed(config["seed"] + 555), pin_memory=device.type == "cuda")
    purpose = "preflight" if args.preflight else "training"
    checkpoint = None
    if args.resume:
        if args.resume == "auto":
            resume = output / "interrupted.pt"
            if not resume.exists():
                resume = output / "last.pt"
        else:
            resume = resolve_path(args.resume)
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint.get("format_version") != 1 or checkpoint["purpose"] != purpose:
            raise ValueError("Checkpoint format/purpose mismatch; preflight weights cannot start formal training")
        if checkpoint["source_signature"] != sources or checkpoint["dataset_signature"] != signatures:
            raise ValueError("Checkpoint source or dataset identity changed")
        if training_identity(checkpoint["config"], args.oom_resume) != training_identity(config, args.oom_resume):
            raise ValueError("Training configuration differs from checkpoint")
        if args.oom_resume:
            proof = json.loads((output / "oom.json").read_text())
            if not proof.get("cuda_oom") or proof["batch_size"] != 32 or data["batch_size"] != 24 or checkpoint["next_step"] != 0:
                raise ValueError("Batch change only allowed for certified 32→24 OOM at an epoch boundary")
        model.load_state_dict(checkpoint["model"], strict=True)
        opt_theta.load_state_dict(checkpoint["optimizer_theta"])
        if opt_phi is not None:
            opt_phi.load_state_dict(checkpoint["optimizer_phi"])
        restore_rng(checkpoint["rng"])
        rows = repair_logs(output, checkpoint)
    else:
        if (output / "initial.pt").exists() or (output / "metrics.json").exists():
            raise ValueError("Output already contains training state; use --resume or a new --output")
        rows = []
    epoch_index = checkpoint["next_epoch"] if checkpoint else 0
    next_step = checkpoint["next_step"] if checkpoint else 0
    global_step = checkpoint["global_step"] if checkpoint else 0
    completed_epochs = checkpoint["completed_epochs"] if checkpoint else 0
    best_psnr = checkpoint["best_psnr"] if checkpoint else -math.inf
    best_epoch = checkpoint["best_epoch"] if checkpoint else None
    best_metrics = checkpoint["best_metrics"] if checkpoint else None
    elapsed_before = checkpoint["elapsed_seconds"] if checkpoint else 0.0
    batch_schedule = deepcopy(checkpoint["batch_schedule"]) if checkpoint else []
    if not batch_schedule or batch_schedule[-1]["batch_size"] != data["batch_size"]:
        batch_schedule.append({"from_epoch": epoch_index + 1, "batch_size": data["batch_size"],
                               "outer_batch_size": data["outer_batch_size"], "reason": "cuda_oom" if args.oom_resume else "initial"})
    started, new_steps = time.perf_counter(), 0
    status = {"name": config["experiment"]["name"], "model": "DEA + TRLC", "ablation": config["model"]["ablation"],
              "optimization": options["mode"], "purpose": purpose, "pid": os.getpid(), "state": "preparing",
              "target_epochs": config["training"]["epochs"], "completed_epochs": completed_epochs,
              "epoch": epoch_index + 1, "step": next_step, "global_step": global_step,
              "steps_per_epoch": math.ceil(len(datasets["inner"]) / data["batch_size"]),
              "batch_size": data["batch_size"], "outer_batch_size": data["outer_batch_size"],
              "inner_images": len(datasets["inner"]), "outer_images": len(datasets["outer"]),
              "validation_images": len(datasets["val"]), "best_epoch": best_epoch,
              "best_metrics": best_metrics, "latest_metrics": rows[-1] if rows else None,
              "architecture": metadata, "batch_schedule": batch_schedule, "remaining_seconds": None}
    def write_status(**values):
        status.update(values, updated_at=timestamp(), elapsed_seconds=elapsed_before + time.perf_counter() - started)
        atomic_json(output / "status.json", status)
    def payload(next_epoch, next_batch, position, sums):
        return {"format_version": 1, "purpose": purpose, "config": deepcopy(config),
                "source_signature": sources, "dataset_signature": signatures,
                "model": cpu_tree(model.state_dict()), "optimizer_theta": cpu_tree(opt_theta.state_dict()),
                "optimizer_phi": None if opt_phi is None else cpu_tree(opt_phi.state_dict()),
                "parameter_groups": {"theta": list(theta), "phi": list(phi)}, "architecture": metadata,
                "next_epoch": next_epoch, "next_step": next_batch, "outer_position": position,
                "global_step": global_step, "completed_epochs": completed_epochs,
                "best_psnr": best_psnr, "best_epoch": best_epoch, "best_metrics": best_metrics,
                "rng": capture_rng(), "running_sums": sums,
                "elapsed_seconds": elapsed_before + time.perf_counter() - started, "batch_schedule": batch_schedule}
    atomic_json(output / "config.resolved.json", config)
    atomic_json(output / "architecture.json", metadata)
    atomic_json(output / "data_identity.json", signatures)
    write_status()
    if not checkpoint:
        initial = payload(0, 0, None, None)
        atomic_checkpoint(output / "initial.pt", initial)
        atomic_checkpoint(output / "safe.pt", initial)
    elif args.oom_resume:
        # Invalidate obsolete batch32 partial state before another restart.
        (output / "interrupted.pt").unlink(missing_ok=True)
        boundary = payload(epoch_index, 0, None, None)
        atomic_checkpoint(output / "safe.pt", boundary)
    if not args.preflight:
        register_run(output, config)
    try:
        for epoch in range(epoch_index, config["training"]["epochs"]):
            epoch_start = time.perf_counter()
            datasets["inner"].set_epoch(epoch, seed=config["seed"])
            indices = shuffled_indices(len(datasets["inner"]), epoch, config["seed"])
            offset = next_step if epoch == epoch_index else 0
            inner_loader = loader_for(datasets["inner"], indices, data["batch_size"], data["workers"],
                                      config["seed"] + epoch + 111, device, offset)
            position = checkpoint["outer_position"] if checkpoint and epoch == epoch_index else None
            outer_stream = OuterStream(datasets["outer"], config, epoch, device, position)
            sums = deepcopy(checkpoint["running_sums"]) if checkpoint and epoch == epoch_index and checkpoint["running_sums"] else {"inner_sum": 0.0, "inner_n": 0, "outer_sum": 0.0, "outer_n": 0}
            current_step = offset
            write_status(state="preflight" if args.preflight else "training", epoch=epoch + 1, step=current_step)
            for current_step, batch in enumerate(inner_loader, offset + 1):
                if stop["requested"]:
                    atomic_checkpoint(output / "interrupted.pt", payload(epoch, current_step - 1, outer_stream.position(), sums))
                    write_status(state="paused", step=current_step - 1, global_step=global_step, stop_signal=stop["signal"])
                    return 0
                outer_batch = outer_stream.next()
                inner_gpu = (batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True))
                outer_gpu = (outer_batch[0].to(device, non_blocking=True), outer_batch[1].to(device, non_blocking=True))
                step_start = time.perf_counter()
                values = step(model, inner_criterion, outer_criterion, opt_theta, opt_phi, inner_gpu, outer_gpu, options)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                global_step += 1
                new_steps += 1
                sums["inner_sum"] += values["inner_loss"] * batch[0].shape[0]
                sums["inner_n"] += batch[0].shape[0]
                sums["outer_sum"] += values["outer_loss"] * outer_batch[0].shape[0]
                sums["outer_n"] += outer_batch[0].shape[0]
                record = dict(values, epoch=epoch + 1, step=current_step, global_step=global_step,
                    seconds=time.perf_counter() - step_start, batch_size=batch[0].shape[0],
                    outer_batch_size=outer_batch[0].shape[0], inner_names=list(batch[2]), outer_names=list(outer_batch[2]))
                append_jsonl(output / "steps.jsonl", record)
                write_status(step=current_step, global_step=global_step, inner_loss=values["inner_loss"],
                             outer_loss=values["outer_loss"], gn=values)
                if current_step % config["training"]["log_every"] == 0 or args.preflight:
                    print(f"epoch {epoch+1}/{config['training']['epochs']} step {current_step}/{status['steps_per_epoch']} "
                          f"inner={values['inner_loss']:.6f} outer={values['outer_loss']:.6f} mode={options['mode']}", flush=True)
                if args.preflight:
                    before = checkpoint["global_step"] if checkpoint else 0
                    assert global_step == before + 1
                    validation = evaluator.evaluate(model, validation_loader, output / "validation" / "preflight", save_images=True,
                                                    preview_count=config["training"]["preview_samples"])
                    atomic_checkpoint(output / "preflight.pt", payload(epoch, current_step, outer_stream.position(), sums))
                    result = {"passed": True, "purpose": "preflight_only", "new_paired_steps": 1,
                              "validation_images": validation["images"], "architecture": metadata,
                              "configuration": config, "step": record, "validation": validation,
                              "full_training_started": False, "checkpoint_not_for_formal_training": True,
                              "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
                    atomic_json(output / "preflight.json", result)
                    write_status(state="preflight_passed", latest_metrics=validation)
                    print(json.dumps({"preflight_passed": True, "images": validation["images"], "output": str(output)}, ensure_ascii=False), flush=True)
                    return 0
                if stop["requested"] or (args.max_steps and new_steps >= args.max_steps):
                    atomic_checkpoint(output / "interrupted.pt", payload(epoch, current_step, outer_stream.position(), sums))
                    write_status(state="paused", stop_signal=stop["signal"], stop_reason="max_steps" if args.max_steps else "signal")
                    return 0
            write_status(state="validating")
            validation_dir = output / "validation" / f"epoch_{epoch+1:04d}"
            validation = evaluator.evaluate(model, validation_loader, validation_dir, save_images=True,
                                            preview_count=config["training"]["preview_samples"])
            if validation["images"] != len(datasets["val"]):
                raise ValueError("Validation skipped images")
            measured = {key: float(validation[key]) for key in ("psnr", "ssim", "lpips", "pcqi")}
            row = dict(measured, epoch=epoch + 1, global_step=global_step,
                       train_inner_loss=sums["inner_sum"] / sums["inner_n"],
                       train_outer_loss=sums["outer_sum"] / sums["outer_n"],
                       seconds=time.perf_counter() - epoch_start, batch_size=data["batch_size"],
                       outer_batch_size=data["outer_batch_size"], mode=options["mode"],
                       preview_path=validation.get("preview_path"), per_image_csv=validation["per_image_csv"])
            completed_epochs = epoch + 1
            is_best = measured["psnr"] > best_psnr
            if is_best:
                best_psnr, best_epoch, best_metrics = measured["psnr"], completed_epochs, dict(measured, epoch=completed_epochs)
                best_predictions = output / "best_predictions"
                if best_predictions.exists():
                    shutil.rmtree(best_predictions)
                shutil.copytree(Path(validation["prediction_dir"]), best_predictions)
                shutil.copy2(validation["per_image_csv"], output / "best_per_image.csv")
            rows.append(row)
            atomic_json(output / "metrics.json", rows)
            rewrite_csv(output / "metrics.csv", rows)
            saved = payload(completed_epochs, 0, None, None)
            atomic_checkpoint(output / "last.pt", saved)
            atomic_checkpoint(output / "safe.pt", saved)
            if is_best:
                atomic_checkpoint(output / "best.pt", saved)
            if completed_epochs % config["training"]["save_every"] == 0:
                atomic_checkpoint(output / f"epoch_{completed_epochs:04d}.pt", saved)
            (output / "interrupted.pt").unlink(missing_ok=True)
            if not config["training"]["save_all_epoch_predictions"]:
                prune_old_predictions(output, completed_epochs, best_epoch, config["training"]["preview_samples"], len(datasets["val"]))
            recent = [r["seconds"] for r in rows[-10:] if r["batch_size"] == data["batch_size"]]
            remaining = (config["training"]["epochs"] - completed_epochs) * sum(recent) / len(recent)
            write_status(state="training", completed_epochs=completed_epochs, best_epoch=best_epoch,
                         best_metrics=best_metrics, latest_metrics=row, remaining_seconds=remaining)
            print(f"epoch {completed_epochs}: PSNR={measured['psnr']:.4f} SSIM={measured['ssim']:.6f} "
                  f"LPIPS={measured['lpips']:.6f} PCQI={measured['pcqi']:.6f}", flush=True)
            checkpoint, next_step = None, 0
            if stop["requested"]:
                write_status(state="paused", stop_signal=stop["signal"])
                return 0
        write_status(state="completed", completed_epochs=completed_epochs, remaining_seconds=0)
        return 0
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda":
            raise
        # A partially applied pair is NOT checkpointed. Only safe.pt may resume.
        proof = {"cuda_oom": True, "device": str(device), "batch_size": data["batch_size"], "outer_batch_size": data["outer_batch_size"],
                 "safe_checkpoint": str(output / "safe.pt"), "safe_checkpoint_sha256": sha256(output / "safe.pt"),
                 "discard_partial_pair": True, "checked_at": timestamp()}
        atomic_json(output / "oom.json", proof)
        write_status(state="cuda_oom", recovery_checkpoint=proof["safe_checkpoint"])
        return OOM_EXIT
    except Exception as error:
        # Never advertise a half-applied optimizer pair as a resumable checkpoint.
        write_status(state="failed", error=str(error), recovery_checkpoint=str(output / "safe.pt"))
        raise
    finally:
        lock.close()


def main():
    args = parser().parse_args()
    config = selected_config(args)
    if args.worker:
        try:
            return run_worker(args, config)
        except Exception:
            traceback.print_exc()
            return 1
    output = resolve_path(config["training"]["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # The parent handles interruption by asking its owned worker to save state.
    child = None
    parent_stop = {"requested": False}
    def forward_signal(number, _):
        parent_stop["requested"] = True
        if child is not None and child.poll() is None:
            child.send_signal(number)
    signal.signal(signal.SIGTERM, forward_signal)
    signal.signal(signal.SIGINT, forward_signal)
    original = sys.argv[1:]
    child_args = [sys.executable, "-u", str(Path(__file__).resolve()), *original, "--worker", "--output", str(output)]
    with (output / "console.log").open("a", encoding="utf-8") as log:
        while True:
            child = subprocess.Popen(child_args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, start_new_session=True)
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = child.wait()
            if parent_stop["requested"] or code != OOM_EXIT:
                return code
            proof = json.loads((output / "oom.json").read_text())
            if not proof.get("cuda_oom") or proof["batch_size"] != 32 or config["training"]["oom_fallback_batch_size"] != 24:
                return code
            if sha256(proof["safe_checkpoint"]) != proof["safe_checkpoint_sha256"]:
                raise ValueError("OOM recovery checkpoint changed")
            print("Certified CUDA OOM: restarting from complete safe state with batch24 (inner + outer).", flush=True)
            child_args = [sys.executable, "-u", str(Path(__file__).resolve()), *original, "--worker", "--output", str(output),
                          "--batch-size", "24", "--resume", proof["safe_checkpoint"], "--oom-resume"]
            config["data"].update(batch_size=24, outer_batch_size=24)


if __name__ == "__main__":
    sys.exit(main())
