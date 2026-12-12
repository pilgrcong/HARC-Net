"""Physically copy/audit LSUI, UIEB and input-only U45 without changing EUVP.

Examples:
  python prepare_datasets.py                         # audit the local copies
  python prepare_datasets.py --dataset LSUI --source /path/to/SX_LRS/LSUI
  python prepare_datasets.py --source /path/to/SX_LRS # copy all three datasets

Paired train/test exact-content overlap is quarantined by manifest filtering,
never by deleting or altering images. Test is the epoch validation/selection
set, not an independent holdout. U45 has input-only test.csv; it is not a
training or full-reference metric dataset and no GT is invented.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from data import image_fingerprint, sha256_file, validate_disjoint
from prepare_data import atomic_json, duplicate_groups, grouped_split, physical_copy, write_manifest

ROOT = Path(__file__).resolve().parent
SPECS = {"LSUI": {"train": 3879, "test": 400},
         "UIEB": {"train": 600, "test": 130},
         "U45": {"test": 45}}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
REPORT_SUBDIR = Path("reports/datasets_20261008")


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _paired_rows(root: Path, dataset: str, split: str, expected: int) -> list[dict]:
    folder = root / "data" / dataset / split
    maps = []
    for prefix in ("input", "gt"):
        directory = folder / f"{prefix}-{expected}"
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"Expected real image directory: {directory}")
        entries = sorted(directory.iterdir())
        if any(not p.is_file() or p.is_symlink() or p.suffix.lower() not in IMAGE_SUFFIXES for p in entries):
            raise ValueError(f"Unexpected non-image/symlink entry: {directory}")
        if len(entries) != expected:
            raise ValueError(f"{dataset}/{split}/{prefix} expected {expected} images, found {len(entries)}")
        maps.append({p.name: p for p in entries})
    if set(maps[0]) != set(maps[1]):
        missing_gt = sorted(set(maps[0])-set(maps[1]))
        missing_input = sorted(set(maps[1])-set(maps[0]))
        raise ValueError(f"Strict basename pairing failed: missingGT={missing_gt}, missingInput={missing_input}")
    return [{"input": maps[0][name].relative_to(root).as_posix(),
             "target": maps[1][name].relative_to(root).as_posix(),
             "name": name, "scene_id": f"{dataset}_{split}_{Path(name).stem}"}
            for name in sorted(maps[0])]


def _paired_inventory(root: Path, rows: list[dict]) -> dict:
    inventory = {}
    for row in rows:
        shapes = []
        for role in ("input", "target"):
            relative = row[role]
            if relative not in inventory:
                inventory[relative] = image_fingerprint(root / relative)
            fp = inventory[relative]
            shapes.append((fp["width"], fp["height"]))
        if shapes[0] != shapes[1]:
            raise ValueError(f"Input/GT shape mismatch; no resize allowed: {row['name']}: {shapes}")
    return inventory


def _quarantine(train: list[dict], test: list[dict], inventory: dict):
    """Quarantine entire train connected groups touching exact test content."""
    test_owners = {}
    for row in test:
        for role in ("input", "target"):
            for kind in ("file_sha256", "rgb_sha256"):
                test_owners.setdefault((kind, inventory[row[role]][kind]), []).append(
                    {"name": row["name"], "role": role, "path": row[role]})
    direct = {}
    for row in train:
        for role in ("input", "target"):
            for kind in ("file_sha256", "rgb_sha256"):
                matches = test_owners.get((kind, inventory[row[role]][kind]))
                if matches:
                    direct.setdefault(row["name"], []).append(
                        {"kind": kind, "train_role": role, "train_path": row[role], "test_matches": matches})
    groups = duplicate_groups(train, inventory)
    removed, quarantine_groups = set(), []
    for group in groups:
        matched = sorted(set(group).intersection(direct))
        if matched:
            removed.update(group)
            quarantine_groups.append({"training_names": group, "direct_test_overlap_names": matched,
                                      "group_sha256": object_sha({n: direct.get(n, []) for n in group})})
    effective = [r for r in train if r["name"] not in removed]
    if len(effective) < 2:
        raise ValueError("Fewer than two eligible training pairs remain after train/test quarantine")
    return effective, {"original_training_pairs": len(train), "effective_training_pairs": len(effective),
                       "direct_test_overlap_training_pairs": len(direct),
                       "quarantined_training_pairs": len(removed), "quarantined_names": sorted(removed),
                       "quarantined_groups": quarantine_groups, "direct_overlap_evidence": direct,
                       "filter_scope": "entire duplicate-connected train group touching test by byte/RGB hash in either role",
                       "images_deleted_or_modified": False, "test_membership_changed": False,
                       "excluded_only_from_training_manifests": True}


def _verify_copy(local: Path, receipt: dict):
    if local.is_symlink() or any(p.is_symlink() for p in local.rglob("*")):
        raise ValueError(f"Physical dataset contains a symlink: {local}")
    for proof in receipt["files"]:
        path = local / proof["path"]
        if not path.is_file() or path.stat().st_size != proof["bytes"] or sha256_file(path) != proof["sha256"]:
            raise ValueError(f"Local dataset differs from physical-copy receipt: {path}")


def _copy_or_verify(root: Path, dataset: str, source: Path | None) -> dict:
    local = root / "data" / dataset
    report_dir = root / REPORT_SUBDIR
    receipt_path = report_dir / f"{dataset}_copy.json"
    if local.is_symlink():
        raise ValueError("A physical destination directory is required")
    if source is not None:
        source = Path(source)
        if source.is_symlink():
            raise ValueError("A real source directory is required")
        receipt = physical_copy(source, local)
        atomic_json(receipt_path, receipt)
    else:
        if not local.is_dir():
            raise FileNotFoundError(f"Local dataset absent; explicitly copy with --source: {local}")
        if not receipt_path.is_file():
            raise FileNotFoundError(f"Missing copy receipt; verify by explicitly providing --source: {receipt_path}")
        receipt = json.loads(receipt_path.read_text())
    _verify_copy(local, receipt)
    return receipt


def _membership(root: Path, dataset: str, rows: list[dict], groups: list[list[str]],
                seed: int, ratio: float, inventory: dict):
    file = root / "data" / dataset / "split_membership.json"
    names = {r["name"] for r in rows}
    current_pool_sha = object_sha({r["name"]: {role: inventory[r[role]] for role in ("input", "target")} for r in rows})
    old = json.loads(file.read_text()) if file.is_file() else None
    reason = "first grouped preparation"
    reuse = False
    if old and old.get("seed") == seed and old.get("inner_ratio") == ratio and old.get("eligible_pool_sha256") == current_pool_sha:
        inner, outer = old.get("inner", []), old.get("outer", [])
        valid = (len(set(inner)) == len(inner) and len(set(outer)) == len(outer) and
                 not set(inner).intersection(outer) and set(inner).union(outer) == names and
                 bool(inner) and bool(outer) and
                 all(not(set(g).intersection(inner) and set(g).intersection(outer)) for g in groups))
        if not valid:
            raise ValueError(f"Saved {dataset} membership no longer forms a safe partition")
        reuse = True
        reason = "saved local content-group membership retained"
    else:
        inner, outer = grouped_split(groups, ratio, seed)
        if old:
            reason = "seed/ratio/eligible content pool differs; rebuilt by duplicate groups"
    result = {"schema_version": 1, "dataset": dataset, "seed": seed, "inner_ratio": ratio,
              "eligible_pool_sha256": current_pool_sha, "inner": sorted(inner), "outer": sorted(outer),
              "duplicate_grouped": True, "method": "seeded group subset-sum",
              "external_runtime_dependencies": []}
    atomic_json(file, result)
    return result, reuse, reason


def prepare_paired(root: Path, dataset: str, receipt: dict, seed=42, ratio=.8,
                   expected_counts: dict | None = None):
    expected = expected_counts or SPECS[dataset]
    train = _paired_rows(root, dataset, "train", expected["train"])
    test = _paired_rows(root, dataset, "test", expected["test"])
    inventory = _paired_inventory(root, train + test)
    effective, quarantine = _quarantine(train, test, inventory)
    groups = duplicate_groups(effective, inventory)
    membership, reused, reason = _membership(root, dataset, effective, groups, seed, ratio, inventory)
    lookup = {r["name"]: r for r in effective}
    views = {"train": effective,
             "inner": [lookup[n] for n in membership["inner"]],
             "outer": [lookup[n] for n in membership["outer"]],
             "val": test, "test": test}
    paths = {s: root / "data" / dataset / "manifests" / f"{s}.csv" for s in views}
    for label, rows in views.items():
        write_manifest(paths[label], rows)
    # val and test are aliases, not two independent mutually exclusive splits.
    checks = validate_disjoint({s: paths[s] for s in ("inner", "outer", "val")}, project_root=root)
    train_check = validate_disjoint({s: paths[s] for s in ("train", "val")}, project_root=root)
    duplicate_details = [{"names": g, "split": "inner" if g[0] in membership["inner"] else "outer",
                          "group_sha256": object_sha({n: {r: inventory[lookup[n][r]] for r in ("input", "target")} for n in g})}
                         for g in groups if len(g) > 1]
    return {"passed": True, "kind": "paired", "dataset": dataset,
            "raw_counts": {"train": len(train), "test": len(test)},
            "counts": {s: len(rows) for s, rows in views.items()},
            "quarantine": quarantine,
            "resolutions": {"raw_train": dict(Counter(f"{inventory[r['input']]['width']}x{inventory[r['input']]['height']}" for r in train)),
                            "eligible_train": dict(Counter(f"{inventory[r['input']]['width']}x{inventory[r['input']]['height']}" for r in effective)),
                            "test": dict(Counter(f"{inventory[r['input']]['width']}x{inventory[r['input']]['height']}" for r in test))},
            "paired_basename_mismatches": 0, "paired_shape_mismatches": 0,
            "raw_images_retained": True, "resized": False, "synthesized_gt": False,
            "seed": seed, "inner_ratio": ratio, "membership_reused": reused, "membership_reason": reason,
            "duplicate_groups": {"raw_training_groups": len(duplicate_groups(train, inventory)),
                                 "eligible_training_groups": len(groups), "eligible_duplicate_groups": len(duplicate_details),
                                 "largest_eligible_group": max(map(len, groups)), "all_groups_one_side": True,
                                 "groups": duplicate_details},
            "manifests": {s: {"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p),
                              "columns": ["input", "target", "name", "scene_id"]} for s, p in paths.items()},
            "disjoint_checks": {"inner_outer_val": checks, "train_val": train_check,
                                "file_sha256": True, "decoded_rgb_sha256": True, "cross_roles": True},
            "evaluation_scope": "test.csv and val.csv are the same epoch-validation/checkpoint-selection set, not independent holdout",
            "all_eligible_training_pairs_used_once": True, "full_reference_metrics_available": True,
            "inventory": inventory}


def prepare_input_only(root: Path, dataset: str, receipt: dict, expected=45):
    local = root / "data" / dataset
    entries = sorted(p for p in local.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    allowed_generated = {"manifests"}
    unexpected = [p.name for p in local.iterdir() if p not in entries and p.name not in allowed_generated]
    if unexpected:
        raise ValueError(f"Unexpected input-only U45 entries (no GT/train is allowed): {unexpected}")
    if len(entries) != expected or any(p.is_symlink() for p in entries):
        raise ValueError(f"U45 requires {expected} real input images, found {len(entries)}")
    inventory = {p.relative_to(root).as_posix(): image_fingerprint(p) for p in entries}
    rows = [{"input": p.relative_to(root).as_posix(), "name": p.name,
             "scene_id": f"U45_input_{p.stem}"} for p in entries]
    if len({r["name"] for r in rows}) != expected:
        raise ValueError("Input-only inference names must be unique")
    folder = local / "manifests"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "test.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["input", "name", "scene_id"])
        writer.writeheader();writer.writerows(rows)
    temporary.replace(path)
    if any((folder / f"{label}.csv").exists() for label in ("train", "inner", "outer", "val")):
        raise ValueError("Input-only U45 may not contain training/paired validation manifests")
    return {"passed": True, "kind": "input_only", "dataset": dataset,
            "counts": {"test": len(rows), "input_only_inference": len(rows)},
            "native_resolutions": dict(Counter(f"{fp['width']}x{fp['height']}" for fp in inventory.values())),
            "formats": dict(Counter(fp["format"] for fp in inventory.values())),
            "has_ground_truth": False, "synthesized_gt": False, "trainable": False,
            "full_reference_metrics_available": False, "metrics_computed": False,
            "manifests": {"test": {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path),
                                   "columns": ["input", "name", "scene_id"]}},
            "ordering": "stable lexicographic basename order", "resized": False,
            "inventory": inventory}


def prepare_dataset(dataset: str, project_root: Path = ROOT, source: Path | None = None,
                    seed=42, ratio=.8, expected_counts: dict | None = None):
    """Public audit/copy entry point; expected_counts exists for CPU fixtures."""
    if dataset not in SPECS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not math.isfinite(ratio) or not 0 < ratio < 1:
        raise ValueError("inner ratio must be finite and strictly between zero and one")
    root = Path(project_root).resolve()
    report_dir = root / REPORT_SUBDIR
    source_before = {p: sha256_file(root / p) for p in ("data.py", "prepare_data.py") if (root / p).is_file()}
    try:
        receipt = _copy_or_verify(root, dataset, source)
        if dataset == "U45":
            result = prepare_input_only(root, dataset, receipt, expected=(expected_counts or SPECS[dataset])["test"])
        else:
            result = prepare_paired(root, dataset, receipt, seed, ratio, expected_counts)
        inventory = result.pop("inventory")
        inventory_path = report_dir / f"{dataset}_inventory.json"
        atomic_json(inventory_path, inventory)
        result.update(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                      dataset_root=f"data/{dataset}", physical_copy=True,
                      all_copied_bytes_match_source_receipt=True, copied_source_files=receipt["source_files"],
                      copied_source_bytes=receipt["source_bytes"], copied_content_sha256=receipt["content_inventory_sha256"],
                      image_inventory_sha256=object_sha(inventory),
                      image_inventory_report=inventory_path.relative_to(root).as_posix(),
                      image_inventory_report_sha256=sha256_file(inventory_path),
                      copy_receipt=(report_dir / f"{dataset}_copy.json").relative_to(root).as_posix(),
                      copy_receipt_sha256=sha256_file(report_dir / f"{dataset}_copy.json"),
                      runtime_external_project_dependencies=[],
                      scene_check_limit="Exact byte/RGB fingerprints and scoped identifiers do not detect resized or visually similar scenes")
        if source_before != {p: sha256_file(root / p) for p in source_before}:
            raise RuntimeError("Existing data helpers changed during preparation")
        result["existing_data_helpers_unchanged"] = True
        atomic_json(report_dir / f"{dataset}_prepare.json", result)
        return result
    except Exception as error:
        atomic_json(report_dir / f"{dataset}_failure.json",
                    {"passed": False, "dataset": dataset, "error": str(error),
                     "created_utc": datetime.now(timezone.utc).isoformat(),
                     "images_deleted_resized_or_synthesized": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=list(SPECS), default=list(SPECS))
    parser.add_argument("--source", type=Path, help="Explicit dataset directory or SX_LRS directory; omit for local-only audit")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratio", type=float, default=.8)
    args = parser.parse_args()
    if len(set(args.dataset)) != len(args.dataset):
        parser.error("Repeated dataset names are not allowed")
    output = {}
    for dataset in args.dataset:
        source = None
        if args.source:
            source = args.source / dataset if (args.source / dataset).is_dir() else args.source
            if len(args.dataset) > 1 and source == args.source:
                parser.error("Multiple datasets require --source SX_LRS containing their named directories")
        report = prepare_dataset(dataset, args.project_root, source, args.seed, args.ratio)
        output[dataset] = {k: report[k] for k in ("kind", "counts", "manifests")}
        print(json.dumps({"dataset": dataset, "passed": True, "counts": report["counts"]}, ensure_ascii=False), flush=True)
    summary = {"schema_version": 1, "passed": True, "datasets": output,
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "EUVP_modified": False, "GT_invented": False, "images_resized": False,
               "training_or_inference_launched": False}
    atomic_json(args.project_root.resolve() / REPORT_SUBDIR / "summary.json", summary)


if __name__ == "__main__":
    main()
