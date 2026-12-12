"""Local dataset profiles and training guards; no data copy or model execution."""
from copy import deepcopy
from pathlib import Path


TRAINING_DATASETS = ("EUVP", "UIEB", "LSUI")
DATASETS = TRAINING_DATASETS + ("U45",)


def get_dataset_spec(name):
    key = str(name).strip().upper()
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose {', '.join(DATASETS)}")
    root = f"data/{key}"
    paired = key != "U45"
    test = f"{root}/manifests/{'val' if key == 'EUVP' else 'test'}.csv"
    source = "UIEB" if key == "U45" else key
    counts = {"EUVP": (1985, 1588, 397, 200), "UIEB": (600, 480, 120, 130),
              "LSUI": (3879, 3103, 776, 400), "U45": (0, 0, 0, 45)}[key]
    return {
        "key": key, "root": root, "paired": paired, "trainable": paired,
        "train": f"{root}/manifests/train.csv" if paired else None,
        "inner": f"{root}/manifests/inner.csv" if paired else None,
        "outer": f"{root}/manifests/outer.csv" if paired else None,
        "val": f"{root}/manifests/val.csv" if paired else None,
        "test": test, "input_csv": test,
        "config": f"configs/datasets/{key}.json" if paired else None,
        "checkpoint_dataset": source,
        "checkpoint_run": f"runs/{source}/full_seed42",
        "counts": dict(zip(("train", "inner", "outer", "test"), counts)),
        "test_resolution": [256, 256],
        "inference_policy": "paired_metrics" if paired else "prediction_only",
    }


def _path_dataset(value):
    if not value:
        return None
    names = {part.upper() for part in Path(str(value)).parts} & set(DATASETS)
    if "U45" in names:
        return "U45"
    if len(names) > 1:
        raise ValueError(f"Ambiguous dataset path: {value}")
    return next(iter(names), None)


def dataset_from_config(config):
    """Identify declared training provenance without replacing custom manifests."""
    data = config.get("data", {})
    declared = data.get("dataset")
    if declared:
        return get_dataset_spec(declared)["key"]
    root_name = _path_dataset(data.get("root"))
    if root_name:
        return root_name
    names = {_path_dataset(data.get(key)) for key in ("inner", "outer", "val")}
    names.discard(None)
    return next(iter(names)) if len(names) == 1 else None


def validate_training_dataset(config):
    """U45 is inference only, including when hidden in a custom config path."""
    data = config.get("data", {})
    declared = get_dataset_spec(data["dataset"])["key"] if data.get("dataset") else None
    paths = {key: _path_dataset(data.get(key)) for key in ("root", "train", "inner", "outer", "val", "test")}
    if declared == "U45" or "U45" in paths.values():
        raise ValueError("U45 is inference-only: use infer.py with the UIEB best checkpoint; it cannot be trained or used for epoch metrics")
    known = {value for value in paths.values() if value is not None}
    if declared and any(value != declared for value in known):
        raise ValueError(f"data.dataset={declared} conflicts with dataset paths {paths}")
    training_names = {paths[key] for key in ("root", "inner", "outer") if paths[key]}
    if len(training_names) > 1:
        raise ValueError("Inner/outer training paths must belong to one dataset")
    return declared or dataset_from_config(config)


def apply_training_dataset(config, name):
    """Switch data and namespace output; retain the chosen model/loss/ablation."""
    spec = get_dataset_spec(name)
    if not spec["trainable"]:
        raise ValueError("U45 is inference-only and must use UIEB best weights")
    result = deepcopy(config)
    result["data"].update({key: spec[key] for key in ("root", "inner", "outer", "val", "test")})
    result["data"]["dataset"] = spec["key"]
    experiment = result.get("experiment", {}).get("name", result["model"]["ablation"])
    result["training"]["output"] = f"runs/{spec['key']}/{experiment}_seed{result['seed']}"
    validate_training_dataset(result)
    return result
