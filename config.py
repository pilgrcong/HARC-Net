"""Portable JSON configurations for DEA + TRLC experiments."""
from copy import deepcopy
import json
import math
from pathlib import Path
from datasets import validate_training_dataset

ROOT = Path(__file__).resolve().parent
VARIANTS = {"full", "no_local", "single_scale5", "uniform_scales", "fixed_strength"}
MODES = {"bilevel_gn", "direct", "joint"}


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_config(path=None, overrides=None, _seen=None):
    path = resolve_path(path or "configs/default.json").resolve()
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        raise ValueError("Cyclic configuration inheritance")
    seen.add(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    parent = value.pop("extends", None)
    if parent:
        value = merge(load_config(path.parent / parent, _seen=seen), value)
    if overrides:
        value = merge(value, overrides)
    for key in ("seed", "model", "data", "loss", "optimization", "training"):
        if key not in value:
            raise ValueError(f"Missing configuration section: {key}")
    model, data, opt, train = (value[k] for k in ("model", "data", "optimization", "training"))
    if model["ablation"] not in VARIANTS or opt["mode"] not in MODES:
        raise ValueError("Unsupported ablation or optimization mode")
    if model["ablation"] == "no_local" and opt["mode"] != "joint":
        opt["mode"] = "joint"
        opt["mode_note"] = "no_local has no router; use the matched single-level joint objective"
    for key in ("batch_size", "outer_batch_size", "validation_batch_size", "crop_size"):
        if not isinstance(data[key], int) or isinstance(data[key], bool) or data[key] <= 0:
            raise ValueError(f"data.{key} must be a positive integer")
    if not isinstance(data["workers"], int) or data["workers"] < 0:
        raise ValueError("data.workers must be nonnegative")
    if not isinstance(train["epochs"], int) or train["epochs"] <= 0:
        raise ValueError("training.epochs must be positive")
    for key in ("learning_rate", "outer_learning_rate", "eta", "damping", "weight_decay", "grad_clip", "joint_outer_weight"):
        if not math.isfinite(float(opt[key])) or float(opt[key]) < 0:
            raise ValueError(f"Invalid optimization.{key}")
    if opt["learning_rate"] <= 0 or opt["outer_learning_rate"] <= 0:
        raise ValueError("Learning rates must be positive")
    if opt["correction_sign"] not in ("plus", "minus"):
        raise ValueError("correction_sign must be plus or minus")
    validate_training_dataset(value)
    return value


def training_identity(config, ignore_batch=False):
    """Configuration fields that affect training, excluding output/UI/device."""
    value = {key: deepcopy(config[key]) for key in ("seed", "model", "data", "loss", "optimization")}
    value["data"].pop("workers", None)
    value["data"].pop("validation_batch_size", None)
    value["optimization"].pop("mode_note", None)
    if ignore_batch:
        value["data"].pop("batch_size", None)
        value["data"].pop("outer_batch_size", None)
    return value
