"""Shared helpers: experiment config resolution, device selection, paths."""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

import yaml

# Must be set before torch is imported anywhere: lets unsupported MPS ops fall back to CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments.yaml"
RUNS_DIR = ROOT / "runs"          # Ultralytics training output (gitignored, large)
RESULTS_DIR = ROOT / "results"    # small JSON/CSV/PNG summaries (committed)
FIG_DIR = ROOT / "report" / "figures"

META_KEYS = {"base", "part", "description", "model"}


def load_registry(path: Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_run(name: str, registry: dict | None = None, _seen=None) -> dict:
    """Return the fully-resolved config for a run: common <- base chain <- own overrides."""
    registry = registry or load_registry()
    runs = registry["runs"]
    if name not in runs:
        raise SystemExit(f"Unknown run '{name}'. Available: {', '.join(runs)}")
    _seen = _seen or []
    if name in _seen:
        raise SystemExit(f"Circular base chain: {' -> '.join(_seen + [name])}")

    spec = runs[name]
    if "base" in spec:
        cfg = resolve_run(spec["base"], registry, _seen + [name])
    else:
        cfg = deepcopy(registry.get("common", {}))
    for k, v in spec.items():
        if k == "base":
            continue
        cfg[k] = v
    cfg["base"] = spec.get("base")  # direct parent only, for reporting
    return cfg


def diff_vs_base(name: str, registry: dict | None = None) -> dict:
    """Hyperparameters that differ between a run and its base (the 'controlled modification')."""
    registry = registry or load_registry()
    cfg = resolve_run(name, registry)
    if not cfg.get("base"):
        return {}
    parent = resolve_run(cfg["base"], registry)
    skip = {"part", "description", "base"}
    return {
        k: (parent.get(k), cfg.get(k))
        for k in sorted(set(cfg) | set(parent))
        if k not in skip and parent.get(k) != cfg.get(k)
    }


def train_kwargs(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in META_KEYS}


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    import torch

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_dir(name: str) -> Path:
    return RUNS_DIR / name


def results_dir(name: str) -> Path:
    d = RESULTS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d
