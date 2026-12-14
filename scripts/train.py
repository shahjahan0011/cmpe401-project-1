"""Train one or more registered experiments.

Examples
--------
  python scripts/train.py baseline
  python scripts/train.py exp_imgsz512 imp_cos_lr
  python scripts/train.py baseline --resume                  # continue an interrupted run
  python scripts/train.py baseline --epochs 1 --fraction 0.1 --tag timing   # quick timing probe
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    config_diff, pick_device, resolve_run, results_dir, run_dir, train_kwargs, ROOT, RUNS_DIR,
)
from data_subset import training_subset  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run names from configs/experiments.yaml")
    p.add_argument("--device", default=None, help="mps / cpu / 0 (default: auto)")
    p.add_argument("--resume", action="store_true", help="resume from runs/<name>/weights/last.pt")
    p.add_argument("--epochs", type=int, help="override epochs (debug/timing only)")
    p.add_argument("--fraction", type=float, help="train on a fraction of the train set (debug only)")
    p.add_argument("--data", help="override dataset yaml (debug only, e.g. coco8.yaml)")
    p.add_argument("--batch", type=int, help="override batch size (e.g. if you run out of memory)")
    p.add_argument("--tag", default="", help="suffix for the run folder, e.g. 'timing'")
    args = p.parse_args()
    if args.resume and any(value is not None for value in (args.epochs, args.fraction, args.data, args.batch)):
        p.error("--resume uses the saved settings. Start a new tagged run to change them.")

    import torch
    import ultralytics
    from ultralytics import YOLO

    device = pick_device(args.device)
    print(f"[train] device={device}  torch={torch.__version__}  ultralytics={ultralytics.__version__}")

    for name in args.runs:
        cfg = resolve_run(name)
        out_name = f"{name}_{args.tag}" if args.tag else name
        overrides = {k: v for k, v in {
            "epochs": args.epochs, "fraction": args.fraction, "data": args.data, "batch": args.batch,
        }.items() if v is not None}
        cfg.update(overrides)
        if args.fraction is not None or args.data is not None:
            cfg.pop("train_images", None)
        rd = run_dir(out_name)
        meta_path = results_dir(out_name) / "meta.json"
        prev = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if prev and not args.resume:
            raise SystemExit(f"{out_name} is already complete. Use a new --tag for a fresh run.")
        base = cfg.get("base")
        changed = {}
        if base:
            base_name = f"{base}_{args.tag}" if args.tag else base
            base_meta = meta_path.parent.parent / base_name / "meta.json"
            if base_meta.exists():
                parent = json.loads(base_meta.read_text())["config"]
            else:
                parent = resolve_run(base)
            changed = config_diff(cfg, parent)

        print(f"\n===== {out_name} (Part {cfg.get('part', '?')}) =====")
        print(cfg.get("description", ""))
        if changed:
            print("Settings changed vs", base, "->",
                  ", ".join(f"{key}: {before} -> {after}" for key, (before, after) in changed.items()))

        t0 = time.time()
        selected = []
        if args.resume:
            last = rd / "weights" / "last.pt"
            if not last.exists():
                raise SystemExit(f"No checkpoint to resume at {last}")
            model = YOLO(str(last))
            model.train(resume=True, device=device)
            cfg.update({
                key: value for key, value in model.ckpt["train_args"].items()
                if key in cfg and key not in {"data", "model"}
            })
        else:
            weights = cfg["model"]
            if source := cfg.get("start_from"):
                weights = run_dir(source) / "weights" / "best.pt"
                if not weights.is_file():
                    raise SystemExit(f"Train {source} before starting {name}: {weights} is missing")
            model = YOLO(str(weights))
            settings = train_kwargs(cfg)
            if count := cfg.get("train_images"):
                descriptor, selected = training_subset(cfg["data"], count, cfg["seed"])
                settings["data"] = str(descriptor)
            model.train(
                **settings,
                device=device,
                project=str(RUNS_DIR),
                name=out_name,
                exist_ok=True,
            )
        wall = time.time() - t0

        # ---- save small, committable artifacts ----
        od = meta_path.parent
        if base:
            changed = config_diff(cfg, parent)
        meta = {
            "run": out_name,
            "registry_run": name,
            "part": cfg.get("part"),
            "description": cfg.get("description"),
            "base": cfg.get("base"),
            "controlled_modification": {k: list(v) for k, v in changed.items()},
            "config": cfg,
            "device": device,
            "platform": f"{platform.system()} {platform.machine()} {platform.processor()}",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "train_wall_time_s": round(prev.get("train_wall_time_s", 0) + wall, 1),
            "finished": datetime.now().isoformat(timespec="seconds"),
        }
        for f in ["results.csv", "results.png"]:
            if (rd / f).exists():
                shutil.copy(rd / f, od / f)
        if (rd / "args.yaml").exists():
            args_yaml = (rd / "args.yaml").read_text().replace(f"{ROOT}/", "")
            (od / "args.yaml").write_text(args_yaml)
        if args.resume and (count := cfg.get("train_images")):
            _, selected = training_subset(cfg["data"], count, cfg["seed"])
        if selected:
            (od / "training_images.txt").write_text("\n".join(selected) + "\n")
        meta_path.write_text(json.dumps(meta, indent=2, default=str))
        print(f"[train] {out_name} done in {wall / 3600:.2f} h -> {rd}  (summary in {od})")


if __name__ == "__main__":
    main()
