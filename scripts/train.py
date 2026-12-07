"""Train one or more registered experiments.

Examples
--------
  python scripts/train.py baseline
  python scripts/train.py exp_imgsz960 imp_cos_lr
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
    diff_vs_base, pick_device, resolve_run, results_dir, run_dir, train_kwargs, RUNS_DIR,
)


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

        print(f"\n===== {out_name} (Part {cfg.get('part', '?')}) =====")
        print(cfg.get("description", ""))
        changed = diff_vs_base(name)
        if changed:
            print("Controlled modification vs", cfg["base"], "->",
                  ", ".join(f"{k}: {a} -> {b}" for k, a, b in ((k, *v) for k, v in changed.items())))

        t0 = time.time()
        if args.resume:
            last = run_dir(out_name) / "weights" / "last.pt"
            if not last.exists():
                raise SystemExit(f"No checkpoint to resume at {last}")
            YOLO(str(last)).train(resume=True, device=device)
        else:
            model = YOLO(cfg["model"])
            model.train(
                **train_kwargs(cfg),
                device=device,
                project=str(RUNS_DIR),
                name=out_name,
                exist_ok=True,
            )
        wall = time.time() - t0

        # ---- save small, committable artifacts ----
        rd, od = run_dir(out_name), results_dir(out_name)
        meta_path = od / "meta.json"
        prev = json.loads(meta_path.read_text()) if (args.resume and meta_path.exists()) else {}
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
        meta_path.write_text(json.dumps(meta, indent=2, default=str))
        for f in ["results.csv", "args.yaml", "results.png"]:
            if (rd / f).exists():
                shutil.copy(rd / f, od / f)
        print(f"[train] {out_name} done in {wall / 3600:.2f} h -> {rd}  (summary in {od})")


if __name__ == "__main__":
    main()
