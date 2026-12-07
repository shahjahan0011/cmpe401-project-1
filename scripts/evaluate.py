"""Evaluate trained runs: mAP / precision / recall / per-class AP, model size, and inference speed.

Writes results/<run>/metrics_<split>.json and copies the confusion matrices / PR curves.

Examples
--------
  python scripts/evaluate.py baseline exp_imgsz512
  python scripts/evaluate.py imp_cos_lr --split test     # VisDrone test-dev (held-out, has labels)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import pick_device, results_dir, run_dir, RUNS_DIR  # noqa: E402

MAX_DETECTIONS = 500


def list_images(path_spec, limit: int) -> list[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = path_spec if isinstance(path_spec, list) else [path_spec]
    imgs: list[str] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            imgs += sorted(str(x) for x in p.rglob("*") if x.suffix.lower() in exts)
        elif p.suffix == ".txt":
            imgs += [line.strip() for line in p.read_text().splitlines() if line.strip()]
    return imgs[:limit]


def latency_benchmark(model, images: list[str], imgsz: int, device: str, warmup: int = 10) -> dict:
    """Single-image (batch=1) end-to-end latency, the number that matters for real-time use."""
    for im in images[:warmup]:
        model.predict(im, imgsz=imgsz, device=device, max_det=MAX_DETECTIONS, verbose=False)
    pre, inf, post, wall = [], [], [], []
    for im in images:
        t0 = time.perf_counter()
        r = model.predict(im, imgsz=imgsz, device=device, max_det=MAX_DETECTIONS, verbose=False)[0]
        wall.append((time.perf_counter() - t0) * 1000)
        pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    mean = lambda xs: round(sum(xs) / len(xs), 2)  # noqa: E731
    return {
        "n_images": len(images),
        "preprocess_ms": mean(pre),
        "inference_ms": mean(inf),
        "postprocess_ms": mean(post),
        "end_to_end_ms": mean(wall),
        "fps": round(1000 / mean(wall), 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--device", default=None)
    p.add_argument("--speed-images", type=int, default=100, help="images for the batch-1 latency benchmark (0 = skip)")
    p.add_argument("--weights", default="best.pt")
    args = p.parse_args()

    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    device = pick_device(args.device)

    for name in args.runs:
        od = results_dir(name)
        meta = json.loads((od / "meta.json").read_text())
        cfg = meta["config"]
        w = run_dir(name) / "weights" / args.weights
        if not w.exists():
            raise SystemExit(f"Missing weights {w}")
        print(f"\n===== evaluating {name} on {args.split} ({device}) =====")

        model = YOLO(str(w))
        val_name = f"{name}_eval_{args.split}"
        m = model.val(
            data=cfg["data"], split=args.split, imgsz=cfg["imgsz"], batch=cfg.get("batch", 16),
            device=device, max_det=MAX_DETECTIONS, project=str(RUNS_DIR), name=val_name, exist_ok=True, plots=True,
        )

        names = model.names
        per_class = {}
        for i, c in enumerate(m.box.ap_class_index):
            pc, rc, ap50, ap = m.box.class_result(i)
            per_class[names[int(c)]] = {
                "precision": round(float(pc), 4), "recall": round(float(rc), 4),
                "mAP50": round(float(ap50), 4), "mAP50-95": round(float(ap), 4),
            }

        from ultralytics.utils.torch_utils import get_flops
        n_params = sum(p.numel() for p in model.model.parameters())
        gflops = get_flops(model.model, cfg["imgsz"])  # at the run's own input size
        out = {
            "run": name,
            "split": args.split,
            "weights": args.weights,
            "device": device,
            "imgsz": cfg["imgsz"],
            "max_detections_per_image": MAX_DETECTIONS,
            "mAP50": round(float(m.box.map50), 4),
            "mAP50-95": round(float(m.box.map), 4),
            "mAP75": round(float(m.box.map75), 4),
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
            "f1": round(2 * m.box.mp * m.box.mr / max(m.box.mp + m.box.mr, 1e-9), 4),
            "per_class": per_class,
            "params_M": round(n_params / 1e6, 3),
            "gflops": round(float(gflops), 2),
            "weights_MB": round(w.stat().st_size / 1e6, 2),
            "val_speed_ms_per_img": {k: round(v, 2) for k, v in m.speed.items()},
            "train_wall_time_h": round(meta.get("train_wall_time_s", 0) / 3600, 2),
        }

        if args.speed_images > 0:
            ds = check_det_dataset(cfg["data"])
            imgs = list_images(ds[args.split], args.speed_images)
            if imgs:
                out["latency_batch1"] = latency_benchmark(model, imgs, cfg["imgsz"], device)

        (od / f"metrics_{args.split}.json").write_text(json.dumps(out, indent=2))
        vd = RUNS_DIR / val_name
        for f in ["confusion_matrix_normalized.png", "confusion_matrix.png",
                  "BoxPR_curve.png", "PR_curve.png", "BoxF1_curve.png", "F1_curve.png"]:
            if (vd / f).exists():
                shutil.copy(vd / f, od / f"{args.split}_{f}")
        print(f"[eval] {name}: mAP50={out['mAP50']:.4f}  mAP50-95={out['mAP50-95']:.4f}  "
              f"P={out['precision']:.4f}  R={out['recall']:.4f}  -> {od}")


if __name__ == "__main__":
    main()
