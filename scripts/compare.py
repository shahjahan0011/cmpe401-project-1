"""Build the quantitative comparison tables (Parts III, IV, V) from results/<run>/metrics_<split>.json.

Writes results/tables/<out>.md (paste into README) + .csv, and a per-class mAP bar chart.

Examples
--------
  python scripts/compare.py baseline exp_imgsz512 --ref baseline --out part3
  python scripts/compare.py exp_imgsz512 imp_cos_lr --ref exp_imgsz512 --out part4
  python scripts/compare.py baseline cmp_yolov8n cmp_yolo26n --ref baseline --out part5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG_DIR, RESULTS_DIR  # noqa: E402

RUN_COLORS = ["#2a6fdb", "#e0663a", "#2f9e6b", "#8a4fd1", "#c9a227", "#d14f8a"]


def row(run: str, split: str) -> tuple[dict, dict]:
    d = RESULTS_DIR / run
    mf = d / f"metrics_{split}.json"
    if not mf.exists():
        raise SystemExit(f"{mf} missing - run: python scripts/evaluate.py {run} --split {split}")
    m, meta = json.loads(mf.read_text()), json.loads((d / "meta.json").read_text())
    change = "; ".join(f"{k}: {a}→{b}" for k, (a, b) in meta.get("controlled_modification", {}).items()) or "—"
    lat = m.get("latency_batch1", {})
    return {
        "Run": run,
        "Part": meta.get("part", ""),
        "Model": Path(str(meta["config"]["model"])).stem,
        "imgsz": m["imgsz"],
        "Epochs": meta["config"]["epochs"],
        "Change vs base": change,
        "mAP50": m["mAP50"],
        "mAP50-95": m["mAP50-95"],
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1": m["f1"],
        "Params (M)": m["params_M"],
        "GFLOPs": m["gflops"],
        "Weights (MB)": m["weights_MB"],
        "Train time (h)": m["train_wall_time_h"],
        "Latency b=1 (ms)": lat.get("end_to_end_ms", np.nan),
        "FPS b=1": lat.get("fps", np.nan),
    }, m.get("per_class", {})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--ref", help="reference run for Δ columns (default: first run)")
    p.add_argument("--out", default="comparison")
    a = p.parse_args()
    ref = a.ref or a.runs[0]

    rows, per_class = [], {}
    for r in a.runs:
        rw, pc = row(r, a.split)
        rows.append(rw); per_class[r] = pc
    df = pd.DataFrame(rows)
    base = df.set_index("Run").loc[ref]
    for metric in ["mAP50", "mAP50-95", "Recall"]:
        df[f"Δ {metric}"] = df[metric] - base[metric]

    out_dir = RESULTS_DIR / "tables"; out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{a.out}_{a.split}.csv", index=False)

    def fmt(frame: pd.DataFrame) -> str:
        f = frame.copy()
        for c in f.columns:
            if c.startswith("Δ"):
                f[c] = f[c].map(lambda x: f"{x:+.4f}")
            elif c in {"mAP50", "mAP50-95", "Precision", "Recall", "F1"}:
                f[c] = f[c].map(lambda x: f"{x:.4f}")
            elif f[c].dtype.kind == "f":
                f[c] = f[c].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}")
        return f.to_markdown(index=False, disable_numparse=True)

    accuracy_cols = ["Run", "Part", "Model", "imgsz", "Epochs", "Change vs base",
                     "mAP50", "mAP50-95", "Precision", "Recall", "F1", "Δ mAP50", "Δ mAP50-95", "Δ Recall"]
    efficiency_cols = ["Run", "Model", "imgsz", "Params (M)", "GFLOPs", "Weights (MB)",
                       "Train time (h)", "Latency b=1 (ms)", "FPS b=1"]
    md = [f"**Split:** VisDrone-DET `{a.split}` · Δ columns are relative to `{ref}`\n",
          "**Accuracy**\n", fmt(df[accuracy_cols]),
          "\n**Efficiency** (latency = batch-1 end-to-end on the evaluation device)\n", fmt(df[efficiency_cols])]

    # per-class mAP50-95 table + chart
    classes = list(dict.fromkeys(class_name for values in per_class.values() for class_name in values))
    pc_df = pd.DataFrame({r: [per_class[r].get(c, {}).get("mAP50-95", np.nan) for c in classes] for r in a.runs},
                         index=classes)
    md += ["\n**Per-class mAP50-95**\n", pc_df.map(lambda x: f"{x:.4f}").to_markdown(disable_numparse=True)]
    (out_dir / f"{a.out}_{a.split}.md").write_text("\n".join(md) + "\n")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    x, w = np.arange(len(classes)), 0.8 / len(a.runs)
    for k, r in enumerate(a.runs):
        ax.bar(x + (k - (len(a.runs) - 1) / 2) * w, pc_df[r], w, label=r, color=RUN_COLORS[k % len(RUN_COLORS)])
    ax.set_xticks(x, classes, rotation=25, ha="right")
    ax.set_ylabel("mAP50-95"); ax.set_title(f"Per-class mAP50-95 ({a.split})", loc="left")
    ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{a.out}_{a.split}_per_class.png", dpi=150); plt.close(fig)

    print((out_dir / f"{a.out}_{a.split}.md").read_text())


if __name__ == "__main__":
    main()
