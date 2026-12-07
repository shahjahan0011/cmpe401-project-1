"""Part II figures: training vs validation loss (per component + total), validation metrics,
and cross-run overlays.

Examples
--------
  python scripts/plot_losses.py baseline                       # one run
  python scripts/plot_losses.py baseline exp_imgsz512 --overlay overlay_part3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG_DIR, RESULTS_DIR  # noqa: E402

COMPONENTS = ["box", "cls", "dfl"]
TRAIN_C, VAL_C = "#2a6fdb", "#e0663a"
RUN_COLORS = ["#2a6fdb", "#e0663a", "#2f9e6b", "#8a4fd1", "#c9a227", "#d14f8a", "#4f8ad1"]


def load(run: str) -> pd.DataFrame:
    f = RESULTS_DIR / run / "results.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found - train the run first")
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    comps = [c for c in COMPONENTS if f"train/{c}_loss" in df and f"val/{c}_loss" in df]
    df["train/total_loss"] = df[[f"train/{c}_loss" for c in comps]].sum(axis=1)
    df["val/total_loss"] = df[[f"val/{c}_loss" for c in comps]].sum(axis=1)
    return df


def close_mosaic_epoch(run: str, df: pd.DataFrame) -> int | None:
    """Epoch at which mosaic augmentation is switched off (Ultralytics default: last 10 epochs)."""
    import yaml
    args = RESULTS_DIR / run / "args.yaml"
    n = 10
    if args.exists():
        n = int((yaml.safe_load(args.read_text()) or {}).get("close_mosaic", 10))
    E = int(df["epoch"].max())
    return E - n + 1 if 0 < n < E else None


def style(ax, title, ylabel="loss"):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("epoch"); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)


def plot_run(run: str) -> Path:
    df = load(run)
    cm = close_mosaic_epoch(run, df)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    panels = [("total", "Total loss (box+cls+dfl)")] + [(c, f"{c} loss") for c in COMPONENTS]
    for ax, (c, title) in zip(axes.flat[:4], panels):
        ax.plot(df["epoch"], df[f"train/{c}_loss"], color=TRAIN_C, lw=2, label="train")
        ax.plot(df["epoch"], df[f"val/{c}_loss"], color=VAL_C, lw=2, label="validation")
        i = df[f"val/{c}_loss"].idxmin()
        ax.scatter(df.loc[i, "epoch"], df.loc[i, f"val/{c}_loss"], color=VAL_C, zorder=5, s=30)
        ax.annotate(f"val min @ {int(df.loc[i, 'epoch'])}", (df.loc[i, "epoch"], df.loc[i, f"val/{c}_loss"]),
                    textcoords="offset points", xytext=(4, 8), fontsize=8, color=VAL_C)
        if cm:
            ax.axvline(cm, color="grey", ls="--", lw=1)
        style(ax, title)
    axes.flat[0].legend(frameon=False)
    if cm:
        axes.flat[0].text(cm, axes.flat[0].get_ylim()[1], " mosaic off", fontsize=8, color="grey", va="top")

    ax = axes.flat[4]
    for col, lab in [("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95")]:
        ax.plot(df["epoch"], df[col], lw=2, label=lab)
    style(ax, "Validation mAP", "score"); ax.legend(frameon=False)

    ax = axes.flat[5]
    for col, lab in [("metrics/precision(B)", "precision"), ("metrics/recall(B)", "recall")]:
        ax.plot(df["epoch"], df[col], lw=2, label=lab)
    style(ax, "Validation precision / recall", "score"); ax.legend(frameon=False)

    fig.suptitle(f"{run}: training dynamics", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{run}_losses.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def plot_overlay(runs: list[str], name: str) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for k, run in enumerate(runs):
        df, col = load(run), RUN_COLORS[k % len(RUN_COLORS)]
        axes[0].plot(df["epoch"], df["train/total_loss"], color=col, lw=1.6, ls="--", alpha=0.8)
        axes[0].plot(df["epoch"], df["val/total_loss"], color=col, lw=2, label=run)
        axes[1].plot(df["epoch"], df["metrics/mAP50-95(B)"], color=col, lw=2, label=run)
        axes[2].plot(df["epoch"], df["metrics/recall(B)"], color=col, lw=2, label=run)
    style(axes[0], "Total loss (solid = val, dashed = train)")
    style(axes[1], "Validation mAP50-95", "mAP50-95")
    style(axes[2], "Validation recall", "recall")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / f"{name}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--overlay", help="also draw a cross-run overlay with this file name")
    a = p.parse_args()
    for r in a.runs:
        print("[plot]", plot_run(r))
    if a.overlay:
        print("[plot]", plot_overlay(a.runs, a.overlay))


if __name__ == "__main__":
    main()
