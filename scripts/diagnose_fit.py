"""Part II: quantitative convergence / over- / under-fitting diagnosis from results.csv.

Prints the numbers you need for the write-up and a verdict that tells you which
Part IV improvement to run. Also saves results/<run>/fit_diagnosis.json.

  python scripts/diagnose_fit.py baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS_DIR  # noqa: E402
from plot_losses import load  # noqa: E402

RISE_TOL = 0.03      # val loss >3% above its minimum at the end -> overfitting signal
SLOPE_TOL = -0.002   # val loss still falling >0.2% / epoch over the tail -> not converged
MAP_GAIN_TOL = 0.02  # mAP still gaining >2% (relative) over the tail -> not converged


def rel_slope(y: np.ndarray) -> float:
    """Linear-fit slope over the window, as a fraction of the window mean, per epoch."""
    x = np.arange(len(y))
    return float(np.polyfit(x, y, 1)[0] / max(np.mean(y), 1e-9))


def diagnose(run: str) -> dict:
    df = load(run)
    E = len(df)
    tail = max(3, int(round(0.2 * E)))
    tr, va = df["train/total_loss"].to_numpy(), df["val/total_loss"].to_numpy()
    mp = df["metrics/mAP50-95(B)"].to_numpy()

    i_min = int(np.argmin(va))
    rise = float((va[-1] - va[i_min]) / va[i_min])
    va_slope, tr_slope = rel_slope(va[-tail:]), rel_slope(tr[-tail:])
    gap_mid, gap_end = float(va[E // 2] - tr[E // 2]), float(va[-1] - tr[-1])
    i_best = int(np.argmax(mp))
    map_tail_gain = float((mp[-1] - mp[-tail - 1]) / max(mp[-tail - 1], 1e-9)) if E > tail else float("nan")
    map_drop = float((mp[i_best] - mp[-1]) / max(mp[i_best], 1e-9))

    if (rise > RISE_TOL and i_min < 0.85 * E) or (map_drop > 0.02 and i_best < 0.8 * E):
        verdict = "OVERFITTING"
        advice = ("Validation loss bottomed out early and climbed while training loss kept falling. "
                  "Run imp_regularize (more weight decay + augmentation); also consider fewer epochs / "
                  "early stopping at the val-loss minimum.")
        suggested = "imp_regularize"
    elif va_slope < SLOPE_TOL or map_tail_gain > MAP_GAIN_TOL:
        verdict = "UNDERFITTING / NOT YET CONVERGED"
        advice = ("Validation loss is still falling and mAP still rising at the last epoch, and train/val "
                  "losses track each other: the model has not used up its capacity on this budget. "
                  "Improve optimisation (imp_cos_lr), train longer, or add capacity/resolution "
                  "(exp_yolo11s / exp_imgsz960).")
        suggested = "imp_cos_lr"
    else:
        verdict = "CONVERGED (plateau)"
        advice = ("Both losses have flattened and val loss did not rise: a good fit for this capacity. "
                  "Gains now come from capacity / resolution (Part III) or a better LR schedule (imp_cos_lr).")
        suggested = "imp_cos_lr"

    out = {
        "run": run, "epochs": E, "tail_epochs": tail,
        "val_loss_min": round(float(va[i_min]), 4), "val_loss_min_epoch": int(df["epoch"].iloc[i_min]),
        "val_loss_final": round(float(va[-1]), 4), "val_loss_rise_from_min_pct": round(100 * rise, 2),
        "train_loss_final": round(float(tr[-1]), 4),
        "val_loss_tail_slope_pct_per_epoch": round(100 * va_slope, 3),
        "train_loss_tail_slope_pct_per_epoch": round(100 * tr_slope, 3),
        "gap_val_minus_train_mid": round(gap_mid, 4), "gap_val_minus_train_final": round(gap_end, 4),
        "best_mAP50-95": round(float(mp[i_best]), 4), "best_mAP_epoch": int(df["epoch"].iloc[i_best]),
        "final_mAP50-95": round(float(mp[-1]), 4),
        "mAP_tail_gain_pct": round(100 * map_tail_gain, 2),
        "verdict": verdict, "advice": advice, "suggested_part_iv_run": suggested,
        "caveat": ("YOLO train loss is measured on augmented (mosaic/HSV/scale) images, so train loss can sit "
                   "ABOVE val loss and drops sharply when mosaic is switched off for the last epochs. Judge "
                   "fit from trends (val minimum, slopes, gap change), not from the raw gap."),
    }
    (RESULTS_DIR / run / "fit_diagnosis.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    for run in p.parse_args().runs:
        d = diagnose(run)
        print(f"\n===== fit diagnosis: {run} =====")
        for k, v in d.items():
            if k not in {"run", "advice", "caveat"}:
                print(f"  {k:38s} {v}")
        print(f"\n  ADVICE: {d['advice']}\n  NOTE:   {d['caveat']}")


if __name__ == "__main__":
    main()
