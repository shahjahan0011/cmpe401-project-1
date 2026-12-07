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
    if E < 3:
        raise SystemExit(f"{run}: need at least three epochs for the fit diagnosis")
    tail = max(3, int(round(0.2 * E)))
    tr, va = df["train/total_loss"].to_numpy(), df["val/total_loss"].to_numpy()
    mp = df["metrics/mAP50-95(B)"].to_numpy()

    i_min = int(np.argmin(va))
    rise = float((va[-1] - va[i_min]) / max(va[i_min], 1e-9))
    va_slope, tr_slope = rel_slope(va[-tail:]), rel_slope(tr[-tail:])
    gap_mid, gap_end = float(va[E // 2] - tr[E // 2]), float(va[-1] - tr[-1])
    i_best = int(np.argmax(mp))
    tail_start_map = mp[-tail]
    map_tail_gain = float((mp[-1] - tail_start_map) / tail_start_map) if tail_start_map > 0 else None
    map_drop = float((mp[i_best] - mp[-1]) / max(mp[i_best], 1e-9))

    if tr_slope < 0 and (rise > RISE_TOL or map_drop > 0.02):
        verdict = "POSSIBLE OVERFITTING"
        advice = ("Training loss is falling and at least one validation measure deteriorated from its best epoch. "
                  "Try higher weight decay and check whether validation improves.")
        suggested = "imp_regularize"
    elif va_slope < SLOPE_TOL or (map_tail_gain is not None and map_tail_gain > MAP_GAIN_TOL):
        verdict = "STILL IMPROVING AT THE TRAINING LIMIT"
        advice = ("At least one validation measure is still improving over the final epochs. "
                  "Try a cosine learning rate schedule at the same training budget.")
        suggested = "imp_cos_lr"
    else:
        verdict = "NO CLEAR LATE IMPROVEMENT"
        advice = "Compare a cosine learning rate schedule at the same training budget."
        suggested = "imp_cos_lr"

    meta_path = RESULTS_DIR / run / "meta.json"
    if suggested == "imp_cos_lr" and meta_path.exists():
        config = json.loads(meta_path.read_text())["config"]
        if config.get("cos_lr"):
            advice = "This run used cosine decay. Compare its results with the linear schedule on the same split."
            suggested = None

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
        "mAP_tail_gain_pct": round(100 * map_tail_gain, 2) if map_tail_gain is not None else None,
        "verdict": verdict, "advice": advice, "suggested_part_iv_run": suggested,
        "caveat": ("YOLO measures training loss on augmented images and validation loss on unaugmented images. "
                   "Use the validation-loss trend and mAP together when judging fit."),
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
