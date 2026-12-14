#!/usr/bin/env bash
# Full pipeline for CMPE 401 Project 1. Run stages one at a time (each takes hours),
# e.g.  ./run_all.sh probe   then  ./run_all.sh part1   etc.
# Wrap long stages in `caffeinate -i` on macOS so the Mac doesn't sleep:
#   caffeinate -i ./run_all.sh part1
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
DEVICE_ARGS=()
if [[ -n "${DEVICE:-}" ]]; then
  DEVICE_ARGS+=(--device "$DEVICE")
fi

train() { "$PY" scripts/train.py "$@" ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"}; }
evaluate() { "$PY" scripts/evaluate.py "$@" ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"}; }

case "${1:-help}" in
  probe)   # ~1 epoch on 10% of data: verifies setup + downloads VisDrone + gives s/epoch estimate
    train baseline --epochs 1 --fraction 0.1 --tag probe
    ;;
  part1)   # baseline
    train baseline
    evaluate baseline
    "$PY" scripts/plot_losses.py baseline
    ;;
  part2)   # loss-curve + fit analysis (no training)
    "$PY" scripts/diagnose_fit.py baseline
    ;;
  part3)   # controlled experiment: resolution
    train exp_imgsz512
    evaluate exp_imgsz512
    "$PY" scripts/plot_losses.py baseline exp_imgsz512 --overlay overlay_part3
    "$PY" scripts/compare.py baseline exp_imgsz512 --ref baseline --out part3
    ;;
  part4)   # improvement cycle; pass the run suggested by part2, default imp_cos_lr
    RUN=${2:-imp_cos_lr}
    BASE=$("$PY" -c 'import sys; sys.path.insert(0,"scripts"); from common import resolve_run; print(resolve_run(sys.argv[1])["base"])' "$RUN")
    REPORT=part4
    if [[ "$RUN" == imp_full_refine ]]; then
      REPORT=refine
    fi
    train "$RUN"
    evaluate "$RUN"
    "$PY" scripts/diagnose_fit.py "$BASE" "$RUN"
    "$PY" scripts/plot_losses.py "$BASE" "$RUN" --overlay "overlay_$REPORT"
    "$PY" scripts/compare.py "$BASE" "$RUN" --ref "$BASE" --out "$REPORT"
    ;;
  part5)   # optional: other YOLO versions at baseline settings
    train cmp_yolov8n
    evaluate cmp_yolov8n
    "$PY" scripts/plot_losses.py baseline cmp_yolov8n --overlay overlay_part5
    "$PY" scripts/compare.py baseline cmp_yolov8n --ref baseline --out part5
    ;;
  full)   # change training-set size while preserving the 512-pixel run's settings
    train exp_full512
    evaluate exp_full512
    "$PY" scripts/diagnose_fit.py exp_full512
    "$PY" scripts/plot_losses.py exp_imgsz512 exp_full512 --overlay overlay_full
    "$PY" scripts/compare.py exp_imgsz512 exp_full512 --ref exp_imgsz512 --out full
    ;;
  final)   # held-out numbers on VisDrone test-dev for the explicitly selected models
    shift
    if [[ $# -eq 0 ]]; then
      set -- baseline
    fi
    evaluate "$@" --split test
    "$PY" scripts/compare.py "$@" --split test --out final
    ;;
  *)
    echo "usage: ./run_all.sh {probe|part1|part2|part3|part4 [run]|part5|full|final [run ...]}"
    ;;
esac
