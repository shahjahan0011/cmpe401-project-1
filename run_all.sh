#!/usr/bin/env bash
# Full pipeline for CMPE 401 Project 1. Run stages one at a time (each takes hours),
# e.g.  ./run_all.sh probe   then  ./run_all.sh part1   etc.
# Wrap long stages in `caffeinate -i` on macOS so the Mac doesn't sleep:
#   caffeinate -i ./run_all.sh part1
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}

case "${1:-help}" in
  probe)   # ~1 epoch on 10% of data: verifies setup + downloads VisDrone + gives s/epoch estimate
    $PY scripts/train.py baseline --epochs 1 --fraction 0.1 --tag probe
    ;;
  part1)   # baseline
    $PY scripts/train.py baseline
    $PY scripts/evaluate.py baseline
    $PY scripts/plot_losses.py baseline
    ;;
  part2)   # loss-curve + fit analysis (no training)
    $PY scripts/diagnose_fit.py baseline
    ;;
  part3)   # controlled experiment: resolution
    $PY scripts/train.py exp_imgsz960
    $PY scripts/evaluate.py exp_imgsz960
    $PY scripts/plot_losses.py baseline exp_imgsz960 --overlay overlay_part3
    $PY scripts/compare.py baseline exp_imgsz960 --ref baseline --out part3
    ;;
  part4)   # improvement cycle; pass the run suggested by part2, default imp_cos_lr
    RUN=${2:-imp_cos_lr}
    BASE=$($PY -c "import sys; sys.path.insert(0,'scripts'); from common import resolve_run; print(resolve_run('$RUN')['base'])")
    $PY scripts/train.py "$RUN"
    $PY scripts/evaluate.py "$RUN"
    $PY scripts/diagnose_fit.py "$RUN"
    $PY scripts/plot_losses.py "$BASE" "$RUN" --overlay overlay_part4
    $PY scripts/compare.py "$BASE" "$RUN" --ref "$BASE" --out part4
    ;;
  part5)   # optional: other YOLO versions at baseline settings
    $PY scripts/train.py cmp_yolov8n
    $PY scripts/evaluate.py cmp_yolov8n
    $PY scripts/plot_losses.py baseline cmp_yolov8n --overlay overlay_part5
    $PY scripts/compare.py baseline cmp_yolov8n --ref baseline --out part5
    ;;
  final)   # held-out numbers on VisDrone test-dev for every finished run
    RUNS=$(ls results | grep -vE '^(tables|challenge)$|_probe$' | tr '\n' ' ')
    $PY scripts/evaluate.py $RUNS --split test
    $PY scripts/compare.py $RUNS --split test --ref baseline --out final
    ;;
  *)
    echo "usage: ./run_all.sh {probe|part1|part2|part3|part4 [imp_cos_lr|imp_regularize]|part5|final}"
    ;;
esac
