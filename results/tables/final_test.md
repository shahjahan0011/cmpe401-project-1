**Split:** VisDrone-DET `test` · Δ columns are relative to `exp_imgsz512`

**Accuracy**

| Run          | Part   | Model   | imgsz   | Epochs   | Change vs base   | mAP50   | mAP50-95   | Precision   | Recall   | F1     | Δ mAP50   | Δ mAP50-95   | Δ Recall   |
|:-------------|:-------|:--------|:--------|:---------|:-----------------|:--------|:-----------|:------------|:---------|:-------|:----------|:-------------|:-----------|
| exp_imgsz512 | III    | yolo11n | 512     | 6        | imgsz: 384→512   | 0.0983  | 0.0507     | 0.1906      | 0.1392   | 0.1609 | +0.0000   | +0.0000      | +0.0000    |

**Efficiency** (latency = batch-1 end-to-end on the evaluation device)

| Run          | Model   | imgsz   | Params (M)   | GFLOPs   | Weights (MB)   | Train time (h)   | Latency b=1 (ms)   | FPS b=1   |
|:-------------|:--------|:--------|:-------------|:---------|:---------------|:-----------------|:-------------------|:----------|
| exp_imgsz512 | yolo11n | 512     | 2.61         | 4.20     | 5.47           | 0.08             | 12.53              | 79.80     |

**Per-class mAP50-95**

|                 | exp_imgsz512   |
|:----------------|:---------------|
| pedestrian      | 0.0289         |
| people          | 0.0067         |
| bicycle         | 0.0028         |
| car             | 0.2085         |
| van             | 0.0477         |
| truck           | 0.0413         |
| tricycle        | 0.0128         |
| awning-tricycle | 0.0033         |
| bus             | 0.1396         |
| motor           | 0.0151         |
