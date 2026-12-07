**Split:** VisDrone-DET `val` · Δ columns are relative to `baseline`

**Accuracy**

| Run          | Part   | Model   | imgsz   | Epochs   | Change vs base   | mAP50   | mAP50-95   | Precision   | Recall   | F1     | Δ mAP50   | Δ mAP50-95   | Δ Recall   |
|:-------------|:-------|:--------|:--------|:---------|:-----------------|:--------|:-----------|:------------|:---------|:-------|:----------|:-------------|:-----------|
| baseline     | I      | yolo11n | 384     | 6        | —                | 0.0771  | 0.0391     | 0.3546      | 0.1190   | 0.1782 | +0.0000   | +0.0000      | +0.0000    |
| exp_imgsz512 | III    | yolo11n | 512     | 6        | imgsz: 384→512   | 0.1068  | 0.0568     | 0.2355      | 0.1575   | 0.1888 | +0.0297   | +0.0177      | +0.0385    |

**Efficiency** (latency = batch-1 end-to-end on the evaluation device)

| Run          | Model   | imgsz   | Params (M)   | GFLOPs   | Weights (MB)   | Train time (h)   | Latency b=1 (ms)   | FPS b=1   |
|:-------------|:--------|:--------|:-------------|:---------|:---------------|:-----------------|:-------------------|:----------|
| baseline     | yolo11n | 384     | 2.61         | 2.35     | 5.46           | 0.06             | 10.49              | 95.30     |
| exp_imgsz512 | yolo11n | 512     | 2.61         | 4.20     | 5.47           | 0.08             | 12.35              | 81.00     |

**Per-class mAP50-95**

|                 | baseline   | exp_imgsz512   |
|:----------------|:-----------|:---------------|
| pedestrian      | 0.0220     | 0.0372         |
| people          | 0.0105     | 0.0200         |
| bicycle         | 0.0005     | 0.0012         |
| car             | 0.2102     | 0.2864         |
| van             | 0.0383     | 0.0625         |
| truck           | 0.0184     | 0.0441         |
| tricycle        | 0.0097     | 0.0111         |
| awning-tricycle | 0.0051     | 0.0151         |
| bus             | 0.0585     | 0.0689         |
| motor           | 0.0182     | 0.0211         |
