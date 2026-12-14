**Split:** VisDrone-DET `val` · Δ columns are relative to `baseline`

**Accuracy**

| Run         | Part   | Model   | imgsz   | Epochs   | Change vs base               | mAP50   | mAP50-95   | Precision   | Recall   | F1     | Δ mAP50   | Δ mAP50-95   | Δ Recall   |
|:------------|:-------|:--------|:--------|:---------|:-----------------------------|:--------|:-----------|:------------|:---------|:-------|:----------|:-------------|:-----------|
| baseline    | I      | yolo11n | 384     | 6        | —                            | 0.0771  | 0.0391     | 0.3546      | 0.1190   | 0.1782 | +0.0000   | +0.0000      | +0.0000    |
| cmp_yolov8n | V      | yolov8n | 384     | 6        | model: yolo11n.pt→yolov8n.pt | 0.0749  | 0.0370     | 0.2734      | 0.1186   | 0.1654 | -0.0022   | -0.0021      | -0.0004    |

**Efficiency** (latency = batch-1 end-to-end on the evaluation device)

| Run         | Model   | imgsz   | Params (M)   | GFLOPs   | Weights (MB)   | Train time (h)   | Latency b=1 (ms)   | FPS b=1   |
|:------------|:--------|:--------|:-------------|:---------|:---------------|:-----------------|:-------------------|:----------|
| baseline    | yolo11n | 384     | 2.61         | 2.35     | 5.46           | 0.06             | 10.49              | 95.30     |
| cmp_yolov8n | yolov8n | 384     | 3.14         | 3.15     | 6.46           | 0.04             | 9.94               | 100.60    |

**Per-class mAP50-95**

|                 | baseline   | cmp_yolov8n   |
|:----------------|:-----------|:--------------|
| pedestrian      | 0.0220     | 0.0201        |
| people          | 0.0105     | 0.0104        |
| bicycle         | 0.0005     | 0.0006        |
| car             | 0.2102     | 0.2091        |
| van             | 0.0383     | 0.0338        |
| truck           | 0.0184     | 0.0227        |
| tricycle        | 0.0097     | 0.0099        |
| awning-tricycle | 0.0051     | 0.0013        |
| bus             | 0.0585     | 0.0434        |
| motor           | 0.0182     | 0.0189        |
