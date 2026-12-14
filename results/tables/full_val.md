**Split:** VisDrone-DET `val` · Δ columns are relative to `exp_imgsz512`

**Accuracy**

| Run          | Part   | Model   | imgsz   | Epochs   | Change vs base         | mAP50   | mAP50-95   | Precision   | Recall   | F1     | Δ mAP50   | Δ mAP50-95   | Δ Recall   |
|:-------------|:-------|:--------|:--------|:---------|:-----------------------|:--------|:-----------|:------------|:---------|:-------|:----------|:-------------|:-----------|
| exp_imgsz512 | III    | yolo11n | 512     | 6        | imgsz: 384→512         | 0.1068  | 0.0568     | 0.2355      | 0.1575   | 0.1888 | +0.0000   | +0.0000      | +0.0000    |
| exp_full512  | III    | yolo11n | 512     | 6        | train_images: 640→6471 | 0.2007  | 0.1084     | 0.3285      | 0.2326   | 0.2724 | +0.0939   | +0.0516      | +0.0751    |

**Efficiency** (latency = batch-1 end-to-end on the evaluation device)

| Run          | Model   | imgsz   | Params (M)   | GFLOPs   | Weights (MB)   | Train time (h)   | Latency b=1 (ms)   | FPS b=1   |
|:-------------|:--------|:--------|:-------------|:---------|:---------------|:-----------------|:-------------------|:----------|
| exp_imgsz512 | yolo11n | 512     | 2.61         | 4.20     | 5.47           | 0.08             | 12.35              | 81.00     |
| exp_full512  | yolo11n | 512     | 2.61         | 4.20     | 5.47           | 0.72             | 17.59              | 56.90     |

**Per-class mAP50-95**

|                 | exp_imgsz512   | exp_full512   |
|:----------------|:---------------|:--------------|
| pedestrian      | 0.0372         | 0.0728        |
| people          | 0.0200         | 0.0402        |
| bicycle         | 0.0012         | 0.0058        |
| car             | 0.2864         | 0.3775        |
| van             | 0.0625         | 0.1473        |
| truck           | 0.0441         | 0.1028        |
| tricycle        | 0.0111         | 0.0554        |
| awning-tricycle | 0.0151         | 0.0286        |
| bus             | 0.0689         | 0.1933        |
| motor           | 0.0211         | 0.0607        |
