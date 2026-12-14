**Split:** VisDrone-DET `val` · Δ columns are relative to `exp_full512`

**Accuracy**

| Run             | Part   | Model   | imgsz   | Epochs   | Change vs base                                                                 | mAP50   | mAP50-95   | Precision   | Recall   | F1     | Δ mAP50   | Δ mAP50-95   | Δ Recall   |
|:----------------|:-------|:--------|:--------|:---------|:-------------------------------------------------------------------------------|:--------|:-----------|:------------|:---------|:-------|:----------|:-------------|:-----------|
| exp_full512     | III    | yolo11n | 512     | 6        | train_images: 640→6471                                                         | 0.2007  | 0.1084     | 0.3285      | 0.2326   | 0.2724 | +0.0000   | +0.0000      | +0.0000    |
| imp_full_refine | IV     | yolo11n | 512     | 4        | epochs: 6→4; lr0: 0.01→0.001; start_from: None→exp_full512; warmup_epochs: 1→0 | 0.2117  | 0.1147     | 0.3395      | 0.2452   | 0.2847 | +0.0110   | +0.0063      | +0.0126    |

**Efficiency** (latency = batch-1 end-to-end on the evaluation device)

| Run             | Model   | imgsz   | Params (M)   | GFLOPs   | Weights (MB)   | Train time (h)   | Latency b=1 (ms)   | FPS b=1   |
|:----------------|:--------|:--------|:-------------|:---------|:---------------|:-----------------|:-------------------|:----------|
| exp_full512     | yolo11n | 512     | 2.61         | 4.20     | 5.47           | 0.72             | 17.59              | 56.90     |
| imp_full_refine | yolo11n | 512     | 2.61         | 4.20     | 5.47           | 0.54             | 10.97              | 91.20     |

**Per-class mAP50-95**

|                 | exp_full512   | imp_full_refine   |
|:----------------|:--------------|:------------------|
| pedestrian      | 0.0728        | 0.0792            |
| people          | 0.0402        | 0.0445            |
| bicycle         | 0.0058        | 0.0071            |
| car             | 0.3775        | 0.3885            |
| van             | 0.1473        | 0.1540            |
| truck           | 0.1028        | 0.1162            |
| tricycle        | 0.0554        | 0.0557            |
| awning-tricycle | 0.0286        | 0.0382            |
| bus             | 0.1933        | 0.1923            |
| motor           | 0.0607        | 0.0712            |
