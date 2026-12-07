**Split:** VisDrone-DET `val` · Δ columns are relative to `exp_imgsz512`

**Accuracy**

| Run          | Part   | Model   | imgsz   | Epochs   | Change vs base     | mAP50   | mAP50-95   | Precision   | Recall   | F1     | Δ mAP50   | Δ mAP50-95   | Δ Recall   |
|:-------------|:-------|:--------|:--------|:---------|:-------------------|:--------|:-----------|:------------|:---------|:-------|:----------|:-------------|:-----------|
| exp_imgsz512 | III    | yolo11n | 512     | 6        | imgsz: 384→512     | 0.1068  | 0.0568     | 0.2355      | 0.1575   | 0.1888 | +0.0000   | +0.0000      | +0.0000    |
| imp_cos_lr   | IV     | yolo11n | 512     | 6        | cos_lr: False→True | 0.1069  | 0.0564     | 0.2863      | 0.1587   | 0.2042 | +0.0001   | -0.0004      | +0.0012    |

**Efficiency** (latency = batch-1 end-to-end on the evaluation device)

| Run          | Model   | imgsz   | Params (M)   | GFLOPs   | Weights (MB)   | Train time (h)   | Latency b=1 (ms)   | FPS b=1   |
|:-------------|:--------|:--------|:-------------|:---------|:---------------|:-----------------|:-------------------|:----------|
| exp_imgsz512 | yolo11n | 512     | 2.61         | 4.20     | 5.47           | 0.08             | 12.35              | 81.00     |
| imp_cos_lr   | yolo11n | 512     | 2.61         | 4.20     | 5.47           | 0.07             | 12.19              | 82.00     |

**Per-class mAP50-95**

|                 | exp_imgsz512   | imp_cos_lr   |
|:----------------|:---------------|:-------------|
| pedestrian      | 0.0372         | 0.0374       |
| people          | 0.0200         | 0.0219       |
| bicycle         | 0.0012         | 0.0010       |
| car             | 0.2864         | 0.2893       |
| van             | 0.0625         | 0.0644       |
| truck           | 0.0441         | 0.0396       |
| tricycle        | 0.0111         | 0.0105       |
| awning-tricycle | 0.0151         | 0.0103       |
| bus             | 0.0689         | 0.0616       |
| motor           | 0.0211         | 0.0281       |
