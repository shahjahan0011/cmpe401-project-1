# CMPE 401 Project 1 · YOLO11 on VisDrone

**Team:** Jahan Shah and Bheema Marabai

We fine-tune COCO-pretrained YOLO11n to detect ten object classes in aerial photographs. We measure the effects of input resolution, training-set size, and learning-rate strategy, compare YOLO11n with YOLOv8n, and evaluate the selected model on held-out images.

## Data and evaluation

We use the official VisDrone2019-DET splits. Ultralytics converts the scored bounding boxes to YOLO format and omits annotations marked as ignored, including classes 0 and 11. The ten evaluated classes include pedestrians, bicycles, several vehicle types, and motors.

| Split | Images | Use |
| --- | ---: | --- |
| Training | 640 sampled images or all 6,471 images | Update model weights |
| Validation | 548 | Inspect training, select checkpoints, and compare configurations |
| Test-dev | 1,610 | Evaluate the configuration selected on validation |

The subset experiments draw the same 640 files by sampling the sorted training filenames without replacement using seed 0. The training manifests provide the exact image IDs. The original comparisons train for six epochs and use physical batch size 16 and nominal batch size 64. SGD uses initial learning rate 0.01, momentum 0.937, weight decay 0.0005, and one warm-up epoch. The baseline linearly decays the learning rate toward 1% of its initial value. Mosaic remains enabled throughout the training budget. The runs use the Apple M5 GPU through MPS. Some MPS operations lack deterministic implementations. The short budget and single training seed limit conclusions about convergence and stability between runs.

The training logs record box regression, classification, and distribution focal loss. Reported losses are their sum. Training loss uses augmented images, and validation loss uses unaugmented images. Compare trends across epochs when diagnosing convergence and overfitting. Ultralytics selects each checkpoint by validation fitness, which for these detection runs is mAP50–95. Standalone evaluation permits up to 500 detections per image and uses the run's input size. mAP50 averages per-class precision–recall area at IoU 0.50. mAP50–95 averages across IoU thresholds 0.50 through 0.95, so it also reflects localization accuracy.

## Baseline and fitting analysis · Parts I–II

The baseline trains and evaluates at 384 pixels. The 640-image sample has 34,207 converted boxes, including 14,742 cars, 7,859 pedestrians, 541 buses, and 286 awning-tricycles. This gives the detector many objects per image but relatively few examples of some classes. YOLO11n's modest capacity and the 384-pixel input can make it harder to represent small objects.

![Baseline training and validation losses with validation mAP, precision, and recall](report/figures/baseline_losses.png)

Total training loss fell from 6.63 to 4.94, and validation loss fell from 8.87 to its minimum of 4.68 at epoch 6. Validation mAP50–95 increased from 0.55% to 3.85% over the same epochs. Validation loss still fell about 2.9% per epoch over the last three epochs. The curves show little evidence of overfitting because both losses improved through the final epoch. Low recall and continued improvement point to incomplete convergence. A larger training subset could improve coverage of rare classes, and a higher-capacity model could learn more detailed features. The experiment isolates input resolution, so the separate effects of dataset size and model capacity remain uncertain. [Epoch log](results/baseline/results.csv) · [Fit analysis](results/baseline/fit_diagnosis.json)

The best checkpoint scored 7.71% mAP50, 3.91% mAP50–95, 35.46% precision, and 11.90% recall in standalone validation. Cars reached 21.02% AP50–95 and accounted for over 43% of the training boxes. Bicycles and awning-tricycles reached 0.05% and 0.51% AP50–95. Their recall rounds to zero at the operating point used for the precision and recall summary. [Per-class metrics](results/baseline/metrics_val.json) · [Confusion matrix](results/baseline/val_confusion_matrix_normalized.png)

## Controlled resolution experiment · Part III

The comparison raises training and evaluation resolution from 384 to 512 pixels. Model architecture, starting weights, train/validation data, epochs, batch size, optimizer, learning rate schedule, and augmentation remain fixed. Resizing each validation image so its long side matches the input size leaves 72.7% of annotated boxes with a short side below eight pixels at 384, versus 57.6% at 512. That scale is comparable to the stride of YOLO11's finest detection head, so larger inputs may improve small-object recall. The nominal square input area increases by about 78%, which also increases convolutional work.

| Validation model | mAP50 | mAP50–95 | Precision | Recall | GFLOPs | Batch-1 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 px, linear LR | 7.71% | 3.91% | 35.46% | 11.90% | 2.35 | 10.49 ms |
| 512 px, linear LR | 10.68% | 5.68% | 23.55% | 15.75% | 4.20 | 12.35 ms |

The 512-pixel run gained 1.77 percentage points of mAP50–95 and 3.85 points of recall. Precision fell at the reported operating point. AP50–95 rose in all ten classes, with the largest gains for car (+7.62 points), truck (+2.57), and van (+2.42). Pedestrians gained 1.52 points and bicycles gained 0.07. The recall result agrees with the resolution hypothesis at the dataset level. The per-class results show where the gains were concentrated. These comparisons pool object sizes within each class.

The model size stayed at roughly 2.61 million parameters. The extra resolution raised reported computation from 2.35 to 4.20 GFLOPs and measured end-to-end batch-1 latency by 1.86 ms on the M5. Each latency averages 100 validation images after 10 warm-up calls. We used the 512-pixel configuration for Part IV because it had higher validation mAP50–95. [Full accuracy and efficiency tables](results/tables/part3_val.md) · [512 px epoch log](results/exp_imgsz512/results.csv)

![Training curves for the 384- and 512-pixel runs](report/figures/overlay_part3.png)

## Learning-rate experiment · Part IV

The 512-pixel validation loss reached its minimum of 4.36 in the final epoch and was still falling about 3.1% per epoch over the last three epochs. The run's mAP50–95 also peaked at epoch 6. Motivated by those trends, we changed only the schedule from linear decay to cosine annealing. Cosine annealing keeps a larger learning rate early, then uses smaller steps later. We tested whether that allocation of the same six epochs improved validation mAP50–95. The new run started from the same COCO checkpoint and used the same dataset, resolution, optimizer, and warm-up. [Fit analysis for the 512 px run](results/exp_imgsz512/fit_diagnosis.json)

| 512 px validation model | mAP50 | mAP50–95 | Precision | Recall | Final validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear decay | 10.68% | 5.68% | 23.55% | 15.75% | 4.3642 |
| Cosine annealing | 10.69% | 5.64% | 28.63% | 15.87% | 4.3371 |

Cosine annealing slightly lowered the final loss and improved precision by 5.08 points at the reported operating point. Recall rose by 0.12 points and mAP50–95 fell by 0.04 points. Both validation losses reached their minima at epoch 6. The two runs achieved similar average precision under this budget, and the single-seed experiment gives limited evidence for a schedule effect. We selected the 512-pixel linear run for test-dev using the higher validation mAP50–95. [Full comparison](results/tables/part4_val.md) · [Cosine epoch log](results/imp_cos_lr/results.csv)

![Learning curves under the linear and cosine schedules](report/figures/overlay_part4.png)

## YOLO version comparison · Part V

We compared COCO-pretrained YOLO11n and YOLOv8n on the same 640 training images and 548 validation images at 384 pixels. Both used the baseline optimizer, linear schedule, augmentation, batch size, and six-epoch budget.

| Model | mAP50 | mAP50–95 | Precision | Recall | Parameters | GFLOPs | Batch-1 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11n | 7.71% | 3.91% | 35.46% | 11.90% | 2.61 M | 2.35 | 10.49 ms |
| YOLOv8n | 7.49% | 3.70% | 27.34% | 11.86% | 3.14 M | 3.15 | 9.94 ms |

YOLO11n used about 17% fewer parameters and 25% fewer reported FLOPs. It gained 0.21 points of mAP50–95 with almost identical recall. YOLOv8n was 0.55 ms faster in this batch-1 measurement, which illustrates how measured latency depends on implementation and hardware as well as FLOPs. The accuracy gap is small and comes from one seed with each model's own COCO checkpoint. [Full version comparison](results/tables/part5_val.md) · [Per-class comparison](report/figures/part5_val_per_class.png)

## Training-set size and final refinement

We expanded the 512-pixel linear run from 640 to all 6,471 training images while keeping the checkpoint, resolution, optimizer, augmentation, and six-epoch schedule fixed. The full set had 343,205 converted annotations, including 3,246 awning-tricycle boxes compared with 286 in the subset. With epochs fixed, the larger set increases both annotation coverage and the number of optimizer steps per epoch.

Full-data training raised validation mAP50 from 10.68% to 20.07%, mAP50–95 from 5.68% to 10.84%, and recall from 15.75% to 23.26%. Parameter count and GFLOPs stayed fixed. Bus AP50–95 rose from 6.89% to 19.33%, while bicycle AP50–95 reached only 0.58%. Validation loss reached its minimum of 3.85 at epoch 6 and continued to fall by about 2.6% per epoch over the final three epochs. [Full-data comparison](results/tables/full_val.md) · [Learning curves](report/figures/overlay_full.png)

Since the full-data model was still learning at the end of its budget, we fine-tuned its best checkpoint for four more epochs with a fresh SGD optimizer. We lowered the initial learning rate from 0.01 to 0.001 and removed warm-up because the detector had already adapted to VisDrone. The stage tests the combined effect of additional training and smaller updates.

| Full-data validation model | mAP50 | mAP50–95 | Precision | Recall | Final validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six-epoch checkpoint | 20.07% | 10.84% | 32.85% | 23.26% | 3.8531 |
| After four refinement epochs | 21.17% | 11.47% | 33.95% | 24.52% | 3.7614 |

Refinement improved validation mAP50–95 by 0.63 percentage points and recall by 1.26 points. The validation loss kept falling, with a slower decline than in the first training stage. We selected the refined checkpoint by validation mAP50–95. [Refinement comparison](results/tables/refine_val.md) · [Learning curves](report/figures/overlay_refine.png)

## Recall by object size

We defined small objects using a common reference for every model. When an image's long side is scaled to 384 pixels, a small object's box has a short side below eight pixels. This gives 28,167 small and 10,592 other validation boxes. We compare recall at confidence 0.05 using one-to-one, same-class matches with IoU of at least 0.50. This is a separate diagnostic from the operating-point recall in the mAP tables.

| Model | Small-box recall | Other-box recall |
| --- | ---: | ---: |
| 384 px, 640 training images | 12.89% | 56.02% |
| 512 px, 640 training images | 19.88% | 60.61% |
| 512 px, full training set | 31.30% | 71.73% |
| 512 px, full training set with refinement | 33.43% | 74.31% |

The controlled resolution change improved small-box recall by 6.99 points and other-box recall by 4.59 points. The largest gains came from scaling up the training data, and small boxes still had lower recall after refinement. [Matching counts and settings](results/tables/size_recall.json) · [Analysis code](scripts/size_recall.py)

## Held-out test-dev results

The selected model scored **19.12% mAP50, 10.07% mAP50–95, 30.95% precision, and 22.79% recall** on all 1,610 test-dev images. The 512-pixel subset run scored 5.07% mAP50–95 and the full-data run reached 8.96% before refinement. The selected model averaged 12.01 ms at batch size one on the M5. Latency is a local measurement and varies with system load. [Test-dev comparison](results/tables/final_test.md) · [Per-class results](results/imp_full_refine/metrics_test.json) · [Confusion matrix](results/imp_full_refine/test_confusion_matrix_normalized.png)

## VisDrone test-challenge predictions

We also ran the selected checkpoint on all 1,580 unlabeled test-challenge images using confidence 0.01, NMS IoU 0.60, and a 500-detection limit per image. The archive contains one correctly named result file per image and 337,727 detections in the official format. The labeled test-dev scores above are the measured accuracy results. [Challenge predictions](results/visdrone-test-challenge.zip) · [VisDrone submission format](https://github.com/VisDrone/VisDrone2018-DET-toolkit#det-submission-format)

## Reproduce

Run the commands from a checkout of this repository using Python 3.12. The first run downloads and converts VisDrone and fetches the COCO-pretrained checkpoints. On macOS, `DEVICE=mps` uses the GPU. On CUDA, set `DEVICE=0`. Leaving `DEVICE` unset auto-selects the device. On any device use the same settings for all comparisons.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export CMPE401_OUTPUT_ROOT="$PWD/reproduction"

./run_all.sh part1
./run_all.sh part2
./run_all.sh part3
./run_all.sh part4 imp_cos_lr
./run_all.sh part5
./run_all.sh full
./run_all.sh part4 imp_full_refine
./run_all.sh final baseline exp_imgsz512 imp_cos_lr cmp_yolov8n exp_full512 imp_full_refine
python scripts/size_recall.py baseline exp_imgsz512 exp_full512 imp_full_refine
```

The experiment registry is in [`configs/experiments.yaml`](configs/experiments.yaml). The supplied `results/` stores the epoch logs, dataset manifests, metrics, and comparison tables. The supplied `report/figures/` stores the analysis figures. The commands above write fresh results and figures under `reproduction/`. They also regenerate the checkpoints under `reproduction/runs/<run>/weights/`.

To regenerate the challenge archive, download and extract the [test-challenge images](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-challenge.zip) and run:

```bash
python scripts/challenge_submit.py imp_full_refine \
  --images /path/to/VisDrone2019-DET-test-challenge/images
```

## Team contributions

Both teammates contributed to the experiment comparisons, interpretation of the results, and report.

- **Bheema Marabai** supplied the original YOLO11/VisDrone project, including the training and evaluation scripts, experiment configurations, and report template. [Original project import](https://github.com/shahjahan0011/cmpe401-project-1/commit/58592fcc7eb45c0e379f2cd928a0817cf78395ce)
- **Jahan Shah** coordinated the follow-up experiments, result verification, and GitHub submission. [Experiment comparison](results/tables/part3_val.md) · [Held-out results](results/tables/final_test.md)

## Sources

- [VisDrone2019-DET dataset](https://github.com/VisDrone/VisDrone-Dataset)
- [Ultralytics VisDrone data configuration and conversion](https://docs.ultralytics.com/datasets/detect/visdrone/)
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
