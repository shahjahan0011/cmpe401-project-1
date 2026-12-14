# CMPE 401 Project 1 · YOLO11 on VisDrone

**Team:** Jahan Shah and Bheema Marabai

We fine-tune COCO-pretrained YOLO11n to detect ten object classes in aerial photographs. The first experiment tests whether higher input resolution recovers detail for small objects. A second experiment changes the training procedure of the better validation configuration.

## Data and evaluation

We use the official VisDrone2019-DET splits. Ultralytics converts the scored bounding boxes to YOLO format and omits annotations marked as ignored, including classes 0 and 11. The ten evaluated classes include pedestrians, bicycles, several vehicle types, and motors.

| Split | Images | Use |
| --- | ---: | --- |
| Training | 640 sampled from 6,471 | Update model weights |
| Validation | 548 | Inspect training, select checkpoints, and compare configurations |
| Test-dev | 1,610 | Evaluate the configuration selected on validation |

Each run draws the same 640 files by sampling the sorted training filenames without replacement using seed 0. The training manifests provide the exact image IDs. All runs start from the same pretrained checkpoint, train for six epochs, and use physical batch size 16 and nominal batch size 64. SGD uses initial learning rate 0.01, momentum 0.937, weight decay 0.0005, and one warm-up epoch. The baseline linearly decays the learning rate toward 1% of its initial value. Mosaic remains enabled throughout the training budget. The runs use the Apple M5 GPU through MPS. Some MPS operations lack deterministic implementations. The short budget and single training seed limit conclusions about full-data performance and stability between runs.

The training logs record box regression, classification, and distribution focal loss. Reported losses are their sum. Training loss uses augmented images, and validation loss uses unaugmented images. Compare trends across epochs when diagnosing convergence and overfitting. Ultralytics selects each checkpoint by validation fitness, which for these detection runs is mAP50–95. Standalone evaluation permits up to 500 detections per image and uses the run's input size. mAP50 averages per-class precision–recall area at IoU 0.50. mAP50–95 averages across IoU thresholds 0.50 through 0.95, so it also reflects localization accuracy.

## Baseline and fitting analysis

The baseline trains and evaluates at 384 pixels. The 640-image sample has 34,207 converted boxes, including 14,742 cars, 7,859 pedestrians, 541 buses, and 286 awning-tricycles. This gives the detector many objects per image but relatively few examples of some classes. YOLO11n's modest capacity and the 384-pixel input can make it harder to represent small objects.

![Baseline training and validation losses with validation mAP, precision, and recall](report/figures/baseline_losses.png)

Total training loss fell from 6.63 to 4.94, and validation loss fell from 8.87 to its minimum of 4.68 at epoch 6. Validation mAP50–95 increased from 0.55% to 3.85% over the same epochs. Validation loss still fell about 2.9% per epoch over the last three epochs. The curves show little evidence of overfitting because both losses improved through the final epoch. Low recall and continued improvement point to incomplete convergence. A larger training subset could improve coverage of rare classes, and a higher-capacity model could learn more detailed features. The experiment isolates input resolution, so the separate effects of dataset size and model capacity remain uncertain. [Epoch log](results/baseline/results.csv) · [Fit analysis](results/baseline/fit_diagnosis.json)

The best checkpoint scored 7.71% mAP50, 3.91% mAP50–95, 35.46% precision, and 11.90% recall in standalone validation. Cars reached 21.02% AP50–95 and accounted for over 43% of the training boxes. Bicycles and awning-tricycles reached 0.05% and 0.51% AP50–95. Their recall rounds to zero at the operating point used for the precision and recall summary. [Per-class metrics](results/baseline/metrics_val.json) · [Confusion matrix](results/baseline/val_confusion_matrix_normalized.png)

## Controlled resolution experiment

The comparison raises training and evaluation resolution from 384 to 512 pixels. Model architecture, starting weights, train/validation data, epochs, batch size, optimizer, learning rate schedule, and augmentation remain fixed. Resizing each validation image so its long side matches the input size leaves 72.7% of annotated boxes with a short side below eight pixels at 384, versus 57.6% at 512. That scale is comparable to the stride of YOLO11's finest detection head, so larger inputs may improve small-object recall. The nominal square input area increases by about 78%, which also increases convolutional work.

| Validation model | mAP50 | mAP50–95 | Precision | Recall | GFLOPs | Batch-1 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 px, linear LR | 7.71% | 3.91% | 35.46% | 11.90% | 2.35 | 10.49 ms |
| 512 px, linear LR | 10.68% | 5.68% | 23.55% | 15.75% | 4.20 | 12.35 ms |

The 512-pixel run gained 1.77 percentage points of mAP50–95 and 3.85 points of recall. Precision fell at the reported operating point. AP50–95 rose in all ten classes, with the largest gains for car (+7.62 points), truck (+2.57), and van (+2.42). Pedestrians gained 1.52 points and bicycles gained 0.07. The recall result agrees with the resolution hypothesis at the dataset level. The per-class results show where the gains were concentrated. These comparisons pool object sizes within each class.

The model size stayed at roughly 2.61 million parameters. The extra resolution raised reported computation from 2.35 to 4.20 GFLOPs and measured end-to-end batch-1 latency by 1.86 ms on the M5. Each latency averages 100 validation images after 10 warm-up calls. We used the 512-pixel configuration for Part IV because it had higher validation mAP50–95. [Full accuracy and efficiency tables](results/tables/part3_val.md) · [512 px epoch log](results/exp_imgsz512/results.csv)

![Training curves for the 384- and 512-pixel runs](report/figures/overlay_part3.png)

## Iterative improvement

The 512-pixel validation loss reached its minimum of 4.36 in the final epoch and was still falling about 3.1% per epoch over the last three epochs. The run's mAP50–95 also peaked at epoch 6. Motivated by those trends, we changed only the schedule from linear decay to cosine annealing. Cosine annealing keeps a larger learning rate early, then uses smaller steps later. We tested whether that allocation of the same six epochs improved validation mAP50–95. The new run started from the same COCO checkpoint and used the same dataset, resolution, optimizer, and warm-up. [Fit analysis for the 512 px run](results/exp_imgsz512/fit_diagnosis.json)

| 512 px validation model | mAP50 | mAP50–95 | Precision | Recall | Final validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear decay | 10.68% | 5.68% | 23.55% | 15.75% | 4.3642 |
| Cosine annealing | 10.69% | 5.64% | 28.63% | 15.87% | 4.3371 |

Cosine annealing slightly lowered the final loss and improved precision by 5.08 points at the reported operating point. Recall rose by 0.12 points and mAP50–95 fell by 0.04 points. Both validation losses reached their minima at epoch 6. The two runs achieved similar average precision under this budget, and the single-seed experiment gives limited evidence for a schedule effect. We selected the 512-pixel linear run for test-dev using the higher validation mAP50–95. [Full comparison](results/tables/part4_val.md) · [Cosine epoch log](results/imp_cos_lr/results.csv)

![Learning curves under the linear and cosine schedules](report/figures/overlay_part4.png)

## Held-out test-dev results

The selected 512-pixel linear model scored **9.83% mAP50, 5.07% mAP50–95, 19.06% precision, and 13.92% recall** over all 1,610 test-dev images. Its average batch-1 latency was 12.53 ms on the M5. Cars had the highest AP50–95 at 20.85%, followed by buses at 13.96%. The low overall recall shows how many detections the model still misses in dense scenes. Under this training budget, raising resolution provided the larger validation gain, while the learning-rate experiment left average precision nearly unchanged. [Test-dev table](results/tables/final_test.md) · [Per-class results](results/exp_imgsz512/metrics_test.json) · [Confusion matrix](results/exp_imgsz512/test_confusion_matrix_normalized.png)

## Reproduce

Use Python 3.12 and install the pinned packages. The first run downloads and converts VisDrone and fetches the COCO-pretrained YOLO11n checkpoint. On macOS, `DEVICE=mps` uses the GPU. On CUDA, set `DEVICE=0`. Leaving `DEVICE` unset auto-selects the device. On any device use the same settings for all comparisons.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export CMPE401_OUTPUT_ROOT="$PWD/reproduction"

./run_all.sh part1
./run_all.sh part2
./run_all.sh part3
./run_all.sh part4 imp_cos_lr
./run_all.sh final exp_imgsz512
```

The experiment registry is in [`configs/experiments.yaml`](configs/experiments.yaml). The supplied `results/` stores the epoch logs, dataset manifests, metrics, and comparison tables. The supplied `report/figures/` stores the analysis figures. The commands above write fresh results and figures under `reproduction/`. They also regenerate the checkpoints under `reproduction/runs/<run>/weights/`.

## Team contributions

Both teammates contributed to the experiment comparisons, interpretation of the results, and report.

- **Bheema Marabai** supplied the original YOLO11/VisDrone project, including the training and evaluation scripts, experiment configurations, and report template. [Original project import](https://github.com/shahjahan0011/cmpe401-project-1/commit/58592fcc7eb45c0e379f2cd928a0817cf78395ce)
- **Jahan Shah** coordinated the follow-up experiments, result verification, and GitHub submission with Codex assistance on the pipeline and documentation. [Experiment results and report](https://github.com/shahjahan0011/cmpe401-project-1/commit/7918614a8d9a2cb5d61e2b50a244e91644420f09)

## Sources

- [VisDrone2019-DET dataset](https://github.com/VisDrone/VisDrone-Dataset)
- [Ultralytics VisDrone data configuration and conversion](https://docs.ultralytics.com/datasets/detect/visdrone/)
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
