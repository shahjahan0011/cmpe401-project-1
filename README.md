# Design, Optimization, and Comparative Evaluation of Modern YOLO Models for Real-World Object Detection

**CMPE 401 — Instructor-defined Project 1** · Bheema Marabai · UBC

Fine-tuning **YOLO11** on **VisDrone2019-DET** (drone imagery: small objects in dense scenes), with
a loss-curve fitting analysis, controlled experiments, a theory-driven improvement cycle, and a
multi-version YOLO comparison. Everything in this README can be regenerated with the scripts in `scripts/`.

> ✏️ = fill in after the run. Delete these markers before you submit.

---

## 0. Reproducing the results

### Setup (tested pipeline; macOS Apple Silicon / Linux CUDA / CPU)

```bash
git clone <this repo> && cd cmpe401-yolo-visdrone
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.backends.mps.is_available())"   # should print True on an M-series Mac
```

On the first training run, Ultralytics downloads VisDrone-DET (~2.3 GB) into `./datasets/VisDrone`
and converts the annotations to YOLO format. Images with the "ignored region" (0) and "others" (11)
categories are dropped, leaving 10 classes: pedestrian, people, bicycle, car, van, truck, tricycle,
awning-tricycle, bus, motor.

| Split | Images | Used for |
|---|---|---|
| train | 6,471 | training |
| val | 548 | model selection, all Part I–V comparisons |
| test-dev | 1,610 | final held-out numbers (`--split test`) |
| test-challenge | 1,580 (no public labels) | optional competition submission |

### Pipeline

| Stage | Command | What it produces |
|---|---|---|
| Timing probe | `./run_all.sh probe` | Checks your setup, downloads the data, and measures seconds per epoch |
| Part I | `caffeinate -i ./run_all.sh part1` | Baseline training run, metrics, and loss figure |
| Part II | `./run_all.sh part2` | Fit diagnosis (`results/baseline/fit_diagnosis.json`) |
| Part III | `caffeinate -i ./run_all.sh part3` | 960-px experiment and the `part3` comparison table |
| Part IV | `caffeinate -i ./run_all.sh part4 imp_cos_lr` (or `imp_regularize`) | Improvement run and the `part4` comparison table |
| Part V | `caffeinate -i ./run_all.sh part5` | YOLOv8n comparison and the `part5` comparison table |
| Final | `./run_all.sh final` | Test-dev numbers for every run |

All hyperparameters are in **`configs/experiments.yaml`**. Each experiment inherits from a `base` run
and overrides one thing; `train.py` prints that difference and stores it in `results/<run>/meta.json`.
An interrupted run continues from its last checkpoint with `python scripts/train.py <run> --resume`.

**Reproducibility:** `seed=0` and `deterministic=True`. The optimizer is pinned to SGD (lr0 0.01,
momentum 0.937, weight decay 5e-4), so Ultralytics' `optimizer=auto` cannot switch it. Each run
also records torch/ultralytics versions and the device in `meta.json`. Bit-exact results across
devices (MPS vs CUDA) are not guaranteed by PyTorch, so all reported runs use one device: ✏️ *Apple M2 Pro, MPS*.

**Batch size note:** the 960-px runs use `batch=8` because of memory. Ultralytics accumulates
gradients up to the nominal batch `nbs=64` in both cases, so the effective batch size, learning rate
and weight-decay scaling stay the same.

### Repository layout

```
configs/experiments.yaml   every run's hyperparameters (single source of truth)
scripts/train.py           train registered runs -> runs/<run>/ (weights, gitignored) + results/<run>/
scripts/evaluate.py        mAP/P/R, per-class AP, params, GFLOPs, batch-1 latency, confusion matrix
scripts/plot_losses.py     train-vs-val loss figures, cross-run overlays
scripts/diagnose_fit.py    quantitative over/under-fitting diagnosis
scripts/compare.py         comparison tables (markdown + csv) and per-class bar charts
scripts/challenge_submit.py  VisDrone-format submission files for test-challenge
results/                   committed summaries: results.csv, metrics_*.json, tables/
report/figures/            figures used in this README
```

---

## 1. Part I — Baseline

**Setting:** YOLO11n (COCO-pretrained), 640 px, 50 epochs, batch 16, SGD with lr0 = 0.01 and a
linear decay to lr0·0.01, 3 warm-up epochs, and Ultralytics default augmentation (mosaic off for the
last 10 epochs; HSV, scale 0.5, translate 0.1, fliplr 0.5). Seed 0.

![baseline losses](report/figures/baseline_losses.png)

| Metric (val) | Value |
|---|---|
| mAP50 | ✏️ |
| mAP50-95 | ✏️ |
| Precision | ✏️ |
| Recall | ✏️ |
| Params / GFLOPs | ✏️ |
| Training time | ✏️ h on M2 Pro (MPS) |

Per-class AP and the confusion matrix are in `results/baseline/metrics_val.json` and
`results/baseline/val_confusion_matrix_normalized.png`.
✏️ *Note which classes are weakest. In VisDrone these are usually bicycle, awning-tricycle and
tricycle (small and rare), and the classes most often confused are people↔pedestrian and car↔van.*

---

## 2. Part II — Loss curves and fitting analysis

Output of `python scripts/diagnose_fit.py baseline`:

| Quantity | Value |
|---|---|
| Val loss minimum (epoch) | ✏️ |
| Val loss final / rise from minimum | ✏️ |
| Val loss slope over last 20% of epochs | ✏️ %/epoch |
| Train loss slope over last 20% of epochs | ✏️ %/epoch |
| Val − train gap (mid → end) | ✏️ → ✏️ |
| Best mAP50-95 (epoch) / final | ✏️ |
| **Verdict** | ✏️ |

**Convergence behaviour.** ✏️ *Describe the shape of each curve. You should see a fast drop during
the first ~10 epochs, then a slow decline. When mosaic switches off at epoch 41, training loss steps
down sharply. This happens because the training images become un-augmented and easier, not because
the model learned something new. Validation loss often drops a little at the same point.*

**Why train loss can sit above validation loss.** YOLO computes training loss on heavily augmented
mosaic images, while validation uses clean, letterboxed images. The raw gap is therefore not a
reliable overfitting signal. This analysis uses the trend instead: where validation loss reaches its
minimum, whether it rises afterwards, and whether the gap widens.

**Overfitting?** ✏️ *Overfitting looks like this: val loss reaches its minimum well before the last
epoch and then rises, while train loss keeps falling, the gap widens, and mAP peaks and then drops.
State which of these you observe, citing the numbers in the table.*

**Underfitting?** ✏️ *Underfitting looks like this: both losses are still falling at epoch 50, they
stay close to each other, and mAP is still rising, all at a low absolute mAP. With YOLO11n this is
the expected outcome on VisDrone.*

**Causes — dataset size and model capacity** (the spec requires both):
- *Dataset size:* 6,471 training images is small next to COCO's 118k, but each VisDrone image
  contains many objects (dozens to hundreds), so there are plenty of box-level training examples.
  The harder problem is the domain shift from COCO's ground-level views to top-down drone views,
  combined with heavy class imbalance: cars and pedestrians dominate, while awning-tricycles and buses
  are rare. ✏️ *Explain how these factors relate to the curves you saw.*
- *Model capacity:* YOLO11n has about 2.6M parameters. Dense scenes full of tiny objects need
  fine-grained features, and at 640 px many VisDrone objects shrink to just a few pixels. A low-capacity
  model at low resolution is therefore limited by **bias** (underfitting) more than by **variance**.
  ✏️ *Confirm or refute this with your numbers. If you ran `exp_yolo11s`, cite it here.*

---

## 3. Part III — Controlled experiment: input resolution

| | |
|---|---|
| **Hypothesis** | VisDrone objects are tiny, and downsampling the ~2000×1500 source images to 640 px leaves many of them only a few pixels wide, below what the P3 (stride-8) head can resolve. Raising resolution to 960 px should increase recall and mAP, at roughly 2.25× the FLOPs. |
| **Controlled variable** | `imgsz`: 640 → 960 |
| **Held constant** | model (YOLO11n), epochs (50), optimizer, LR schedule, augmentation, seed, effective batch (nbs = 64) |

✏️ Paste `results/tables/part3_val.md` here.

![part 3 overlay](report/figures/overlay_part3.png)
![part 3 per-class](report/figures/part3_val_per_class.png)

**Analysis.** ✏️ *Does the gain come mainly from recall (more small objects found)? Which classes
improve most? Small classes such as pedestrian, people and bicycle should benefit more than bus and
truck. What does it cost in GFLOPs, latency and training time? Is the trade-off worth it for a real-time drone use case?*

**Conclusion.** ✏️ *State which configuration Part IV builds on, and why.*

---

## 4. Part IV — Iterative improvement

Baseline → Experimental settings → Controlled modification → Evaluation → Analysis → Conclusion

| Step | |
|---|---|
| **Baseline** | ✏️ the Part III winner (`exp_imgsz960` or `baseline`) — set `base:` in `experiments.yaml` |
| **Diagnosis that motivates the change** | ✏️ the Part II verdict for this base run |
| **Controlled modification** | ✏️ e.g. linear → **cosine LR schedule** (`imp_cos_lr`) *or* weight decay 5e-4 → 1e-3 + mixup/copy-paste (`imp_regularize`) |
| **Everything else** | Identical: same model, resolution, epochs, seed, effective batch |

**Justification (deep-learning principle).** ✏️ Keep the paragraph that matches your choice:

- *Cosine LR (for underfitting / not converged):* A linear schedule lowers the LR at a constant rate,
  so the middle of training already runs at a reduced LR. Cosine annealing keeps the LR near its peak
  for longer, which allows larger steps across the loss landscape, then drops it smoothly near the
  end so the weights settle into a minimum. In a fixed 50-epoch budget where the model is still
  improving, this should lower the final validation loss and raise mAP without adding parameters.
- *Regularization (for overfitting):* Raising L2 weight decay shrinks the weights and limits the
  model's effective capacity. MixUp and copy-paste add training samples from the same distribution
  as the data, especially extra instances of rare classes. Both narrow the generalization gap and
  push the validation-loss minimum to a later epoch.

✏️ Paste `results/tables/part4_val.md` here.

![part 4 overlay](report/figures/overlay_part4.png)

**Performance discussion.** ✏️ *Report Δ mAP50-95, Δ recall and the change in val-loss shape (did the
minimum move later? did the slope over the final epochs change?). If the improvement is smaller than
about 0.005 mAP, say that it may be within seed noise. A second seed (`seed: 1`) would settle the
question if you have time.*

**Conclusion.** ✏️

---

## 5. Part V (optional) — Multi-version comparison

Same data, resolution (640), epochs, optimizer, augmentation and seed. Only the architecture changes.

✏️ Paste `results/tables/part5_val.md` here (the accuracy table and the efficiency table: params, GFLOPs,
weights size, training time, batch-1 latency/FPS on the M2 Pro).

✏️ *Discuss the differences. YOLO11 uses C3k2 blocks and C2PSA spatial attention; YOLOv8 uses C2f
blocks. YOLO26 removes NMS and DFL, which targets lower latency. Compare the confusion matrices
(`results/<run>/val_confusion_matrix_normalized.png`).*

---

## 6. Final held-out results (VisDrone test-dev)

✏️ Paste `results/tables/final_test.md` here.

**VisDrone test-challenge (optional):**
`python scripts/challenge_submit.py <best_run> --images <test-challenge/images>` writes the
VisDrone-format zip to `results/challenge/`. ✏️ *Score, if you submitted.*

---

## 7. Summary

✏️ *Write 4–6 sentences: the baseline score, the Part II diagnosis, the effect of the Part III
variable, the Part IV improvement and its justification, and the best final model and its
speed–accuracy trade-off.*

## References

- Ultralytics YOLO11 — https://docs.ultralytics.com/models/yolo11/
- Ultralytics YOLO26 — https://docs.ultralytics.com/models/yolo26/
- Ultralytics code — https://github.com/ultralytics/ultralytics
- VisDrone dataset — https://github.com/VisDrone/VisDrone-Dataset
- Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts* (cosine LR), ICLR 2017
- Zhang et al., *mixup: Beyond Empirical Risk Minimization*, ICLR 2018
