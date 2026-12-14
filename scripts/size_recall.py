"""Measure validation recall by object size at a shared confidence threshold."""

import argparse
import json
from pathlib import Path

import numpy as np

from common import RESULTS_DIR, pick_device, run_dir


CONFIDENCE = 0.05
MATCH_IOU = 0.50
NMS_IOU = 0.70
REFERENCE_SIZE = 384
SMALL_SIDE = 8
MAX_DETECTIONS = 500


def match_labels(overlap):
    """Match each score-sorted prediction to its best unused same-class label."""
    matched = np.zeros(overlap.shape[1], dtype=bool)
    for scores in overlap:
        candidates = np.where(matched, -1.0, scores)
        best = int(candidates.argmax())
        if candidates[best] >= MATCH_IOU:
            matched[best] = True
    return matched


def bins_for_prediction(prediction):
    import torch
    from ultralytics.data.utils import img2label_paths
    from ultralytics.utils.metrics import box_iou

    label_file = Path(img2label_paths([prediction.path])[0])
    contents = label_file.read_text().strip()
    if not contents:
        return np.zeros(2, dtype=int), np.zeros(2, dtype=int)
    classes, cx, cy, width, height = np.loadtxt(contents.splitlines(), ndmin=2).T
    image_h, image_w = prediction.orig_shape
    short_side = np.minimum(width * image_w, height * image_h)
    bins = (short_side * REFERENCE_SIZE / max(image_h, image_w) >= SMALL_SIDE).astype(int)
    xyxy = np.column_stack((
        (cx - width / 2) * image_w, (cy - height / 2) * image_h,
        (cx + width / 2) * image_w, (cy + height / 2) * image_h,
    ))
    detections = prediction.boxes.cpu()
    order = detections.conf.argsort(descending=True, stable=True)
    overlap = box_iou(detections.xyxy[order], torch.tensor(xyxy, dtype=torch.float32)).numpy()
    overlap[detections.cls[order].numpy()[:, None] != classes] = -1
    matched = match_labels(overlap)
    return np.bincount(bins, minlength=2), np.bincount(bins[matched], minlength=2)


def evaluate(run, device):
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    meta = json.loads((RESULTS_DIR / run / "meta.json").read_text())
    config = meta["config"]
    dataset = check_det_dataset(config["data"])
    model = YOLO(str(run_dir(run) / "weights" / "best.pt"))
    predictions = model.predict(
        dataset["val"], imgsz=config["imgsz"], device=device, batch=8,
        conf=CONFIDENCE, iou=NMS_IOU, max_det=MAX_DETECTIONS, stream=True, verbose=False,
    )
    true_objects = np.zeros(2, dtype=int)
    matched_objects = np.zeros(2, dtype=int)
    images = 0
    for prediction in predictions:
        total, matched = bins_for_prediction(prediction)
        true_objects += total
        matched_objects += matched
        images += 1
    return {
        "images": images,
        "ground_truth_boxes": true_objects.tolist(),
        "matched_boxes": matched_objects.tolist(),
        "recall": (matched_objects / true_objects).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--device")
    args = parser.parse_args()

    device = pick_device(args.device)
    results = {run: evaluate(run, device) for run in args.runs}
    output = {
        "split": "val",
        "confidence": CONFIDENCE,
        "match_iou": MATCH_IOU,
        "nms_iou": NMS_IOU,
        "reference_long_side_px": REFERENCE_SIZE,
        "small_box_short_side_lt_px": SMALL_SIDE,
        "bin_order": ["small", "other"],
        "runs": results,
    }
    destination = RESULTS_DIR / "tables" / "size_recall.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
