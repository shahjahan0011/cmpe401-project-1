"""Optional: write VisDrone-DET submission files for the test-challenge set.

VisDrone result format, one .txt per image, one line per detection:
  <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
with truncation/occlusion = -1. VisDrone categories: 1 pedestrian, 2 people, 3 bicycle, 4 car,
5 van, 6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor  (= Ultralytics class index + 1).

  python scripts/challenge_submit.py imp_cos_lr --images /path/to/VisDrone2019-DET-test-challenge/images
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import pick_device, results_dir, run_dir, RESULTS_DIR  # noqa: E402

MAX_DET = 500  # VisDrone evaluation counts at most 500 detections per image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--images", required=True, help="folder of test-challenge images")
    p.add_argument("--conf", type=float, default=0.01, help="low threshold: mAP rewards recall")
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--device", default=None)
    a = p.parse_args()

    from ultralytics import YOLO

    meta = json.loads((results_dir(a.run) / "meta.json").read_text())
    imgsz = meta["config"]["imgsz"]
    model = YOLO(str(run_dir(a.run) / "weights" / "best.pt"))
    out = RESULTS_DIR / "challenge" / a.run
    out.mkdir(parents=True, exist_ok=True)

    imgs = sorted(x for x in Path(a.images).iterdir() if x.is_file() and x.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not imgs:
        p.error("--images must contain VisDrone image files")
    expected = {img.stem for img in imgs}
    if len(expected) != len(imgs):
        p.error("each input image must have a distinct filename stem")
    print(f"[challenge] {len(imgs)} images, imgsz={imgsz}, conf={a.conf}")
    files = []
    with TemporaryDirectory() as temporary:
        manifest = Path(temporary) / "images.txt"
        manifest.write_text("\n".join(str(img.resolve()) for img in imgs) + "\n")
        predictions = model.predict(
            source=str(manifest), imgsz=imgsz, conf=a.conf, iou=a.iou, max_det=MAX_DET,
            batch=8, device=pick_device(a.device), stream=True, verbose=False,
        )
        for r in predictions:
            lines = []
            for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                lines.append(f"{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{s:.4f},{int(c) + 1},-1,-1")
            path = out / (Path(r.path).stem + ".txt")
            path.write_text("\n".join(lines) + ("\n" if lines else ""))
            files.append(path)
    if len(files) != len(imgs) or {path.stem for path in files} != expected:
        raise RuntimeError("Prediction files do not match the test-challenge image names")

    zp = out.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(f, f.name)
    print(f"[challenge] wrote {len(imgs)} result files -> {zp}")


if __name__ == "__main__":
    main()
