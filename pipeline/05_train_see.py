"""Step 5 - Train child 1 (See): YOLO11n distilled from the parent's boxes.

Student: YOLO11n initialised from COCO-pretrained weights (Ultralytics,
AGPL-3.0). Targets: the parent's boxes only (single class "part").
This is "pseudo-label distillation": the teacher's hard boxes are the
student's training targets; the student is ~1400x smaller and ~100x faster.

Usage: python pipeline/05_train_see.py [--epochs 60] [--device mps|cpu|0]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam.config import ARTIFACTS, DATA, REPORTS, SEE_BASE, SEE_WEIGHTS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(SEE_BASE)
    model.train(data=str(DATA / "yolo" / "parts.yaml"), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, patience=20, seed=0, deterministic=True,
                project=str(ARTIFACTS / "see_runs"), name="train", exist_ok=True,
                workers=2, cos_lr=True, close_mosaic=10, plots=True, verbose=False,
                # augmentations that mimic a fixed overhead camera: light, blur, small rotations
                degrees=10, hsv_v=0.5, fliplr=0.5, flipud=0.2)
    run = ARTIFACTS / "see_runs" / "train"
    SEE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / "weights" / "best.pt", SEE_WEIGHTS)
    REPORTS.mkdir(exist_ok=True)
    for f in ("results.png", "BoxPR_curve.png", "PR_curve.png"):
        if (run / f).exists():
            shutil.copy(run / f, REPORTS / f"see_{f}")
    print(f"saved {SEE_WEIGHTS}")


if __name__ == "__main__":
    main()
