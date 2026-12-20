"""Child 1 - See: image -> class-agnostic boxes + crops.

Model: YOLO11n (Ultralytics, AGPL-3.0, 2.6M params) fine-tuned by us on boxes
produced by the parent. It is deliberately *class-agnostic* (single class
"part"): its one job is "where are the objects?". Naming them is child 2's job,
which keeps the detector small and lets it find objects that are not in the
catalogue (so they can be escalated rather than missed).

Backends: PyTorch .pt, ONNX fp32, or ONNX INT8 (set SEE_BACKEND=pt|onnx|int8).
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from smartcam.config import SEE_WEIGHTS, SEE_ONNX, SEE_ONNX_INT8, Thresholds
from smartcam.schemas import Box, ModelInfo, SeeResponse

CROP_PAD = 0.08  # context around the box helps the embedding model


def b64_to_image(s: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")


def image_to_b64(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def pad_crop(img: Image.Image, xyxy, pad: float = CROP_PAD) -> Image.Image:
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    W, H = img.size
    return img.crop((max(0, x1 - pad * w), max(0, y1 - pad * h), min(W, x2 + pad * w), min(H, y2 + pad * h)))


class SeeChild:
    def __init__(self, backend: str | None = None, weights: Path | None = None, imgsz: int = 640):
        from ultralytics import YOLO
        backend = backend or os.environ.get("SEE_BACKEND", "pt")
        if weights is None:
            weights = {"pt": SEE_WEIGHTS, "onnx": SEE_ONNX, "int8": SEE_ONNX_INT8}[backend]
        self.backend, self.weights, self.imgsz = backend, Path(weights), imgsz
        self.model = YOLO(str(self.weights), task="detect")
        self.th = Thresholds.load()
        self.info = ModelInfo(name=f"yolo11n-parts-{backend}", version=self.weights.stem)
        self.detect(Image.new("RGB", (imgsz, imgsz)))  # warm-up

    def detect(self, img: Image.Image) -> list[tuple[list[float], float]]:
        res = self.model.predict(img, imgsz=self.imgsz, conf=self.th.det_min, iou=0.5,
                                 max_det=20, verbose=False, device="cpu")[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        order = np.argsort(-conf)
        return [([float(v) for v in xyxy[i]], float(conf[i])) for i in order]

    def __call__(self, frame_id: str, img: Image.Image) -> SeeResponse:
        t0 = time.perf_counter()
        dets = self.detect(img)
        boxes = [Box(box_id=i, xyxy=[round(v, 1) for v in b], confidence=round(c, 4),
                     crop_b64=image_to_b64(pad_crop(img, b)))
                 for i, (b, c) in enumerate(dets)]
        return SeeResponse(frame_id=frame_id, image_size=list(img.size), boxes=boxes,
                           confidence=max((b.confidence for b in boxes), default=0.0),
                           latency_ms=(time.perf_counter() - t0) * 1000, model=self.info)
