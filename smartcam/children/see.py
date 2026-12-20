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
import binascii
import io
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from smartcam.config import (
    CROP_PAD,
    MAX_FRAME_BYTES,
    MAX_IMAGE_PIXELS,
    SEE_ONNX,
    SEE_ONNX_INT8,
    SEE_WEIGHTS,
    Thresholds,
)
from smartcam.schemas import Box, ModelInfo, SeeResponse

# Pillow raises DecompressionBombError above 2x this value; we also check below.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class ImageTooLarge(ValueError):
    pass


def b64_to_image(s: str) -> Image.Image:
    """Decode base64 JPEG/PNG to RGB with size limits (encoded bytes and pixel count).

    The pixel check happens on the header, *before* the pixels are decoded, so a
    small file that claims to be 100k x 100k never allocates its full bitmap.
    """
    if len(s) > MAX_FRAME_BYTES * 4 // 3 + 4:
        raise ImageTooLarge(f"encoded image exceeds {MAX_FRAME_BYTES} bytes")
    try:
        raw = base64.b64decode(s, validate=False)
    except binascii.Error as e:
        raise ValueError(f"invalid base64: {e}") from e
    img = Image.open(io.BytesIO(raw))
    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise ImageTooLarge(f"image {img.width}x{img.height} exceeds {MAX_IMAGE_PIXELS} pixels")
    return img.convert("RGB")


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
        self.th = Thresholds.load(require_calibrated=True)
        self.info = ModelInfo(name=f"yolo11n-parts-{backend}", version=self.weights.stem)
        self.detect(Image.new("RGB", (imgsz, imgsz)))  # warm-up

    def detect(self, img: Image.Image) -> list[tuple[list[float], float]]:
        results: Any = self.model.predict(img, imgsz=self.imgsz, conf=self.th.det_min, iou=0.5,
                                          max_det=20, verbose=False, device="cpu")
        res = results[0]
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
