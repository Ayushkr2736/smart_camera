"""Step 9 (stretch) - Export child 1 to ONNX and quantise to INT8.

* ONNX fp32 via Ultralytics export (opset 17, simplified).
* INT8 via ONNX Runtime *static* quantisation (QDQ, per-channel weights),
  calibrated on 64 TRAIN images. Only Conv layers are quantised; the detection
  head (model.23: box decoding / DFL) stays fp32 because quantising coordinate
  regression costs the most accuracy for the least speed.
Accuracy loss is measured in eval/evaluate.py (mAP@0.5 of pt vs onnx vs int8).
"""
from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam.config import DATA, SEE_ONNX, SEE_ONNX_INT8, SEE_WEIGHTS  # noqa: E402

IMGSZ = 640


def letterbox(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    s = IMGSZ / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    canvas = Image.new("RGB", (IMGSZ, IMGSZ), (114, 114, 114))
    canvas.paste(im, ((IMGSZ - im.width) // 2, (IMGSZ - im.height) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def main() -> None:
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from ultralytics import YOLO

    out = YOLO(str(SEE_WEIGHTS)).export(format="onnx", imgsz=IMGSZ, opset=17, simplify=True, dynamic=False)
    shutil.move(out, SEE_ONNX)
    print(f"onnx: {SEE_ONNX} ({SEE_ONNX.stat().st_size / 1e6:.1f} MB)")

    imgs = sorted((DATA / "yolo" / "train" / "images").glob("*.jpg"))
    random.Random(0).shuffle(imgs)
    calib = imgs[:64]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            p = next(self.it, None)
            return None if p is None else {"images": letterbox(p)}

    pre = SEE_ONNX.with_name("best_pre.onnx")
    quant_pre_process(str(SEE_ONNX), str(pre))
    import onnx
    nodes = [n.name for n in onnx.load(str(pre)).graph.node if "model.23" in n.name]
    quantize_static(str(pre), str(SEE_ONNX_INT8), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    op_types_to_quantize=["Conv"], nodes_to_exclude=nodes)
    pre.unlink()
    print(f"int8: {SEE_ONNX_INT8} ({SEE_ONNX_INT8.stat().st_size / 1e6:.1f} MB), "
          f"{len(nodes)} head nodes kept fp32")


if __name__ == "__main__":
    main()
