"""Client for the parent (teacher) model served locally by Ollama.

The parent is Qwen2.5-VL-3B-Instruct (Ollama tag `qwen2.5vl:3b`, Q4_K_M, 3.2 GB, 3.75B params).
It is used
  1. offline, to auto-label raw images (boxes + names + descriptions),
  2. offline, to write catalogue text and decision traces for the Decide child,
  3. optionally at run time as an *escalation target* for low-confidence crops.
It always runs on localhost, so no outside API is ever called (constraint 3).
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
from typing import Any, Optional

import requests
from PIL import Image

from smartcam.config import OLLAMA_URL, PARENT_MODEL

# Qwen2.5-VL works on 28x28 pixel patches and reports boxes in *absolute pixel
# coordinates of the image it actually sees*. Ollama resizes every image with
# Qwen's `smart_resize` and a MINIMUM of 1024 visual tokens (802,816 px), so a
# 644x476 photo is seen - and boxed - at 1064x784. We measured this with
# synthetic red squares at 4 canvas sizes (ratios 1.02-2.33, all matching the
# formula below), and we map boxes back from that size to the original image.
PATCH = 28
PARENT_MAX_SIDE = 644  # 23 * 28: what we send (smaller upload; tokens are fixed anyway)
MIN_PIXELS = 1024 * PATCH * PATCH
MAX_PIXELS = 16384 * PATCH * PATCH


def smart_resize(w: int, h: int) -> tuple[int, int]:
    """Qwen2.5-VL resize rule, as applied inside Ollama. Returns (w, h) seen by the model."""
    hb = max(PATCH, round(h / PATCH) * PATCH)
    wb = max(PATCH, round(w / PATCH) * PATCH)
    if hb * wb > MAX_PIXELS:
        beta = math.sqrt(h * w / MAX_PIXELS)
        hb = math.floor(h / beta / PATCH) * PATCH
        wb = math.floor(w / beta / PATCH) * PATCH
    elif hb * wb < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (h * w))
        hb = math.ceil(h * beta / PATCH) * PATCH
        wb = math.ceil(w * beta / PATCH) * PATCH
    return wb, hb


def _to_parent_image(img: Image.Image) -> tuple[Image.Image, float, float]:
    """Image to send + factors that map model coordinates back to `img` pixels."""
    w, h = img.size
    s = min(PARENT_MAX_SIDE / max(w, h), 1.0)
    nw = max(PATCH, int(round(w * s / PATCH)) * PATCH)
    nh = max(PATCH, int(round(h * s / PATCH)) * PATCH)
    seen_w, seen_h = smart_resize(nw, nh)
    return img.resize((nw, nh), Image.Resampling.BICUBIC), w / seen_w, h / seen_h


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def chat(messages: list[dict], fmt: Optional[dict] = None, temperature: float = 0.0,
         timeout: int = 600, num_predict: int = 768) -> tuple[str, float]:
    t0 = time.perf_counter()
    body: dict[str, Any] = {
        "model": PARENT_MODEL, "messages": messages, "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict, "num_ctx": 2048,
                    "num_gpu": int(os.environ.get("PARENT_NUM_GPU", "99"))},  # all layers on Metal
        "keep_alive": "30m",
    }
    if fmt is not None:
        body["format"] = fmt
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"], (time.perf_counter() - t0) * 1000


def is_available(timeout: float = 2.0) -> bool:
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout).json()
        return any(m["name"].startswith(PARENT_MODEL.split(":")[0]) for m in tags.get("models", []))
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# 1. Auto-labelling
# --------------------------------------------------------------------------- #
MAX_OBJECTS = 8
OBJ_RE = re.compile(r'\{\s*"bbox_2d"\s*:\s*\[([^\]]*)\]\s*,\s*"label"\s*:\s*"([^"]*)"\s*,\s*"name"\s*:\s*"([^"]*)"\s*,'
                    r'\s*"description"\s*:\s*"([^"]*)"\s*\}')


def _box_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def _parse_objects(content: str) -> tuple[list[dict], bool]:
    """Full JSON parse; if the output was cut off, salvage every complete object."""
    try:
        return json.loads(content).get("objects", []), False
    except json.JSONDecodeError:
        objs = []
        for m in OBJ_RE.finditer(content):
            try:
                box = [float(v) for v in m.group(1).split(",")]
            except ValueError:
                continue
            objs.append({"bbox_2d": box, "label": m.group(2), "name": m.group(3), "description": m.group(4)})
        return objs, True


LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                    # length caps: without them the 3B model sometimes writes a paragraph
                    # into "name" until the output budget runs out and the JSON is cut off
                    "label": {"type": "string", "maxLength": 30},
                    "name": {"type": "string", "maxLength": 40},
                    "description": {"type": "string", "maxLength": 80},
                },
                "required": ["bbox_2d", "label", "name", "description"],
            },
            "maxItems": MAX_OBJECTS,  # stops the small VLM looping on the same object
        }
    },
    "required": ["objects"],
}


def label_prompt(part_names: list[str], w: int, h: int) -> str:
    names = ", ".join(f'"{n}"' for n in part_names)
    return (
        f"You are annotating images for a workbench camera that recognises parts and tools. "
        f"The image is {w}x{h} pixels.\n"
        f"Find every distinct physical object that is one of these catalogue types: {names}.\n"
        f"Also find any other single hand-held object (not a person, body part, furniture, wall, "
        f"floor, vehicle or plant) and give it the label \"other\".\n"
        f"For each object return:\n"
        f"- bbox_2d: [x1, y1, x2, y2] tight box in absolute pixel coordinates of this image\n"
        f"- label: exactly one of the catalogue types above, or \"other\"\n"
        f"- name: a short free-text name of what it is (e.g. \"claw hammer\", \"banana\")\n"
        f"- description: at most 10 words on colour, material and shape\n"
        f"List each physical object only once (at most {MAX_OBJECTS}). "
        f"Return JSON {{\"objects\": [...]}}. Return an empty list if there is nothing."
    )


def label_image(img: Image.Image, part_names: list[str]) -> dict[str, Any]:
    pimg, sx, sy = _to_parent_image(img)
    content, ms = chat(
        [{"role": "user", "content": label_prompt(part_names, *smart_resize(*pimg.size)), "images": [_b64(pimg)]}],
        fmt=LABEL_SCHEMA, num_predict=700)
    objs, truncated = _parse_objects(content)
    W, H = img.size
    out: list[dict] = []
    for o in objs:
        b = o.get("bbox_2d", [])
        if len(b) != 4:
            continue
        x1, y1, x2, y2 = b
        x1, x2 = sorted((max(0, min(W, x1 * sx)), max(0, min(W, x2 * sx))))
        y1, y2 = sorted((max(0, min(H, y1 * sy)), max(0, min(H, y2 * sy))))
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            continue
        label = o.get("label", "other").strip()
        box = [x1, y1, x2, y2]
        if any(_box_iou(box, k["xyxy"]) > 0.6 for k in out):
            continue  # duplicate of an object already listed
        out.append({"xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "label": label if label in part_names else "other",
                    "raw_label": label,
                    "name": o.get("name", "")[:60],
                    "description": o.get("description", "")[:160]})
    return {"objects": out, "parse_error": False, "truncated": truncated, "latency_ms": ms,
            "parent_size": list(pimg.size), "seen_size": list(smart_resize(*pimg.size))}


# --------------------------------------------------------------------------- #
# 3. Run-time escalation: "what is this crop?"
# --------------------------------------------------------------------------- #
def identify_crop(crop: Image.Image, part_names: list[str]) -> dict[str, Any]:
    pimg, _, _ = _to_parent_image(crop)
    schema = {"type": "object",
              "properties": {"label": {"type": "string"}, "confidence": {"type": "number"},
                             "reason": {"type": "string"}},
              "required": ["label", "confidence", "reason"]}
    prompt = (f"This is a crop from a workbench camera. Which of these catalogue types is it: "
              f"{', '.join(part_names)}? If it is none of them answer \"other\". "
              f"Give confidence 0-1 and a one-sentence reason. Return JSON.")
    content, ms = chat([{"role": "user", "content": prompt, "images": [_b64(pimg)]}], fmt=schema,
                       num_predict=128)
    try:
        d = json.loads(content)
    except json.JSONDecodeError:
        d = {"label": "other", "confidence": 0.0, "reason": "unparseable parent output"}
    d["latency_ms"] = ms
    return d


# --------------------------------------------------------------------------- #
# 1b. Open-vocabulary pass (for frames where the closed-vocabulary pass found nothing)
# --------------------------------------------------------------------------- #
# The audit showed the catalogue-constrained prompt makes the parent ignore objects
# that are not in the catalogue (2/116 found). Without boxes on unknown objects the
# detector would learn to ignore them, and they could never be escalated. So frames
# with no objects get a second, catalogue-free pass; names are mapped back to the
# catalogue by keyword, everything else becomes "other".
SYNONYMS = {
    "hammer": ["hammer", "mallet"], "screwdriver": ["screwdriver"], "wrench": ["wrench", "spanner"],
    "power drill": ["drill"], "scissors": ["scissor", "shears"], "chisel": ["chisel"],
    "flashlight": ["flashlight", "torch"], "calculator": ["calculator"], "stapler": ["stapler"],
    "adhesive tape": ["tape"], "ruler": ["ruler"], "computer mouse": ["mouse"],
    "light bulb": ["bulb", "lightbulb"], "knife": ["knife", "blade"], "pen": ["pen", "marker", "ballpoint"],
}


def map_name(name: str) -> str:
    n = name.lower()
    for label, keys in SYNONYMS.items():
        if any(k in n for k in keys):
            return label
    return "other"


def open_prompt(w: int, h: int) -> str:
    return (f"The image is {w}x{h} pixels. Find every distinct physical object that a person could pick "
            f"up and put on a workbench (any kind: tools, food, toys, cups, electronics, utensils...). "
            f"Ignore people, body parts, clothing being worn, furniture, walls, floor, vehicles and plants.\n"
            f"For each object return bbox_2d [x1, y1, x2, y2] in absolute pixels, label = \"object\", "
            f"name = what it is (1-3 words), description = at most 10 words.\n"
            f"List each object only once (at most {MAX_OBJECTS}). Return JSON {{\"objects\": [...]}}.")


def label_image_open(img: Image.Image) -> dict[str, Any]:
    pimg, sx, sy = _to_parent_image(img)
    content, ms = chat([{"role": "user", "content": open_prompt(*smart_resize(*pimg.size)),
                         "images": [_b64(pimg)]}], fmt=LABEL_SCHEMA, num_predict=700)
    objs, truncated = _parse_objects(content)
    W, H = img.size
    out: list[dict] = []
    for o in objs:
        b = o.get("bbox_2d", [])
        if len(b) != 4:
            continue
        x1, x2 = sorted((max(0, min(W, b[0] * sx)), max(0, min(W, b[2] * sx))))
        y1, y2 = sorted((max(0, min(H, b[1] * sy)), max(0, min(H, b[3] * sy))))
        if (x2 - x1) < 8 or (y2 - y1) < 8 or (x2 - x1) * (y2 - y1) > 0.95 * W * H:
            continue
        box = [x1, y1, x2, y2]
        if any(_box_iou(box, k["xyxy"]) > 0.6 for k in out):
            continue
        name = o.get("name", "")[:60]
        out.append({"xyxy": [round(v, 1) for v in box], "label": map_name(name), "raw_label": "object",
                    "name": name, "description": o.get("description", "")[:160], "pass": "open"})
    return {"objects": out, "truncated": truncated, "latency_ms": ms}
