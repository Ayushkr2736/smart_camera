"""Scripted demo for the video: a normal case, a low-confidence case and a failure case.

    python scripts/demo.py --pick         # choose real cases from the TEST split (local models)
    python scripts/demo.py                # replay them against the running swarm (http://localhost:8000)

--pick runs the swarm on held-out test images and saves to demo/:
  1_normal.jpg          catalogue part, acted on autonomously and correctly
  2_low_confidence.jpg  object NOT in the catalogue -> escalated to the human queue
  3_failure.jpg         a genuine failure: wrong autonomous action if one exists,
                        otherwise a catalogue part the detector missed
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DEMO = ROOT / "demo"
COL = {"log_part": "\033[92m", "flag_part": "\033[93m", "escalate": "\033[91m"}
END = "\033[0m"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0


def pick() -> None:
    import pandas as pd
    from PIL import Image
    from smartcam.catalogue import Catalogue
    from smartcam.config import CATALOGUE_DB, IMAGES, LABELS, load_catalogue_spec
    from smartcam.orchestrator import LocalChildren, Orchestrator

    db = Catalogue(CATALOGUE_DB)
    orch = Orchestrator(LocalChildren(db), db, write=False, parent_fallback=False)
    spec = load_catalogue_spec()
    oi2id = {p["oi_class"]: p["part_id"] for p in spec["parts"]}
    test = pd.read_csv(LABELS / "splits.csv").query("split == 'test'")
    gt = pd.read_csv(LABELS / "oi_human_boxes.csv")
    found: dict[str, tuple] = {}
    for r in test.itertuples():
        if len(found) == 3 and "WRONG" in found["3_failure"][1]:
            break
        path = IMAGES / f"{r.image_id}.jpg"
        fr = orch.process(base64.b64encode(path.read_bytes()).decode(), r.image_id)
        W, H = Image.open(path).size
        g = gt[gt.ImageID == r.image_id]
        for x in g.itertuples():
            gb = [x.XMin * W, x.YMin * H, x.XMax * W, x.YMax * H]
            truth = oi2id.get(x.oi_class)
            best = max(fr.objects, key=lambda o: iou(o.xyxy, gb), default=None)
            hit = best is not None and iou(best.xyxy, gb) >= 0.5
            if truth and hit and best.acted and best.part_id == truth and len(fr.objects) == 1 \
                    and (best.decide_confidence or 0) > 0.9:
                found.setdefault("1_normal", (path, f"{x.oi_class}: acted correctly"))
            if truth is None and hit and not best.acted:
                found.setdefault("2_low_confidence", (path, f"{x.oi_class} (not in catalogue): escalated"))
            if hit and best.acted and best.part_id != truth:  # wrong part, or an unknown object acted on
                found["3_failure"] = (path, f"{x.oi_class} {'(not in catalogue) ' if truth is None else ''}"
                                            f"{best.action.value} as {best.part_id}: WRONG autonomous action")
            if truth and not hit and "3_failure" not in found:
                found["3_failure"] = (path, f"{x.oi_class}: missed by the detector")
    DEMO.mkdir(exist_ok=True)
    meta = {}
    for k, (p, why) in found.items():
        shutil.copy(p, DEMO / f"{k}.jpg")
        meta[k] = why
    (DEMO / "cases.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def replay(url: str) -> None:
    meta = json.loads((DEMO / "cases.json").read_text())
    print(f"health: {requests.get(url + '/health', timeout=5).json()}\n")
    for k in sorted(meta):
        print(f"=== {k}  ({meta[k]})")
        b64 = base64.b64encode((DEMO / f"{k}.jpg").read_bytes()).decode()
        fr = requests.post(url + "/v1/frame", json={"image_b64": b64, "frame_id": k}, timeout=120).json()
        for o in fr["objects"]:
            name = o["part_name"] or o["part_id"] or "unknown"
            sim = "-" if o["similarity"] is None else f"{o['similarity']:.2f}"
            print(f"  box {o['box_id']}: {name:16s} det={o['det_confidence']:.2f} sim={sim} "
                  f"-> {COL[o['action']]}{o['action']}{END} acted={o['acted']}  ({o['reason']})")
        if not fr["objects"]:
            print(f"  no objects (status {fr['status']})")
        print(f"  latency ms: {fr['latency_ms']}\n")
    print("=== failure injection: corrupted frame")
    fr = requests.post(url + "/v1/frame", json={"image_b64": base64.b64encode(b"not an image").decode()}, timeout=30).json()
    print(f"  status={fr['status']} objects={len(fr['objects'])}  (fails closed, item queued for a human)\n")
    print("review queue (latest):")
    for q in requests.get(url + "/v1/review_queue?limit=5", timeout=5).json():
        print(f"  [{q['stage']}] {q['reason']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--url", default="http://localhost:8000")
    a = ap.parse_args()
    pick() if a.pick else replay(a.url)
