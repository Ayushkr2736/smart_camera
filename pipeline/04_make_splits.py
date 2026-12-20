"""Step 4 - Train/val/test splits and the two training sets derived from the parent.

Splits are by *image* (no image appears in two splits):
  * catalogue-class images: stratified 70% train / 10% val / 20% test
  * unknown classes "unknown_val"  -> val only  (used to calibrate the unknown threshold)
  * unknown classes "unknown_test" -> test only (never seen while building anything)

Outputs
  data/labels/splits.csv           image_id, split, primary_class
  data/yolo/{train,val,test}/...   YOLO dataset, ONE class "part", boxes = PARENT boxes
  data/yolo/parts.yaml
  data/crops/<image>_<k>.jpg       padded crops of every parent box
  data/labels/crops.csv            crop, image_id, split, parent_part_id, human_part_id
     parent_part_id = what the parent said ("other" if not in catalogue)
     human_part_id  = Open Images human label of the matching box (IoU>=0.5), audit only
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam.children.see import pad_crop  # noqa: E402
from smartcam.config import DATA, IMAGES, LABELS, load_catalogue_spec  # noqa: E402

SEED = 42


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main() -> None:
    spec = load_catalogue_spec()
    name2id = {p["name"]: p["part_id"] for p in spec["parts"]}
    oi2id = {p["oi_class"]: p["part_id"] for p in spec["parts"]}
    roles = {u["oi_class"]: u["role"] for u in spec["unknown_classes"]}

    imgs = pd.read_csv(LABELS / "images.csv")
    parent = {r["image_id"]: r for r in map(json.loads, (LABELS / "parent_labels.jsonl").read_text().splitlines())}
    imgs = imgs[imgs.image_id.isin(parent)]

    rng = random.Random(SEED)
    split = {}
    for cls, g in imgs.groupby("primary_class"):
        ids = sorted(g.image_id)
        rng.shuffle(ids)
        if cls in roles:
            for i in ids:
                split[i] = "val" if roles[cls] == "unknown_val" else "test"
            continue
        n = len(ids)
        n_test, n_val = max(2, round(0.2 * n)), max(1, round(0.1 * n))
        for j, i in enumerate(ids):
            split[i] = "test" if j < n_test else "val" if j < n_test + n_val else "train"
    imgs["split"] = imgs.image_id.map(split)
    imgs.to_csv(LABELS / "splits.csv", index=False)
    print(imgs.groupby(["split"]).size().to_string())

    gt = pd.read_csv(LABELS / "oi_human_boxes.csv")
    gt_by_img = {k: g for k, g in gt.groupby("ImageID")}

    yolo = DATA / "yolo"
    crops_dir = DATA / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in imgs.itertuples():
        p = parent[r.image_id]
        W, H = p["width"], p["height"]
        d_img = yolo / r.split / "images"
        d_lab = yolo / r.split / "labels"
        d_img.mkdir(parents=True, exist_ok=True)
        d_lab.mkdir(parents=True, exist_ok=True)
        link = d_img / f"{r.image_id}.jpg"
        if not link.exists():
            os.symlink(os.path.relpath(IMAGES / f"{r.image_id}.jpg", d_img), link)
        lines = []
        im = Image.open(IMAGES / f"{r.image_id}.jpg").convert("RGB")
        g = gt_by_img.get(r.image_id)
        for k, o in enumerate(p["objects"]):
            x1, y1, x2, y2 = o["xyxy"]
            lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            human = None
            if g is not None:
                best, bi = None, 0.0
                for gr in g.itertuples():
                    v = iou(o["xyxy"], [gr.XMin * W, gr.YMin * H, gr.XMax * W, gr.YMax * H])
                    if v > bi:
                        best, bi = gr, v
                if best is not None and bi >= 0.5:
                    human = oi2id.get(best.oi_class, "other")
            cname = f"{r.image_id}_{k}.jpg"
            if not (crops_dir / cname).exists():
                pad_crop(im, o["xyxy"]).save(crops_dir / cname, quality=92)
            rows.append({"crop": cname, "image_id": r.image_id, "split": r.split,
                         "parent_part_id": name2id.get(o["label"], "other"),
                         "parent_name": o["name"], "parent_description": o["description"],
                         "human_part_id": human, "primary_class": r.primary_class})
        (d_lab / f"{r.image_id}.txt").write_text("\n".join(lines))

    pd.DataFrame(rows).to_csv(LABELS / "crops.csv", index=False)
    (yolo / "parts.yaml").write_text(
        f"path: {yolo.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: part\n")
    c = pd.DataFrame(rows)
    print(c.groupby(["split", "parent_part_id"]).size().unstack(0).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
