"""Step 1 - Select and download raw images from Open Images V7.

Dataset: Open Images V7 (Google). Annotations: CC BY 4.0. Images: listed by
Google as CC BY 2.0 (individual Flickr licences). https://storage.googleapis.com/openimages/web/index.html

We use ONLY the image pixels as "raw images" for the parent to label. The Open
Images human boxes are kept aside as an *independent audit* of the parent's
labels (step 3) - they are never used to train a child.

Selection rule (to approximate "one or a few parts in front of a bench camera"):
  * image contains a target class box with area >= MIN_AREA of the image
  * box is not a depiction (drawing) and not a group-of box
  * image has <= MAX_TARGET_BOXES boxes of our target classes
Images are resized to max side 640 px and saved as JPEG.

Usage: python pipeline/01_fetch_data.py [--per-class 30] [--workers 16]
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam.config import RAW, IMAGES, LABELS, load_catalogue_spec  # noqa: E402

CSV_URLS = {
    "classes": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
IMG_URL = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
MIN_AREA = 0.04
MAX_TARGET_BOXES = 4
MAX_SIDE = 640
SEED = 13


def ensure_csvs() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for key, url in CSV_URLS.items():
        dst = RAW / url.rsplit("/", 1)[1]
        if not dst.exists() or dst.stat().st_size == 0:
            print(f"downloading {url}")
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)


TRAIN_COLS = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax", "IsOccluded",
              "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside", "XClick1X", "XClick2X", "XClick3X",
              "XClick4X", "XClick1Y", "XClick2Y", "XClick3Y", "XClick4Y"]


def load_boxes() -> pd.DataFrame:
    """Validation + test CSVs, plus the train CSV pre-filtered to our classes.

    The full train CSV is 2.3 GB, so `make data` streams it through grep and
    keeps only rows of our classes (see Makefile target `train-boxes`).
    """
    frames = []
    for split in ("validation", "test"):
        name = CSV_URLS[split].rsplit("/", 1)[1]
        df = pd.read_csv(RAW / name)
        df["oi_split"] = split
        frames.append(df)
    tf = RAW / "train-filtered-bbox.csv"
    if tf.exists():
        df = pd.read_csv(tf, header=None, skiprows=1, names=TRAIN_COLS)
        df["oi_split"] = "train"
        frames.append(df[frames[0].columns])
    return pd.concat(frames, ignore_index=True)


def select_images(per_class: int) -> pd.DataFrame:
    spec = load_catalogue_spec()
    classes = pd.read_csv(RAW / "oidv7-class-descriptions-boxable.csv", header=None, names=["mid", "name"])
    name2mid = dict(zip(classes.name, classes.mid))
    wanted = {**{p["oi_class"]: p["part_id"] for p in spec["parts"]},
              **{u["oi_class"]: u["role"] for u in spec["unknown_classes"]}}
    mid2key = {name2mid[n]: n for n in wanted}

    boxes = load_boxes()
    boxes = boxes[boxes.LabelName.isin(mid2key)].copy()
    boxes["oi_class"] = boxes.LabelName.map(mid2key)
    boxes["area"] = (boxes.XMax - boxes.XMin) * (boxes.YMax - boxes.YMin)

    n_target = boxes.groupby("ImageID").size()
    good = boxes[(boxes.area >= MIN_AREA) & (boxes.IsDepiction != 1) & (boxes.IsGroupOf != 1)]
    good = good[good.ImageID.map(n_target) <= MAX_TARGET_BOXES]

    rng = random.Random(SEED)
    chosen, used = [], set()
    # Rarest classes first so they are not starved by images shared with common ones.
    order = good.groupby("oi_class").ImageID.nunique().sort_values().index
    for cls in order:
        ids = sorted(set(good[good.oi_class == cls].ImageID) - used)
        rng.shuffle(ids)
        quota = per_class if cls in {p["oi_class"] for p in spec["parts"]} else spec.get("per_unknown_class", 12)
        for iid in ids[:quota]:
            used.add(iid)
            split = good[good.ImageID == iid].oi_split.iloc[0]
            chosen.append({"image_id": iid, "oi_split": split, "primary_class": cls})
    sel = pd.DataFrame(chosen)
    print(sel.primary_class.value_counts().to_string())
    # Keep ALL OI human boxes (any class in our set) for chosen images - audit only.
    gt = boxes[boxes.ImageID.isin(set(sel.image_id))][
        ["ImageID", "oi_class", "XMin", "YMin", "XMax", "YMax", "IsGroupOf", "IsDepiction"]]
    return sel, gt


def download_one(row: dict) -> str | None:
    dst = IMAGES / f"{row['image_id']}.jpg"
    if dst.exists():
        return row["image_id"]
    url = IMG_URL.format(split=row["oi_split"], image_id=row["image_id"])
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(dst, quality=90)
        return row["image_id"]
    except Exception as e:  # network errors: skip, reported below
        print(f"  failed {row['image_id']}: {e}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    ensure_csvs()
    IMAGES.mkdir(parents=True, exist_ok=True)
    LABELS.mkdir(parents=True, exist_ok=True)
    sel, gt = select_images(args.per_class)
    with ThreadPoolExecutor(args.workers) as ex:
        ok = set(filter(None, ex.map(download_one, sel.to_dict("records"))))
    sel = sel[sel.image_id.isin(ok)]
    sel.to_csv(LABELS / "images.csv", index=False)
    gt[gt.ImageID.isin(ok)].to_csv(LABELS / "oi_human_boxes.csv", index=False)
    print(json.dumps({"images": len(sel), "classes": sel.primary_class.nunique()}))


if __name__ == "__main__":
    main()
