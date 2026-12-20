"""Step 2 - The parent auto-labels every raw image.

For each image the parent (Qwen2.5-VL-3B via local Ollama) returns boxes,
a catalogue label (or "other"), a free-text name and a short description.
Output: data/labels/parent_labels.jsonl (one line per image, resumable).

The parent never sees the Open Images labels. Unknown-class images are labelled
too: the parent should call them "other", which we also measure.

Two prompts were tried (see report):
  --mode closed : "find these 15 catalogue types or 'other'" (first version)
  --mode open   : "box every object you could put on a bench, name it"; names are
                  mapped to the catalogue by keyword, everything else is "other".
The audit showed the closed prompt ignores non-catalogue objects (2/116 found) and
forces look-alikes into catalogue names, so `open` is the default and its output
is the training data (parent_labels.jsonl).

Usage: python pipeline/02_parent_label.py [--mode open|closed] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam import parent  # noqa: E402
from smartcam.config import IMAGES, LABELS, PARENT_MODEL, load_catalogue_spec  # noqa: E402

OUT = LABELS / "parent_labels.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["open", "closed"], default="open")
    args = ap.parse_args()
    out_file = OUT if args.mode == "open" else LABELS / "parent_labels_closed.jsonl"

    if not parent.is_available():
        sys.exit(f"Parent model {PARENT_MODEL} not available in Ollama. Run: ollama pull {PARENT_MODEL}")
    names = [p["name"] for p in load_catalogue_spec()["parts"]]
    imgs = pd.read_csv(LABELS / "images.csv")
    done = set()
    if out_file.exists():
        done = {json.loads(l)["image_id"] for l in out_file.read_text().splitlines() if l.strip()}
    todo = [r for r in imgs.to_dict("records") if r["image_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} done, {len(todo)} to label with {PARENT_MODEL}")

    t_start = time.time()
    with open(out_file, "a") as f:
        for i, row in enumerate(todo, 1):
            img = Image.open(IMAGES / f"{row['image_id']}.jpg").convert("RGB")
            try:
                res = parent.label_image_open(img) if args.mode == "open" else parent.label_image(img, names)
            except Exception as e:
                print(f"  {row['image_id']}: parent error {e}; will retry next run")
                continue
            rec = {"image_id": row["image_id"], "width": img.width, "height": img.height,
                   "parent_model": PARENT_MODEL, "prompt_mode": args.mode, **res}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            eta = (time.time() - t_start) / i * (len(todo) - i) / 60
            print(f"[{i}/{len(todo)}] {row['image_id']} {len(res['objects'])} objs "
                  f"{res['latency_ms'] / 1000:.1f}s  eta {eta:.0f} min", flush=True)


if __name__ == "__main__":
    main()
