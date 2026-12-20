"""Step 0 - Stream the Open Images train box CSV (2.3 GB) and keep only our classes.

The file is fetched as N parallel HTTP byte ranges and filtered on the fly, so
only matching rows (~a few MB) ever touch the disk. Licence: CC BY 4.0.

Usage: python pipeline/00_stream_train_boxes.py [--parts 8]
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam.config import RAW, load_catalogue_spec  # noqa: E402

CLASSES_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
TRAIN_URL = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
# a few spare classes so the catalogue can be changed without re-streaming
SPARE = ["Headphones", "Remote control", "Tin can", "Torch", "Computer keyboard", "Glove", "Alarm clock",
         "Ball (Object)", "Tool", "Spatula", "Ladle", "Camera"]


def scan(i: int, start: int, end: int, size: int, mids: set[str]) -> list[str]:
    """Return matching lines whose first byte lies in [start, end)."""
    hdr = {"Range": f"bytes={start}-{min(size, end + 4096) - 1}"}
    for attempt in range(8):
        try:
            out, pos, buf = [], start, b""
            first = i > 0
            with requests.get(TRAIN_URL, headers=hdr, stream=True, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_content(1 << 20):
                    buf += chunk
                    while True:
                        nl = buf.find(b"\n")
                        if nl < 0:
                            break
                        line, buf = buf[:nl], buf[nl + 1:]
                        line_start, pos = pos, pos + nl + 1
                        if first:  # partial line owned by the previous part
                            first = False
                            continue
                        if line_start >= end:
                            return out
                        s = line.decode()
                        if s.split(",", 3)[2] in mids:
                            out.append(s)
            return out
        except Exception as e:
            print(f"  part {i} retry {attempt}: {e}", flush=True)
    raise RuntimeError(f"part {i} failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=int, default=8)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    cls_file = RAW / "oidv7-class-descriptions-boxable.csv"
    if not cls_file.exists():
        cls_file.write_bytes(requests.get(CLASSES_URL, timeout=60).content)
    name2mid = {r[1]: r[0] for r in csv.reader(open(cls_file))}
    spec = load_catalogue_spec()
    names = [p["oi_class"] for p in spec["parts"]] + [u["oi_class"] for u in spec["unknown_classes"]] + SPARE
    mids = {name2mid[n] for n in names}

    size = int(requests.head(TRAIN_URL, timeout=30).headers["content-length"])
    header = requests.get(TRAIN_URL, headers={"Range": "bytes=0-1023"}, timeout=30).text.split("\n")[0]
    step = size // args.parts
    bounds = [(i, i * step, size if i == args.parts - 1 else (i + 1) * step) for i in range(args.parts)]
    with ThreadPoolExecutor(args.parts) as ex:
        parts = list(ex.map(lambda b: scan(*b, size, mids), bounds))
    out = RAW / "train-filtered-bbox.csv"
    rows = [l for p in parts for l in p if not l.startswith("ImageID")]
    out.write_text(header + "\n" + "\n".join(rows) + "\n")
    print(f"kept {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
