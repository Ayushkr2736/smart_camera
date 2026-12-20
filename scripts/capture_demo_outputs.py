"""Run the three demo frames + a corrupt frame through the real swarm (local models)
and save the outputs that scripts/make_demo_video.py renders.

    python scripts/capture_demo_outputs.py WORK/results.json
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from smartcam.catalogue import Catalogue
from smartcam.config import CATALOGUE_DB, ROOT
from smartcam.orchestrator import LocalChildren, Orchestrator

CASES = ("1_normal", "2_low_confidence", "3_failure")


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path, help="where to write results.json")
    args = ap.parse_args()
    demo = ROOT / "demo"
    db = Catalogue(CATALOGUE_DB)
    orch = Orchestrator(LocalChildren(db), db, write=False, parent_fallback=False)
    orch.process(b64(demo / "1_normal.jpg"), "warmup")
    res = {k: orch.process(b64(demo / f"{k}.jpg"), k).model_dump(mode="json") for k in CASES}
    res["corrupt"] = orch.process(base64.b64encode(b"not an image").decode(), "corrupt").model_dump(mode="json")
    for v in res.values():
        for o in v["objects"]:
            o.pop("crop_b64", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v["status"], v["latency_ms"],
              [(o.get("part_name"), o["action"], o["acted"], o["reason"][:50]) for o in v["objects"]])


if __name__ == "__main__":
    main()
