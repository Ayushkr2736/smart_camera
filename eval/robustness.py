"""Robustness, edge-case and adversarial tests of the whole swarm.

Each test perturbs every test image (or builds a synthetic frame) and re-runs
the full pipeline. The question we care about is not "is accuracy still high"
but "when the input gets worse, does the system escalate instead of acting
wrongly?" - so the headline column is `wrong_autonomous_actions`.

Usage: python eval/robustness.py [--with-decide] [--max-images 60]
Writes reports/robustness.json and reports/robustness.md
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.evaluate import eval_end_to_end  # noqa: E402
from smartcam.catalogue import Catalogue  # noqa: E402
from smartcam.config import CATALOGUE_DB, DATA, IMAGES, LABELS, REPORTS  # noqa: E402
from smartcam.orchestrator import LocalChildren, Orchestrator  # noqa: E402

rng = random.Random(0)


def blur(im):
    return im.filter(ImageFilter.GaussianBlur(4))


def dark(im):
    return ImageEnhance.Brightness(im).enhance(0.25)


def overexposed(im):
    return ImageEnhance.Brightness(im).enhance(2.2)


def noise(im):
    a = np.asarray(im).astype(np.float32) + np.random.default_rng(0).normal(0, 25, (im.height, im.width, 3))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def jpeg_q10(im):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=10)
    return Image.open(buf).convert("RGB")


def rotate90(im):
    return im.rotate(90, expand=True)


def occlude_center(im):
    im = im.copy()
    w, h = im.size
    ImageDraw.Draw(im).rectangle([w * 0.35, h * 0.35, w * 0.65, h * 0.65], fill=(20, 20, 20))
    return im


def low_res(im):
    w, h = im.size
    return im.resize((max(1, w // 6), max(1, h // 6))).resize((w, h))


def distractor_patch(im):
    """Adversarial-style: paste a crop of a *different random object* onto the frame."""
    crops = sorted((DATA / "crops").glob("*.jpg"))
    c = Image.open(rng.choice(crops)).convert("RGB")
    im = im.copy()
    s = 0.3 * min(im.size) / max(c.size)
    c = c.resize((max(8, int(c.width * s)), max(8, int(c.height * s))))
    im.paste(c, (rng.randint(0, im.width - c.width), rng.randint(0, im.height - c.height)))
    return im


TRANSFORMS = {"clean": None, "blur_sigma4": blur, "dark_25pct": dark, "overexposed": overexposed,
              "gaussian_noise": noise, "jpeg_q10": jpeg_q10, "rotate_90": rotate90,
              "occlusion_30pct_centre": occlude_center, "low_resolution_6x": low_res,
              "distractor_patch": distractor_patch}


def synthetic_frames(orch: Orchestrator) -> dict:
    """Edge cases with no ground-truth objects: the system must not act."""
    cases = {
        "empty_grey_bench": Image.new("RGB", (640, 480), (128, 124, 118)),
        "black_frame": Image.new("RGB", (640, 480), (0, 0, 0)),
        "white_frame": Image.new("RGB", (640, 480), (255, 255, 255)),
        "random_noise": Image.fromarray(np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)),
        "wood_texture": Image.fromarray((np.sin(np.linspace(0, 60, 640))[None, :, None] * 30 + 140 +
                                         np.random.default_rng(2).normal(0, 8, (480, 640, 3))).clip(0, 255).astype(np.uint8)),
    }
    out = {}
    for name, im in cases.items():
        buf = io.BytesIO()
        im.save(buf, format="JPEG")
        fr = orch.process(base64.b64encode(buf.getvalue()).decode(), name)
        out[name] = {"objects": len(fr.objects), "acted": sum(o.acted for o in fr.objects),
                     "status": fr.status, "latency_ms": fr.latency_ms["total"]}
    # corrupted input: not an image at all -> must fail closed, not crash
    fr = orch.process(base64.b64encode(b"this is not an image").decode(), "garbage_bytes")
    out["garbage_bytes"] = {"objects": len(fr.objects), "acted": 0, "status": fr.status}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-decide", action="store_true")
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()
    db = Catalogue(CATALOGUE_DB)
    children = LocalChildren(db, load_decide=args.with_decide)
    test = pd.read_csv(LABELS / "splits.csv").query("split == 'test'").image_id.tolist()
    if args.max_images:
        rng2 = random.Random(1)
        rng2.shuffle(test)
        test = test[:args.max_images]

    results = {}
    for name, t in TRANSFORMS.items():
        r = eval_end_to_end(args.with_decide, transform=t, children=children, images=test)
        o = r["outcomes"]
        acted_wrong = o.get("known_acted_WRONG_part", 0) + o.get("unknown_acted_WRONG", 0)
        results[name] = {
            "correct_autonomous": o.get("known_acted_correct_part", 0),
            "escalated": o.get("known_escalated", 0) + o.get("unknown_escalated", 0),
            "missed": o.get("missed_known", 0) + o.get("missed_unknown", 0),
            "wrong_autonomous_actions": acted_wrong,
            "precision_of_autonomous_actions": r["precision_of_autonomous_actions"],
            "unknown_correctly_escalated": r["unknown_correctly_escalated"],
            "latency_p50_ms": r["latency_ms"]["total"]["p50"],
        }
        print(name, results[name], flush=True)

    orch = Orchestrator(children, db, write=False, parent_fallback=False)
    if not args.with_decide:
        orch.c.decide = children.decide
    edge = synthetic_frames(orch)
    out = {"images": len(test), "with_decide": args.with_decide, "perturbations": results, "edge_cases": edge}
    (REPORTS / "robustness.json").write_text(json.dumps(out, indent=2))
    md = ["| perturbation | correct auto | escalated | missed | WRONG auto | auto precision | unknown escalated |",
          "|---|---|---|---|---|---|---|"]
    for k, v in results.items():
        md.append(f"| {k} | {v['correct_autonomous']} | {v['escalated']} | {v['missed']} | "
                  f"**{v['wrong_autonomous_actions']}** | {v['precision_of_autonomous_actions']} | "
                  f"{v['unknown_correctly_escalated']} |")
    md += ["", "| edge case | objects found | autonomous actions | status |", "|---|---|---|---|"]
    md += [f"| {k} | {v['objects']} | {v['acted']} | {v['status']} |" for k, v in edge.items()]
    (REPORTS / "robustness.md").write_text("\n".join(md) + "\n")
    print(json.dumps(edge, indent=2))


if __name__ == "__main__":
    main()
