"""Step 3 - Check the parent's labels before training on them.

Two independent checks:
  A. Automatic: compare parent boxes with the Open Images *human* boxes
     (IoU >= 0.5). Reports box recall, label accuracy on matched boxes, and the
     unknown-object behaviour (does the parent say "other" for non-catalogue
     objects?). OI human boxes are never used for training.
  B. By hand: writes review/hand_check.html - a page showing a random sample
     of parent-labelled images. A person marks each box correct / wrong box /
     wrong label and clicks "Download results", saving
     review/hand_check_results.json. Re-running this script summarises it.

Output: reports/parent_audit.json
"""
from __future__ import annotations

import base64
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from smartcam.config import IMAGES, LABELS, REPORTS, ROOT, load_catalogue_spec

N_REVIEW = 60


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load_parent(name: str = "parent_labels.jsonl") -> dict[str, dict]:
    return {r["image_id"]: r for r in map(json.loads, (LABELS / name).read_text().splitlines())}


def auto_audit(parent: dict[str, dict]) -> dict:
    spec = load_catalogue_spec()
    oi2name = {p["oi_class"]: p["name"] for p in spec["parts"]}
    gt = pd.read_csv(LABELS / "oi_human_boxes.csv")
    gt = gt[(gt.IsDepiction != 1)]
    n_gt = n_match = n_label_ok = 0
    unk_total = unk_other = 0
    confusion: Counter = Counter()
    per_class = defaultdict(lambda: [0, 0])  # matched, total
    for iid, g in gt.groupby("ImageID"):
        if iid not in parent:
            continue
        p = parent[iid]
        W, H = p["width"], p["height"]
        pboxes = p["objects"]
        for _, r in g.iterrows():
            gb = [r.XMin * W, r.YMin * H, r.XMax * W, r.YMax * H]
            if (gb[2] - gb[0]) * (gb[3] - gb[1]) < 0.01 * W * H:
                continue  # tiny background instances: not the workbench use case
            n_gt += 1
            want = oi2name.get(r.oi_class, "other")
            best = max(pboxes, key=lambda o: iou(o["xyxy"], gb), default=None)
            matched = best is not None and iou(best["xyxy"], gb) >= 0.5
            per_class[want][1] += 1
            if want == "other":
                unk_total += 1
            if matched:
                n_match += 1
                per_class[want][0] += 1
                confusion[(want, best["label"])] += 1
                if best["label"] == want:
                    n_label_ok += 1
                    if want == "other":
                        unk_other += 1
    n_parent = sum(len(p["objects"]) for p in parent.values())
    return {
        "images_labelled": len(parent),
        "parent_boxes": n_parent,
        "parse_errors": sum(bool(p.get("parse_error")) for p in parent.values()),
        "truncated_outputs": sum(bool(p.get("truncated")) for p in parent.values()),
        "images_with_no_objects": sum(not p["objects"] for p in parent.values()),
        "mean_parent_latency_s": round(float(np.mean([p["latency_ms"] for p in parent.values()])) / 1000, 2),
        "human_boxes_considered": n_gt,
        "box_recall_iou50": round(n_match / max(n_gt, 1), 3),
        "label_accuracy_on_matched": round(n_label_ok / max(n_match, 1), 3),
        "unknown_objects_called_other": f"{unk_other}/{unk_total}",
        "per_class_box_recall": {k: round(m / t, 3) for k, (m, t) in sorted(per_class.items())},
        "top_confusions": [f"{a} -> {b}: {n}" for (a, b), n in confusion.most_common(25) if a != b][:12],
    }


def _thumb_b64(iid: str, objs: list[dict]) -> str:
    im = Image.open(IMAGES / f"{iid}.jpg").convert("RGB")
    d = ImageDraw.Draw(im)
    for k, o in enumerate(objs):
        d.rectangle(o["xyxy"], outline=(255, 60, 60), width=3)
        d.text((o["xyxy"][0] + 4, o["xyxy"][1] + 2), f"{k}: {o['label']}", fill=(255, 255, 0))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def write_review_page(parent: dict[str, dict]) -> Path:
    rng = random.Random(7)
    ids = sorted(parent)
    rng.shuffle(ids)
    items = []
    for iid in ids[:N_REVIEW]:
        objs = parent[iid]["objects"]
        boxes = "".join(
            f"<tr><td>{k}</td><td>{o['label']}</td><td>{o['name']}</td><td>{o['description']}</td>"
            f"<td><select data-img='{iid}' data-k='{k}'><option>correct</option><option>wrong box</option>"
            f"<option>wrong label</option><option>should not exist</option></select></td></tr>"
            for k, o in enumerate(objs))
        items.append(
            f"<div class='it'><img src='data:image/jpeg;base64,{_thumb_b64(iid, objs)}'><div><b>{iid}</b>"
            f"<table>{boxes or '<tr><td>parent found no objects</td></tr>'}</table>"
            f"<label>Missed objects in this image: <input type='number' min='0' value='0' data-missed='{iid}'></label>"
            f"</div></div>")
    html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Hand check of parent labels</title>
<style>body{{font:14px sans-serif;margin:20px;max-width:1200px}} .it{{display:flex;gap:16px;border-bottom:1px solid #ddd;padding:12px 0}}
img{{max-width:420px}} td{{padding:2px 6px;vertical-align:top}} button{{font-size:16px;padding:8px 16px}}</style></head><body>
<h1>Hand check: {len(items)} random parent-labelled images</h1>
<p>For each box choose a verdict; count objects the parent missed. Then click the button and save the
file as <code>review/hand_check_results.json</code>.</p><button onclick='dl()'>Download results</button>
{''.join(items)}
<button onclick='dl()'>Download results</button>
<script>function dl(){{const r={{boxes:[],missed:{{}}}};
document.querySelectorAll('select').forEach(s=>r.boxes.push({{image_id:s.dataset.img,k:+s.dataset.k,verdict:s.value}}));
document.querySelectorAll('[data-missed]').forEach(i=>r.missed[i.dataset.missed]=+i.value);
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(r,null,1)],{{type:'application/json'}}));
a.download='hand_check_results.json';a.click();}}</script></body></html>"""
    out = ROOT / "review" / "hand_check.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    return out


def summarise_review(filename: str, suffix: str) -> dict | None:
    """Summarise a review file. `suffix` says who judged the boxes ("by_hand" or "by_ai")."""
    f = ROOT / "review" / filename
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    v = Counter(b["verdict"] for b in r["boxes"])
    n = sum(v.values())
    missed = sum(r["missed"].values())
    return {"boxes_reviewed": n, "verdicts": dict(v),
            f"box_precision_{suffix}": round(v.get("correct", 0) / max(n, 1), 3),
            "missed_objects": missed,
            f"box_recall_{suffix}": round(v.get("correct", 0) / max(v.get("correct", 0) + missed, 1), 3)}


def summarise_hand_check() -> dict | None:
    """The human hand check. Only a person fills in hand_check_results.json."""
    return summarise_review("hand_check_results.json", "by_hand")


def summarise_ai_review() -> dict | None:
    """The same 60 images judged by an AI agent. Reported apart from the human hand check."""
    s = summarise_review("ai_review_results.json", "by_ai")
    if s:
        s["reviewer"] = "AI agent, not a person - see review/ai_review_results.json"
    return s


def main() -> None:
    parent = load_parent()
    report = {"auto_vs_open_images_humans": auto_audit(parent)}
    # Prompt ablation: the first, catalogue-constrained prompt, audited the same way.
    for name in ("parent_labels_closed_v1.jsonl", "parent_labels_closed.jsonl"):
        if (LABELS / name).exists():
            report[f"ablation_{name.removesuffix('.jsonl')}"] = auto_audit(load_parent(name))
    page = write_review_page(parent)
    report["hand_check"] = summarise_hand_check() or f"not done yet - open {page.relative_to(ROOT)}"
    ai = summarise_ai_review()
    if ai:
        report["ai_review"] = ai
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "parent_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
