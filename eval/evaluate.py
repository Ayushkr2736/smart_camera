"""Evaluation of every child, the parent, and the whole swarm on the HELD-OUT test split.

Usage: python eval/evaluate.py [--skip-decide] [--skip-onnx]
Writes reports/metrics.json and reports/metrics.md

Ground truths used (and why)
  * parent labels   - what the brief asks: how well each child reproduces its teacher
  * OI human labels - independent truth: shows where the *teacher itself* is wrong, so
                      "child vs parent" is compared honestly on the same yardstick
  * written policy  - the oracle for the Decide child (rules in 07_make_decide_data.py)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from smartcam.catalogue import Catalogue
from smartcam.config import (
    CATALOGUE_DB,
    DATA,
    DECIDE_DIR,
    IMAGES,
    LABELS,
    PARENT_MODEL,
    PARENT_PARAMS,
    RECOGNISE_DIR,
    REPORTS,
    SEE_ONNX,
    SEE_ONNX_INT8,
    SEE_WEIGHTS,
    Thresholds,
    load_catalogue_spec,
)

os.environ.setdefault("OMP_NUM_THREADS", "4")


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 1) if len(xs) else None


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def file_mb(p: Path) -> float:
    if p.is_dir():
        return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 1)
    return round(p.stat().st_size / 1e6, 1) if p.exists() else 0.0


def human_test_labels() -> Path:
    """YOLO labels from OI *human* boxes for test images (audit ground truth)."""
    splits = pd.read_csv(LABELS / "splits.csv")
    gt = pd.read_csv(LABELS / "oi_human_boxes.csv")
    root = DATA / "yolo_human_test"
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    for iid in splits[splits.split == "test"].image_id:
        link = root / "images" / f"{iid}.jpg"
        if not link.exists():
            os.symlink(os.path.relpath(IMAGES / f"{iid}.jpg", link.parent), link)
        g = gt[(gt.ImageID == iid) & (gt.IsDepiction != 1)]
        lines = [f"0 {(r.XMin + r.XMax) / 2:.6f} {(r.YMin + r.YMax) / 2:.6f} {r.XMax - r.XMin:.6f} {r.YMax - r.YMin:.6f}"
                 for r in g.itertuples() if (r.XMax - r.XMin) * (r.YMax - r.YMin) >= 0.01]
        (root / "labels" / f"{iid}.txt").write_text("\n".join(lines))
    y = root / "human.yaml"
    y.write_text(f"path: {root.resolve()}\ntrain: images\nval: images\nnames:\n  0: part\n")
    return y


# --------------------------------------------------------------------------- #
def eval_see(skip_onnx: bool) -> dict:
    from ultralytics import YOLO
    res = {}
    variants = {"pytorch_fp32": SEE_WEIGHTS}
    if not skip_onnx and SEE_ONNX.exists():
        variants["onnx_fp32"] = SEE_ONNX
    if not skip_onnx and SEE_ONNX_INT8.exists():
        variants["onnx_int8"] = SEE_ONNX_INT8
    human_yaml = human_test_labels()
    for name, w in variants.items():
        m = YOLO(str(w), task="detect")
        vp = m.val(data=str(DATA / "yolo" / "parts.yaml"), split="test", imgsz=640, batch=1, device="cpu",
                   plots=False, verbose=False, project=str(REPORTS / "_val"), name=name, exist_ok=True)
        vh = m.val(data=str(human_yaml), split="val", imgsz=640, batch=1, device="cpu",
                   plots=False, verbose=False, project=str(REPORTS / "_val"), name=name + "_h", exist_ok=True)
        res[name] = {"mAP50_vs_parent": round(float(vp.box.map50), 3),
                     "mAP50_95_vs_parent": round(float(vp.box.map), 3),
                     "precision_vs_parent": round(float(vp.box.mp), 3),
                     "recall_vs_parent": round(float(vp.box.mr), 3),
                     "mAP50_vs_human": round(float(vh.box.map50), 3),
                     "inference_ms_per_image": round(float(vp.speed["inference"]), 1),
                     "file_MB": file_mb(Path(w))}
    return res


def eval_parent_detection_vs_human() -> dict:
    """The teacher's own box precision/recall vs OI humans on the test split (no scores -> no AP)."""
    splits = pd.read_csv(LABELS / "splits.csv")
    test = set(splits[splits.split == "test"].image_id)
    gt = pd.read_csv(LABELS / "oi_human_boxes.csv")
    parent = {r["image_id"]: r for r in map(json.loads, (LABELS / "parent_labels.jsonl").read_text().splitlines())}
    tp = n_pred = n_gt = 0
    for iid in test:
        p = parent[iid]
        W, H = p["width"], p["height"]
        g = [[r.XMin * W, r.YMin * H, r.XMax * W, r.YMax * H] for r in gt[(gt.ImageID == iid) & (gt.IsDepiction != 1)].itertuples()
             if (r.XMax - r.XMin) * (r.YMax - r.YMin) >= 0.01]
        preds = [o["xyxy"] for o in p["objects"]]
        n_pred += len(preds)
        n_gt += len(g)
        used = set()
        for pb in preds:
            j = max(range(len(g)), key=lambda k: iou(pb, g[k]), default=None)
            if j is not None and j not in used and iou(pb, g[j]) >= 0.5:
                used.add(j)
                tp += 1
    return {"precision_vs_human": round(tp / max(n_pred, 1), 3), "recall_vs_human": round(tp / max(n_gt, 1), 3),
            "note": "Human boxes only cover our class list, so parent boxes on other objects count as false positives; "
                    "precision is a lower bound."}


# --------------------------------------------------------------------------- #
def eval_recognise() -> dict:
    from smartcam.children.recognise import RecogniseChild
    rc = RecogniseChild()
    th = rc.th
    crops = pd.read_csv(LABELS / "crops.csv")
    te = crops[crops.split == "test"].reset_index(drop=True)
    rows, lat = [], []
    for r in te.itertuples():
        im = Image.open(DATA / "crops" / r.crop).convert("RGB")
        t0 = time.perf_counter()
        s = rc.score(rc.embed([im])[0])
        lat.append((time.perf_counter() - t0) * 1000)
        accepted = s["is_known"] and s["confidence"] >= th.rec_accept
        rows.append({**r._asdict(), "pred": s["best_id"], "sim": s["similarity"], "conf": s["confidence"],
                     "is_known": s["is_known"], "accepted": accepted})
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "recognise_test_scores.csv", index=False)
    known = df[df.parent_part_id != "other"]
    unk = df[(df.parent_part_id == "other")]
    unk_cls = df[df.primary_class.isin([u["oi_class"] for u in load_catalogue_spec()["unknown_classes"]
                                        if u["role"] == "unknown_test"]) & (df.human_part_id.fillna("other") == "other")]
    hum = df[df.human_part_id.notna() & (df.human_part_id != "other")]
    acc = known[known.accepted]
    per_part = known.assign(ok=known.pred == known.parent_part_id).groupby("parent_part_id").ok.mean().round(3).to_dict()
    return {
        "test_crops": len(df),
        "top1_accuracy_vs_parent": round(float((known.pred == known.parent_part_id).mean()), 3),
        "top1_accuracy_vs_human": round(float((hum.pred == hum.human_part_id).mean()), 3) if len(hum) else None,
        "parent_accuracy_vs_human_same_crops": round(float((hum.parent_part_id == hum.human_part_id).mean()), 3) if len(hum) else None,
        "n_crops_with_human_label": len(hum),
        "known_accepted_rate": round(float(known.accepted.mean()), 3),
        "precision_when_accepted_vs_parent": round(float((acc.pred == acc.parent_part_id).mean()), 3) if len(acc) else None,
        "unknown_escalated_rate_all_other_crops": round(float((~unk.accepted).mean()), 3) if len(unk) else None,
        "unknown_escalated_rate_heldout_unknown_classes": round(float((~unk_cls.accepted).mean()), 3) if len(unk_cls) else None,
        "n_heldout_unknown_crops": len(unk_cls),
        "per_part_top1_vs_parent": per_part,
        "latency_ms_p50": pct(lat, 50), "latency_ms_p95": pct(lat, 95),
        "thresholds": {"rec_min_similarity": th.rec_min_similarity, "rec_accept": th.rec_accept},
    }


# --------------------------------------------------------------------------- #
def eval_decide() -> dict:
    from smartcam.children.decide import DecideChild
    from smartcam.schemas import DecideRequest
    dc = DecideChild()
    th = Thresholds.load()
    from smartcam.notes import example_is_clean
    all_rows = [json.loads(l) for l in (DATA / "decide" / "test.jsonl").read_text().splitlines()]
    rows = [r for r in all_rows if example_is_clean(r)]  # drop scenarios whose note contradicts its label
    out, lat = [], []
    for i, r in enumerate(rows):
        msgs = r["messages"]
        record = json.loads(msgs[3]["content"]) if len(msgs) > 3 else None
        req = DecideRequest(frame_id=f"d{i}", box_id=0, part_id=r["request"]["part_id"],
                            match_confidence=r["request"]["match_confidence"])
        res = dc.run(req, lambda pid, rec=record: rec if rec is not None else {"error": "not_found"})
        lat.append(res.latency_ms)
        out.append({"oracle": r["oracle"], "teacher": r["teacher"], "child": res.action.value,
                    "conf": res.confidence, "malformed": res.reason.startswith("malformed"),
                    "note_kind": r["note_kind"]})
    df = pd.DataFrame(out)
    df.to_csv(REPORTS / "decide_test_predictions.csv", index=False)
    acc_mask = df.conf >= th.decide_accept
    conf_mat = pd.crosstab(df.oracle, df.child).to_dict()
    return {
        "test_scenarios": len(df),
        "excluded_contradictory_notes": len(all_rows) - len(rows),
        "child_accuracy_vs_policy": round(float((df.child == df.oracle).mean()), 3),
        "child_agreement_with_parent": round(float((df.child == df.teacher).mean()), 3),
        "parent_accuracy_vs_policy": round(float((df.teacher == df.oracle).mean()), 3),
        "child_accuracy_when_confident": round(float((df.child == df.oracle)[acc_mask].mean()), 3),
        "deferred_to_human_rate": round(float((~acc_mask).mean()), 3),
        "unsafe_errors_when_confident": int(((df.child == "log_part") & (df.oracle != "log_part") & acc_mask).sum()),
        "malformed_json_rate": round(float(df.malformed.mean()), 3),
        "accuracy_attention_notes": round(float((df.child == df.oracle)[df.note_kind == "attention"].mean()), 3),
        "confusion_oracle_rows_child_cols": conf_mat,
        "threshold_sweep": {f"{t:.1f}": {"coverage": round(float((df.conf >= t).mean()), 3),
                                         "accuracy": round(float((df.child == df.oracle)[df.conf >= t].mean()), 3)
                                         if (df.conf >= t).any() else None}
                            for t in (0.5, 0.6, 0.7, 0.8, 0.9)},
        "latency_ms_p50": pct(lat, 50), "latency_ms_p95": pct(lat, 95),
    }


# --------------------------------------------------------------------------- #
def eval_end_to_end(with_decide: bool, transform=None, children=None, images=None) -> dict:
    """Full swarm on every test image. Safety-centred scoring per human-labelled object.

    transform: optional PIL->PIL function (robustness tests); children: reuse loaded models.
    """
    import io

    from smartcam.orchestrator import LocalChildren, Orchestrator
    db = Catalogue(CATALOGUE_DB)
    children = children or LocalChildren(db, load_decide=with_decide)
    if not with_decide and getattr(children, "_dec", None) is None:  # perception-only path: decide replaced by "log" so gates still apply
        from smartcam.schemas import Action, DecideResponse, ModelInfo
        children.decide = lambda req: DecideResponse(frame_id=req.frame_id, box_id=req.box_id, action=Action.log,
                                                     reason="stub", confidence=1.0, action_probs={}, trace=[],
                                                     latency_ms=0.0, model=ModelInfo(name="stub"))
    orch = Orchestrator(children, db, write=False, parent_fallback=False)
    spec = load_catalogue_spec()
    oi2id = {p["oi_class"]: p["part_id"] for p in spec["parts"]}
    splits = pd.read_csv(LABELS / "splits.csv")
    test = splits[splits.split == "test"]
    if images is not None:
        test = test[test.image_id.isin(images)]
    gt = pd.read_csv(LABELS / "oi_human_boxes.csv")

    lat = {"see": [], "recognise": [], "decide": [], "total": [], "perception": []}
    tally = Counter()
    for r in test.itertuples():
        if transform is None:
            b64 = base64.b64encode((IMAGES / f"{r.image_id}.jpg").read_bytes()).decode()
        else:
            buf = io.BytesIO()
            transform(Image.open(IMAGES / f"{r.image_id}.jpg").convert("RGB")).save(buf, format="JPEG", quality=92)
            b64 = base64.b64encode(buf.getvalue()).decode()
        fr = orch.process(b64, r.image_id)
        for k in ("see", "recognise", "decide", "total"):
            lat[k].append(fr.latency_ms[k])
        lat["perception"].append(fr.latency_ms["see"] + fr.latency_ms["recognise"])
        W, H = Image.open(IMAGES / f"{r.image_id}.jpg").size
        for g in gt[(gt.ImageID == r.image_id) & (gt.IsDepiction != 1)].itertuples():
            if (g.XMax - g.XMin) * (g.YMax - g.YMin) < 0.01:
                continue
            gb = [g.XMin * W, g.YMin * H, g.XMax * W, g.YMax * H]
            truth = oi2id.get(g.oi_class)  # None => object not in catalogue
            best = max(fr.objects, key=lambda o: iou(o.xyxy, gb), default=None)
            if best is None or iou(best.xyxy, gb) < 0.5:
                tally["missed_known" if truth else "missed_unknown"] += 1
                continue
            if truth is None:
                tally["unknown_escalated" if not best.acted else "unknown_acted_WRONG"] += 1
            elif not best.acted:
                tally["known_escalated"] += 1
            elif best.part_id == truth:
                tally["known_acted_correct_part"] += 1
            else:
                tally["known_acted_WRONG_part"] += 1
    n_known = sum(v for k, v in tally.items() if k.startswith(("known", "missed_known")))
    n_unknown = sum(v for k, v in tally.items() if k.startswith(("unknown", "missed_unknown")))
    acted = tally["known_acted_correct_part"] + tally["known_acted_WRONG_part"] + tally["unknown_acted_WRONG"]
    return {
        "test_images": len(test), "with_decide_child": with_decide,
        "objects_in_catalogue": n_known, "objects_not_in_catalogue": n_unknown, "outcomes": dict(tally),
        "autonomous_correct_rate_known": round(tally["known_acted_correct_part"] / max(n_known, 1), 3),
        "escalation_rate_known": round(tally["known_escalated"] / max(n_known, 1), 3),
        "unknown_correctly_escalated": round(tally["unknown_escalated"] /
                                             max(tally["unknown_escalated"] + tally["unknown_acted_WRONG"], 1), 3),
        "precision_of_autonomous_actions": round(tally["known_acted_correct_part"] / max(acted, 1), 3),
        "latency_ms": {k: {"p50": pct(v, 50), "p95": pct(v, 95), "mean": round(statistics.mean(v), 1) if v else None}
                       for k, v in lat.items()},
    }


def safetensors_params(model_dir: Path) -> int:
    """Count parameters from safetensors headers (no weights loaded into memory)."""
    total = 0
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            header = json.loads(fh.read(n))
        for name, t in header.items():
            if name != "__metadata__":
                total += int(np.prod(t["shape"], dtype=np.int64))
    if total == 0:
        raise FileNotFoundError(f"no safetensors weights in {model_dir}")
    return total


def sizes() -> dict:
    def params_pt():
        from ultralytics import YOLO
        return sum(p.numel() for p in YOLO(str(SEE_WEIGHTS)).model.parameters())
    see_p = params_pt()
    rec_p = safetensors_params(RECOGNISE_DIR / "dinov2-small")
    dec_p = safetensors_params(DECIDE_DIR)
    return {
        "parent": {"model": PARENT_MODEL, "params": PARENT_PARAMS, "file_GB": 3.2},
        "see": {"params": see_p, "x_smaller_than_parent": round(PARENT_PARAMS / see_p), "file_MB": file_mb(SEE_WEIGHTS)},
        "recognise": {"params": rec_p, "x_smaller_than_parent": round(PARENT_PARAMS / rec_p),
                      "index_MB": file_mb(RECOGNISE_DIR)},
        "decide": {"params": dec_p, "x_smaller_than_parent": round(PARENT_PARAMS / dec_p), "file_MB": file_mb(DECIDE_DIR)},
    }


def to_markdown(m: dict) -> str:
    lines = ["# Metrics (auto-generated by eval/evaluate.py)\n"]
    for k, v in m.items():
        lines.append(f"## {k}\n\n```json\n{json.dumps(v, indent=2)}\n```\n")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-decide", action="store_true")
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    mf = REPORTS / "metrics.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    steps = {
        "sizes": sizes,
        "parent_detection_vs_human": eval_parent_detection_vs_human,
        "see": lambda: eval_see(args.skip_onnx),
        "recognise": eval_recognise,
        "decide": None if args.skip_decide else eval_decide,
        "end_to_end_perception": lambda: eval_end_to_end(False),
        "end_to_end_full": None if args.skip_decide else (lambda: eval_end_to_end(True)),
    }
    for k, f in steps.items():
        if f is None or (args.only and k not in args.only.split(",")):
            continue
        print(f"== {k}", flush=True)
        m[k] = f()
        print(json.dumps(m[k], indent=2), flush=True)
        mf.write_text(json.dumps(m, indent=2))
    (REPORTS / "metrics.md").write_text(to_markdown(m))


if __name__ == "__main__":
    main()
