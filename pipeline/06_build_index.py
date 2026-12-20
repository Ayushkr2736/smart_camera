"""Step 6 - Build child 2's gallery (FAISS) and calibrate the safety thresholds.

Gallery: DINOv2-small embeddings of every TRAIN crop that the parent labelled
with a catalogue part (+ a horizontally flipped copy). Labels = parent labels.

Calibration uses the VALIDATION split only:
  positives  = val crops the parent labelled with a catalogue part
  negatives  = val crops the parent called "other" (incl. the unknown_val
               classes, which never appear in train or test)
  rec_min_similarity : lowest threshold with <= 10% of negatives accepted
                       (safety first: an unknown object should rarely be logged)
  rec_platt          : logistic P(correct | similarity, margin) fitted on val
  rec_accept         : lowest probability at which accepted val matches are
                       >= 95% correct
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam.children.recognise import Embedder, FlatIPIndex, sigmoid  # noqa: E402
from smartcam.config import DATA, LABELS, RECOGNISE_DIR, REPORTS, Thresholds  # noqa: E402

MAX_UNKNOWN_ACCEPT = 0.10
TARGET_PRECISION = 0.95
K = 10


def knn_scores(index, labels, emb):
    sims, idx = index.search(emb, K)
    out = []
    for srow, irow in zip(sims, idx):
        best = {}
        for s, i in zip(srow, irow):
            if i >= 0:
                best[labels[i]] = max(best.get(labels[i], -1.0), float(s))
        r = sorted(best.items(), key=lambda kv: -kv[1])
        out.append((r[0][0], r[0][1], r[0][1] - (r[1][1] if len(r) > 1 else r[0][1] - 1)))
    return out


def fit_logistic(X: np.ndarray, y: np.ndarray, iters: int = 4000, lr: float = 0.5, l2: float = 1e-3):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        w -= lr * (Xb.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0])
    return w.tolist()


def main() -> None:
    crops = pd.read_csv(LABELS / "crops.csv")
    emb = Embedder("cpu")
    RECOGNISE_DIR.mkdir(parents=True, exist_ok=True)
    emb.save_local()

    tr = crops[(crops.split == "train") & (crops.parent_part_id != "other")]
    ims = [Image.open(DATA / "crops" / c).convert("RGB") for c in tr.crop]
    E = np.concatenate([emb(ims), emb([ImageOps.mirror(i) for i in ims])])
    labels = list(tr.parent_part_id) * 2
    index = FlatIPIndex(E)
    index.save(RECOGNISE_DIR / "gallery.npy")
    (RECOGNISE_DIR / "gallery_labels.json").write_text(json.dumps(labels))
    print(f"gallery: {index.ntotal} embeddings, {len(set(labels))} parts, dim {E.shape[1]}, backend {index.backend}")

    va = crops[crops.split == "val"].reset_index(drop=True)
    Ev = emb([Image.open(DATA / "crops" / c).convert("RGB") for c in va.crop])
    sc = knn_scores(index, np.array(labels), Ev)
    va["pred"], va["sim"], va["margin"] = zip(*sc)
    is_unknown = (va.parent_part_id == "other").values
    neg_sims = np.sort(va.sim[is_unknown].values)
    tau = float(np.quantile(neg_sims, 1 - MAX_UNKNOWN_ACCEPT)) if len(neg_sims) else 0.5

    y = ((va.pred == va.parent_part_id) & ~is_unknown).astype(float).values
    w = fit_logistic(va[["sim", "margin"]].values * np.array([10, 10]), y)
    platt = [w[0] * 10, w[1] * 10, w[2]]
    va["p"] = [sigmoid(platt[0] * s + platt[1] * m + platt[2]) for s, m in zip(va.sim, va.margin)]
    accepted = va[va.sim >= tau]
    rec_accept = 0.7
    for p in np.arange(0.30, 0.96, 0.01):
        a = accepted[accepted.p >= p]
        if len(a) >= 5 and (a.pred == a.parent_part_id).mean() >= TARGET_PRECISION:
            rec_accept = float(round(p, 2))
            break

    th = Thresholds.load()
    th.rec_min_similarity = round(tau, 4)
    th.rec_accept = rec_accept
    th.extra["rec_platt"] = [round(v, 4) for v in platt]
    th.save()
    va.to_csv(REPORTS / "recognise_val_scores.csv", index=False)
    print(json.dumps({"rec_min_similarity": th.rec_min_similarity, "rec_accept": rec_accept,
                      "platt": th.extra["rec_platt"], "val_known": int((~is_unknown).sum()),
                      "val_unknown": int(is_unknown.sum())}, indent=2))


if __name__ == "__main__":
    main()
