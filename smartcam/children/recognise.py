"""Child 2 - Recognise: crop -> catalogue part ID + similarity.

Model: DINOv2-small (Meta, Apache-2.0, 22M params) as a frozen feature
extractor + a FAISS inner-product index of L2-normalised embeddings of the
*parent-labelled* training crops (the "gallery").

Why retrieval instead of a classifier head: adding a new part to the catalogue
is "photograph it, embed it, add rows to the index" - no retraining - and an
object far from every gallery embedding is naturally "unknown".

Decision rule
  * per-part score = max cosine similarity among the k nearest gallery items
  * part_id        = best-scoring part; margin = best - second best part
  * is_known       = similarity >= rec_min_similarity              (calibrated on val)
  * confidence     = sigmoid(a*similarity + b*margin + c)          (Platt scaling on val)
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from smartcam.config import (
    DEFAULT_REC_PLATT,
    RECOGNISE_BASE,
    RECOGNISE_DIR,
    RECOGNISE_K,
    Thresholds,
    UncalibratedError,
    allow_uncalibrated,
)
from smartcam.schemas import Candidate, ModelInfo, RecogniseResponse

log = logging.getLogger("smartcam.recognise")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224


def preprocess(img: Image.Image) -> np.ndarray:
    """Letterbox to a square (keeps the object's shape), resize, normalise."""
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (124, 116, 104))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    arr = np.asarray(canvas.resize((SIZE, SIZE), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1)


class Embedder:
    def __init__(self, device: str = "cpu"):
        from transformers import AutoModel
        self.device = device
        local = RECOGNISE_DIR / "dinov2-small"  # saved at build time -> no hub access at run time
        self.model = AutoModel.from_pretrained(local if local.exists() else RECOGNISE_BASE).to(device).eval()

    def save_local(self) -> None:
        self.model.save_pretrained(RECOGNISE_DIR / "dinov2-small", safe_serialization=True)

    @torch.inference_mode()
    def __call__(self, imgs: list[Image.Image], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), batch):
            x = torch.from_numpy(np.stack([preprocess(im) for im in imgs[i:i + batch]])).to(self.device)
            h = self.model(pixel_values=x).last_hidden_state
            # CLS token concatenated with mean of patch tokens (standard DINOv2 linear-probe feature)
            f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        return np.concatenate(out).astype("float32")


class FlatIPIndex:
    """Exact inner-product (cosine on normalised vectors) nearest-neighbour index.

    Backend: FAISS IndexFlatIP when SMARTCAM_FAISS=1 (default on Linux / Docker).
    On macOS the pip wheels of FAISS and PyTorch each bundle their own libomp and
    FAISS search segfaults once torch has run (reproduced: exit 139), so there we
    use the mathematically identical NumPy search. Gallery size (~1k vectors)
    makes exact search ~0.1 ms either way.
    """

    def __init__(self, vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.ntotal = len(self.vectors)
        use_faiss = os.environ.get("SMARTCAM_FAISS", "0" if sys.platform == "darwin" else "1") == "1"
        self.backend = "numpy"
        if use_faiss:
            import faiss
            self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss.add(self.vectors)
            self.backend = "faiss"

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(np.atleast_2d(q), dtype="float32")
        k = min(k, self.ntotal)
        if self.backend == "faiss":
            return self._faiss.search(q, k)
        sims = q @ self.vectors.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, axis=1), idx

    def save(self, path: Path) -> None:
        np.save(path, self.vectors)

    @classmethod
    def load(cls, path: Path) -> FlatIPIndex:
        return cls(np.load(path))


def sigmoid(z: float) -> float:
    return float(1 / (1 + np.exp(-z)))


class RecogniseChild:
    def __init__(self, index_dir: Path = RECOGNISE_DIR, k: int = RECOGNISE_K) -> None:
        self.embed = Embedder("cpu")
        self.index = FlatIPIndex.load(index_dir / "gallery.npy")
        self.labels = np.array(json.loads((index_dir / "gallery_labels.json").read_text()))
        self.k = k
        self.th = Thresholds.load(require_calibrated=True)
        self.platt: list[float] | None = self.th.extra.get("rec_platt")
        if self.platt is None:
            msg = "rec_platt missing from thresholds.json: match confidence would be uncalibrated"
            if not allow_uncalibrated():
                raise UncalibratedError(msg + " (run `make index` or set SMARTCAM_ALLOW_UNCALIBRATED=1)")
            log.warning("%s; using defaults %s", msg, DEFAULT_REC_PLATT)
            self.platt = DEFAULT_REC_PLATT
        self.info = ModelInfo(name=f"dinov2-small+{self.index.backend}", version=f"{self.index.ntotal}-items")
        self.embed([Image.new("RGB", (64, 64))])  # warm-up

    def score(self, emb: np.ndarray) -> dict:
        sims, idx = self.index.search(emb[None], self.k)
        best: dict[str, float] = {}
        for s, i in zip(sims[0], idx[0], strict=True):
            if i < 0:
                continue
            lab = str(self.labels[i])
            best[lab] = max(best.get(lab, -1.0), float(s))
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        top_id, top_sim = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else top_sim - 1.0
        margin = top_sim - second
        p = self.platt or DEFAULT_REC_PLATT  # always set in __init__; `or` only narrows the type
        conf = sigmoid(p[0] * top_sim + p[1] * margin + p[2])
        known = top_sim >= self.th.rec_min_similarity
        # Known: confidence = calibrated P(the matched part is correct).
        # Unknown: there is no match to be confident in, so we report
        # min(p, 1-p), which is always <= 0.5 and therefore always below
        # rec_accept. A second, independent guarantee (besides is_known=False)
        # that nothing downstream can act on a rejected match.
        return {"part_id": top_id if known else None, "best_id": top_id, "similarity": top_sim,
                "margin": margin, "is_known": known, "confidence": conf if known else min(conf, 1 - conf),
                "top_k": ranked[:3]}

    def __call__(self, frame_id: str, box_id: int, crop: Image.Image) -> RecogniseResponse:
        t0 = time.perf_counter()
        s = self.score(self.embed([crop])[0])
        return RecogniseResponse(
            frame_id=frame_id, box_id=box_id, part_id=s["part_id"],
            similarity=round(s["similarity"], 4), margin=round(s["margin"], 4), is_known=s["is_known"],
            confidence=round(s["confidence"], 4),
            top_k=[Candidate(part_id=p, similarity=round(v, 4)) for p, v in s["top_k"]],
            latency_ms=(time.perf_counter() - t0) * 1000, model=self.info)
