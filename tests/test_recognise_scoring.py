"""Recognise decision rule on a synthetic gallery (no DINOv2 needed)."""
from __future__ import annotations

import numpy as np
import pytest

from smartcam.children.recognise import FlatIPIndex, RecogniseChild, sigmoid
from smartcam.config import Thresholds


def unit(v):
    v = np.asarray(v, dtype="float32")
    return v / np.linalg.norm(v)


@pytest.fixture
def child():
    c = RecogniseChild.__new__(RecogniseChild)  # skip model loading; score() only needs these
    gallery = np.stack([unit([1, 0, 0]), unit([0.95, 0.05, 0]), unit([0, 1, 0]), unit([0, 0.9, 0.1])])
    c.index = FlatIPIndex(gallery)
    c.labels = np.array(["P-A", "P-A", "P-B", "P-B"])
    c.k = 4
    c.th = Thresholds(rec_min_similarity=0.6)
    c.platt = [12.0, 6.0, -8.0]
    return c


def test_numpy_index_matches_brute_force():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(50, 8)).astype("float32")
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    sims, idx = FlatIPIndex(g).search(g[3], 5)
    assert idx[0][0] == 3 and sims[0][0] == pytest.approx(1.0, abs=1e-5)
    assert list(sims[0]) == sorted(sims[0], reverse=True)


def test_known_match_uses_per_part_max_and_margin(child):
    s = child.score(unit([1, 0.02, 0]))
    assert s["is_known"] and s["part_id"] == "P-A"
    assert s["margin"] == pytest.approx(s["similarity"] - dict(s["top_k"])["P-B"])
    p = child.platt
    assert s["confidence"] == pytest.approx(sigmoid(p[0] * s["similarity"] + p[1] * s["margin"] + p[2]))


def test_unknown_object_has_no_part_and_low_confidence(child):
    s = child.score(unit([0, 0, 1]))  # far from both parts
    assert not s["is_known"] and s["part_id"] is None and s["best_id"] in {"P-A", "P-B"}
    assert s["confidence"] <= 0.5  # min(p, 1-p): never actionable


def test_single_part_gallery_margin(child):
    child.labels = np.array(["P-A"] * 4)
    s = child.score(unit([1, 0, 0]))
    assert s["margin"] == pytest.approx(1.0)  # documented convention: second = top - 1
