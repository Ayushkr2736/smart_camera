"""Decide's KV-cache bookkeeping (_sync) and the transformers cache API it relies on.

These break first on a transformers upgrade, so they are pinned here without
loading the 362M model.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache

from smartcam.children.decide import DecideChild


class FakeCache:
    def __init__(self):
        self.crops = []

    def crop(self, k):
        self.crops.append(k)


def fake_child():
    c = DecideChild.__new__(DecideChild)
    c.extended = []

    def _extend(state, ids):
        c.extended.append(list(ids))
        state["ids"] = state["ids"] + list(ids)
        return torch.zeros(len(ids), 3)
    c._extend = _extend
    return c


def test_sync_reuses_common_prefix():
    c, cache = fake_child(), FakeCache()
    state = {"cache": cache, "ids": [1, 2, 3, 4]}
    c._sync(state, [1, 2, 9])
    assert cache.crops == [-2] and c.extended == [[9]] and state["ids"] == [1, 2, 9]


def test_sync_identical_target_recomputes_last_token_for_logits():
    c, cache = fake_child(), FakeCache()
    state = {"cache": cache, "ids": [1, 2, 3]}
    c._sync(state, [1, 2, 3])
    assert cache.crops == [-1] and c.extended == [[3]]


def test_sync_pure_extension_does_not_crop():
    c, cache = fake_child(), FakeCache()
    state = {"cache": cache, "ids": [1, 2]}
    c._sync(state, [1, 2, 3, 4])
    assert cache.crops == [] and c.extended == [[3, 4]]


def test_dynamic_cache_negative_crop_removes_last_tokens():
    cache = DynamicCache()
    kv = torch.zeros(1, 2, 5, 4)
    cache.update(kv, kv.clone(), 0)
    cache.crop(-2)
    assert cache.get_seq_length() == 3
