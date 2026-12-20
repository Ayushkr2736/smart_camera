"""Debouncer: the same part in the same place is logged once per TTL."""
from __future__ import annotations

from smartcam.orchestrator import Debouncer

BOX = [100, 100, 140, 140]


def test_repeat_within_ttl_then_expires():
    d = Debouncer(ttl_s=10, cell_px=64)
    assert not d.is_repeat("P-A", BOX, now=0)
    assert d.is_repeat("P-A", BOX, now=5)
    assert not d.is_repeat("P-A", BOX, now=16)  # 11 s after the last sighting


def test_different_part_or_place_is_not_a_repeat():
    d = Debouncer(ttl_s=10, cell_px=64)
    d.is_repeat("P-A", BOX, now=0)
    assert not d.is_repeat("P-B", BOX, now=1)
    assert not d.is_repeat("P-A", [400, 400, 440, 440], now=1)


def test_old_entries_are_pruned():
    d = Debouncer(ttl_s=1, cell_px=64)
    for i in range(100):
        d.is_repeat(f"P-{i}", BOX, now=0)
    d.is_repeat("P-x", BOX, now=5)
    assert len(d.seen) == 1
