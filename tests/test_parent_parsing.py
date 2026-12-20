"""Parent (teacher) output handling: Qwen2.5-VL resize rule and salvaging cut-off JSON."""
from __future__ import annotations

import json

import pytest

from smartcam.parent import MAX_PIXELS, MIN_PIXELS, PATCH, _parse_objects, map_name, smart_resize


@pytest.mark.parametrize("w,h", [(640, 480), (644, 322), (100, 100), (4000, 3000), (28, 2000)])
def test_smart_resize_is_patch_aligned_and_bounded(w, h):
    sw, sh = smart_resize(w, h)
    assert sw % PATCH == 0 and sh % PATCH == 0
    assert MIN_PIXELS <= sw * sh <= MAX_PIXELS
    assert abs(sw / sh - w / h) / (w / h) < 0.25  # aspect ratio roughly kept


def test_smart_resize_keeps_already_aligned_size():
    assert smart_resize(1120, 840) == (1120, 840)  # aligned and within MIN..MAX pixels


def test_smart_resize_upscales_small_images_to_min_pixels():
    assert smart_resize(644, 476) == (1064, 784)


OBJ = {"bbox_2d": [1, 2, 30, 40], "label": "hammer", "name": "claw hammer", "description": "steel head"}


def test_parse_full_json():
    objs, truncated = _parse_objects(json.dumps({"objects": [OBJ, OBJ]}))
    assert len(objs) == 2 and not truncated


def test_parse_salvages_complete_objects_from_cut_off_output():
    text = json.dumps({"objects": [OBJ, OBJ]})
    cut = text[: text.rindex("{") + 20]  # second object cut mid-way
    objs, truncated = _parse_objects(cut)
    assert truncated and len(objs) == 1
    assert objs[0]["bbox_2d"] == [1.0, 2.0, 30.0, 40.0] and objs[0]["label"] == "hammer"


def test_parse_skips_objects_with_bad_numbers():
    bad = '{"objects": [{"bbox_2d": [1, x, 3, 4], "label": "a", "name": "b", "description": "c"}, '
    objs, truncated = _parse_objects(bad)
    assert truncated and objs == []


@pytest.mark.parametrize("name,label", [("Claw Hammer", "hammer"), ("adjustable spanner", "wrench"),
                                        ("LED torch", "flashlight"), ("coffee mug", "other")])
def test_map_name(name, label):
    assert map_name(name) == label
