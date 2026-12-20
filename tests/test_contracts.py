"""Contracts: JSON schemas, catalogue tool, decide-policy oracle, decide prompt format."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from smartcam.catalogue import Catalogue
from smartcam.children.decide import TOOL_PREFIX, TOOL_SUFFIX, tool_call_text, user_message
from smartcam.schemas import Box, RecogniseResponse, export_json_schemas

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_schema_rejects_bad_confidence():
    with pytest.raises(ValidationError):
        Box(box_id=0, xyxy=[0, 0, 1, 1], confidence=1.5, crop_b64="")
    with pytest.raises(ValidationError):
        Box(box_id=0, xyxy=[0, 0, 1], confidence=0.5, crop_b64="")


def test_schema_roundtrip():
    r = RecogniseResponse(frame_id="f", box_id=0, part_id=None, similarity=0.2, margin=0.0, is_known=False,
                          confidence=0.1, top_k=[], latency_ms=3.0, model={"name": "x"})
    assert RecogniseResponse.model_validate_json(r.model_dump_json()) == r


def test_export_json_schemas(tmp_path):
    export_json_schemas(tmp_path)
    assert (tmp_path / "FrameResult.json").exists()
    assert "confidence" in json.loads((tmp_path / "DecideResponse.json").read_text())["properties"]


def test_lookup_tool(tmp_path):
    db = Catalogue(tmp_path / "c.sqlite")
    db.upsert_part({"part_id": "P-1", "name": "n", "category": "c", "description": "d", "status": "recalled",
                    "restricted": 1})
    assert db.lookup_part("P-1")["restricted"] is True
    assert db.lookup_part("nope")["error"] == "not_found"
    assert db.lookup_part(None)["error"] == "no_part_id"


def test_oracle_policy():
    oracle = _load("07_make_decide_data").oracle
    rec = {"status": "active", "restricted": False}
    assert oracle({"part_id": None, "match_confidence": 0.9}, None, None) == "escalate"
    assert oracle({"part_id": "P", "match_confidence": 0.3}, None, None) == "escalate"
    assert oracle({"part_id": "P", "match_confidence": 0.9}, {"error": "not_found"}, None) == "escalate"
    assert oracle({"part_id": "P", "match_confidence": 0.9}, {**rec, "status": "recalled"}, "routine") == "flag_part"
    assert oracle({"part_id": "P", "match_confidence": 0.9}, {**rec, "restricted": True}, "routine") == "flag_part"
    assert oracle({"part_id": "P", "match_confidence": 0.9}, rec, "attention") == "flag_part"
    assert oracle({"part_id": "P", "match_confidence": 0.9}, rec, "routine") == "log_part"


def test_tool_call_format_matches_constrained_decoding():
    """Training targets must start with exactly the prefix the decoder forces."""
    t = tool_call_text("log_part", {"part_id": "P", "reason": "ok"})
    assert t.startswith(TOOL_PREFIX + "log_part" + TOOL_SUFFIX)
    assert json.loads(user_message({"part_id": None, "match_confidence": 0.123}))["match_confidence"] == 0.12


def test_tool_call_parser_repairs_only_missing_closing_braces():
    import pytest

    from smartcam.children.decide import parse_tool_call
    ok = parse_tool_call('{"tool": "flag_part", "arguments": { "part_id": "P-1", "reason": "x" }')
    assert ok["arguments"]["part_id"] == "P-1"
    with pytest.raises(ValueError):
        parse_tool_call('{"tool": "flag_part", "arguments": { "part_id": "P-1", "reason": "x')
