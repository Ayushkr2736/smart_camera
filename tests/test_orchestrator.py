"""Safety-gate tests with fake children: no models needed, runs in < 1 s.

Each test pins down one rule from smartcam/orchestrator.py: when must the
system NOT act on its own?
"""
from __future__ import annotations

import pytest

from smartcam.catalogue import Catalogue
from smartcam.config import Thresholds
from smartcam.orchestrator import Orchestrator
from smartcam.schemas import Action, Box, Candidate, DecideResponse, ModelInfo, RecogniseResponse, SeeResponse, ToolCall

INFO = ModelInfo(name="fake")


class FakeChildren:
    def __init__(self, det=0.9, sim=0.9, rec_conf=0.95, known=True, part="P-HAM-01",
                 action="log_part", dec_conf=0.97, n_boxes=1, fail=None):
        self.__dict__.update(locals())
        self.decide_calls = 0

    def see(self, frame_id, image_b64):
        if self.fail == "see":
            raise RuntimeError("boom")
        boxes = [Box(box_id=i, xyxy=[10, 10, 100, 100], confidence=self.det, crop_b64="x") for i in range(self.n_boxes)]
        return SeeResponse(frame_id=frame_id, image_size=[640, 480], boxes=boxes,
                           confidence=self.det if boxes else 0.0, latency_ms=1, model=INFO)

    def recognise(self, frame_id, box_id, crop_b64):
        if self.fail == "recognise":
            raise TimeoutError("slow")
        return RecogniseResponse(frame_id=frame_id, box_id=box_id, part_id=self.part if self.known else None,
                                 similarity=self.sim, margin=0.2, is_known=self.known, confidence=self.rec_conf,
                                 top_k=[Candidate(part_id=self.part, similarity=self.sim)], latency_ms=1, model=INFO)

    def decide(self, req):
        self.decide_calls += 1
        if self.fail == "decide":
            raise ValueError("bad json")
        return DecideResponse(frame_id=req.frame_id, box_id=req.box_id, action=Action(self.action), reason="r",
                              confidence=self.dec_conf, action_probs={self.action: self.dec_conf},
                              trace=[ToolCall(tool=self.action, arguments={})], latency_ms=1, model=INFO)


@pytest.fixture
def db(tmp_path):
    d = Catalogue(tmp_path / "c.sqlite")
    d.upsert_part({"part_id": "P-HAM-01", "name": "hammer", "category": "hand tool", "description": "d",
                   "status": "active", "restricted": 0})
    return d


TH = Thresholds(det_min=0.25, det_accept=0.5, rec_min_similarity=0.6, rec_accept=0.7, decide_accept=0.8)


def run(db, **kw):
    c = FakeChildren(**kw)
    o = Orchestrator(c, db, TH, parent_fallback=False)
    return o.process("aGVsbG8=", "f1"), c, db


def test_normal_case_logs(db):
    fr, c, db = run(db)
    assert fr.objects[0].acted and fr.objects[0].action == Action.log
    assert len(db.recent("events")) == 1 and len(db.recent("review_queue")) == 0


def test_flag_is_an_autonomous_action(db):
    fr, *_ = run(db, action="flag_part")
    assert fr.objects[0].acted and fr.objects[0].action == Action.flag


@pytest.mark.parametrize("kw,stage_text", [
    (dict(det=0.4), "uncertain detection"),
    (dict(known=False, sim=0.3), "unknown object"),
    (dict(rec_conf=0.5), "low match confidence"),
    (dict(dec_conf=0.55), "uncertain decision"),
    (dict(action="escalate"), "r"),
])
def test_low_confidence_goes_to_human_queue(db, kw, stage_text):
    fr, c, db = run(db, **kw)
    o = fr.objects[0]
    assert not o.acted and o.action == Action.escalate and o.fallback == "human_queue"
    assert stage_text in o.reason
    assert len(db.recent("events")) == 0 and len(db.recent("review_queue")) == 1


def test_gates_skip_decide(db):
    _, c, _ = run(db, known=False, sim=0.2)
    assert c.decide_calls == 0  # unknown objects never reach the decision model


@pytest.mark.parametrize("stage", ["see", "recognise", "decide"])
def test_child_failure_fails_closed(db, stage):
    fr, _, db = run(db, fail=stage)
    assert all(not o.acted for o in fr.objects)
    assert len(db.recent("events")) == 0 and len(db.recent("review_queue")) >= 1
    if stage == "see":
        assert fr.status == "degraded"


def test_empty_frame(db):
    fr, *_ = run(db, n_boxes=0)
    assert fr.status == "empty" and fr.objects == []


def test_eval_mode_writes_nothing(db):
    c = FakeChildren()
    Orchestrator(c, db, TH, parent_fallback=False, write=False).process("aGVsbG8=", "f")
    assert db.recent("events") == []


def test_debounce_prevents_double_logging(db):
    c = FakeChildren()
    o = Orchestrator(c, db, TH, parent_fallback=False, debounce=True)
    o.process("aGVsbG8=", "f1")
    fr2 = o.process("aGVsbG8=", "f2")
    assert not fr2.objects[0].acted and len(db.recent("events")) == 1


def test_objects_beyond_limit_are_queued_not_dropped(db):
    c = FakeChildren(n_boxes=5)
    fr = Orchestrator(c, db, TH, parent_fallback=False, max_objects=3).process("aGVsbG8=", "f")
    assert len(fr.objects) == 5 and [o.box_id for o in fr.objects] == [0, 1, 2, 3, 4]
    overflow = [o for o in fr.objects if "too many objects" in o.reason]
    assert len(overflow) == 2 and all(not o.acted and o.fallback == "human_queue" for o in overflow)
    assert c.decide_calls == 3
    assert len(db.recent("review_queue")) == 2


def test_known_without_part_id_fails_closed(db):
    fr, c, _ = run(db, known=True, part=None)
    assert not fr.objects[0].acted and c.decide_calls == 0


def test_parent_errors_are_logged_and_swallowed(db, monkeypatch, caplog):
    import smartcam.parent as parent
    monkeypatch.setattr(parent, "is_available", lambda: (_ for _ in ()).throw(OSError("down")))
    o = Orchestrator(FakeChildren(rec_conf=0.5), db, TH, parent_fallback=True)
    with caplog.at_level("WARNING"):
        fr = o.process("aGVsbG8=", "f")
    assert not fr.objects[0].acted and "parent fallback failed" in caplog.text


def test_recent_rejects_unknown_table(db):
    with pytest.raises(ValueError):
        db.recent("parts")


def test_runtime_refuses_uncalibrated_thresholds(tmp_path, monkeypatch):
    import smartcam.config as config
    monkeypatch.setattr(config, "THRESHOLDS_FILE", tmp_path / "missing.json")
    monkeypatch.delenv("SMARTCAM_ALLOW_UNCALIBRATED", raising=False)
    with pytest.raises(config.UncalibratedError):
        config.Thresholds.load(require_calibrated=True)
    assert config.Thresholds.load().det_accept == 0.5  # build steps may still load defaults
    monkeypatch.setenv("SMARTCAM_ALLOW_UNCALIBRATED", "1")
    assert config.Thresholds.load(require_calibrated=True).decide_accept == 0.8
