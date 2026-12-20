"""Orchestrator: chains See -> Recognise -> Decide and enforces the safety gates.

The orchestrator is plain Python (no model). It owns the SQLite catalogue, so
children never touch the database directly; the Decide child's `lookup_part`
tool call is executed here.

Safety gates (any failing gate => no autonomous action, item goes to fallback)
  G1 detection confidence  >= det_accept       else  human_queue ("uncertain detection")
  G2 recognised as known   (similarity >= min) else  parent / human_queue ("unknown object")
  G3 recognition confidence >= rec_accept      else  parent / human_queue ("low match confidence")
  G4 decide confidence     >= decide_accept    else  human_queue ("uncertain decision")
  G5 any child error / timeout / bad JSON       =>   human_queue (fail closed)
Fallback "parent" is only used when PARENT_FALLBACK=1 and the parent is
reachable on localhost; its answer is never acted on blindly: it must itself be
confident and name a catalogue part, and the Decide child still runs.
"""
from __future__ import annotations

import base64
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol

from smartcam.catalogue import Catalogue
from smartcam.config import DEBOUNCE_CELL_PX, DEBOUNCE_TTL_S, MAX_OBJECTS, PARENT_FALLBACK_MIN_CONF, Thresholds
from smartcam.schemas import (
    Action,
    DecideRequest,
    DecideResponse,
    FrameResult,
    ObjectResult,
    RecogniseResponse,
    SeeResponse,
)

log = logging.getLogger("smartcam.orchestrator")


class Children(Protocol):
    def see(self, frame_id: str, image_b64: str) -> SeeResponse: ...
    def recognise(self, frame_id: str, box_id: int, crop_b64: str) -> RecogniseResponse: ...
    def decide(self, req: DecideRequest) -> DecideResponse: ...


@dataclass
class Debouncer:
    """Avoid logging the same part every frame while it sits on the bench."""
    ttl_s: float = DEBOUNCE_TTL_S
    cell_px: int = DEBOUNCE_CELL_PX
    seen: dict = field(default_factory=dict)

    def is_repeat(self, part_id: str, xyxy: list[float], now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        cx, cy = (xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2
        key = (part_id, int(cx // self.cell_px), int(cy // self.cell_px))
        self.seen = {k: t for k, t in self.seen.items() if now - t < self.ttl_s}
        rep = key in self.seen
        self.seen[key] = now
        return rep


class Orchestrator:
    def __init__(self, children: Children, catalogue: Catalogue, thresholds: Optional[Thresholds] = None,
                 parent_fallback: Optional[bool] = None, debounce: bool = False, write: bool = True,
                 max_objects: int = MAX_OBJECTS):
        self.c, self.db = children, catalogue
        self.th = thresholds or Thresholds.load(require_calibrated=True)
        self.max_objects = max_objects
        self.parent_fallback = (os.environ.get("PARENT_FALLBACK", "0") == "1") if parent_fallback is None \
            else parent_fallback
        self.debouncer = Debouncer() if debounce else None
        self.write = write  # False during offline evaluation

    # ---- fallbacks -----------------------------------------------------------
    def _queue(self, frame_id: str, box_id: int, stage: str, reason: str, payload: dict[str, Any],
               crop_b64: Optional[str] = None) -> None:
        log.info("frame=%s box=%s -> human queue [%s] %s", frame_id, box_id, stage, reason)
        if self.write:
            self.db.enqueue_review(frame_id, box_id, stage, reason, payload, crop_b64)

    def _ask_parent(self, crop_b64: str) -> Optional[str]:
        """Returns a catalogue part_id if the parent is confident, else None."""
        if not self.parent_fallback:
            return None
        try:
            from smartcam import parent
            from smartcam.children.see import b64_to_image
            if not parent.is_available():
                return None
            names = {p["name"]: p["part_id"] for p in self.db.all_parts()}
            ans = parent.identify_crop(b64_to_image(crop_b64), list(names))
            if ans.get("label") in names and float(ans.get("confidence", 0)) >= PARENT_FALLBACK_MIN_CONF:
                return names[ans["label"]]
        except Exception:  # the parent is optional: any failure means "no help", never a crash
            log.warning("parent fallback failed; item stays with the human queue", exc_info=True)
            return None
        return None

    # ---- main entry ------------------------------------------------------------
    def process(self, image_b64: str, frame_id: Optional[str] = None) -> FrameResult:
        frame_id = frame_id or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        lat = {"see": 0.0, "recognise": 0.0, "decide": 0.0}
        objects: list[ObjectResult] = []
        try:
            see = self.c.see(frame_id, image_b64)
        except Exception as e:  # G5
            log.warning("frame=%s see child error: %s", frame_id, e)
            self._queue(frame_id, -1, "see", f"see child error: {e}", {})
            return FrameResult(frame_id=frame_id, objects=[], status="degraded",
                               latency_ms={**lat, "total": (time.perf_counter() - t0) * 1000})
        lat["see"] = see.latency_ms

        # Boxes arrive sorted by confidence. Beyond max_objects we do not spend
        # model time, but we never drop them silently: each one is queued.
        for box in see.boxes[self.max_objects:]:
            reason = f"too many objects in frame (> {self.max_objects}); not analysed"
            obj: dict[str, Any] = dict(box_id=box.box_id, xyxy=box.xyxy, det_confidence=box.confidence, part_id=None,
                                   part_name=None, similarity=None, rec_confidence=None, decide_confidence=None)
            self._queue(frame_id, box.box_id, "orchestrator", reason, obj, box.crop_b64)
            objects.append(ObjectResult(**obj, action=Action.escalate, reason=reason,
                                        fallback="human_queue", acted=False))

        for box in see.boxes[:self.max_objects]:
            obj = dict(box_id=box.box_id, xyxy=box.xyxy, det_confidence=box.confidence, part_id=None,
                       part_name=None, similarity=None, rec_confidence=None, decide_confidence=None)
            # --- Recognise ---------------------------------------------------
            try:
                rec = self.c.recognise(frame_id, box.box_id, box.crop_b64)
                lat["recognise"] += rec.latency_ms
            except Exception as e:  # G5
                log.warning("frame=%s box=%s recognise child error: %s", frame_id, box.box_id, e)
                self._queue(frame_id, box.box_id, "recognise", f"recognise error: {e}", obj, box.crop_b64)
                objects.append(ObjectResult(**obj, action=Action.escalate, reason="recognise child error",
                                            fallback="human_queue", acted=False))
                continue
            obj.update(part_id=rec.part_id, similarity=rec.similarity, rec_confidence=rec.confidence,
                       part_name=self.db.part_name(rec.part_id))
            part_id: Optional[str] = rec.part_id
            fallback: Literal["none", "human_queue", "parent"] = "none"

            gate_reason = None
            if box.confidence < self.th.det_accept:
                gate_reason = f"uncertain detection ({box.confidence:.2f} < {self.th.det_accept})"
            elif not rec.is_known:
                gate_reason = f"unknown object (similarity {rec.similarity:.2f} < {self.th.rec_min_similarity:.2f})"
            elif rec.confidence < self.th.rec_accept:
                gate_reason = f"low match confidence ({rec.confidence:.2f} < {self.th.rec_accept:.2f})"
            elif part_id is None:  # contract violation by the child: known but no id -> fail closed
                gate_reason = "recognise returned is_known without a part_id"

            if gate_reason and box.confidence >= self.th.det_accept:
                pid = self._ask_parent(box.crop_b64)  # optional parent escalation
                if pid is not None:
                    part_id, fallback, gate_reason = pid, "parent", None
                    obj.update(part_id=pid, part_name=self.db.part_name(pid))
            if gate_reason or part_id is None:
                gate_reason = gate_reason or "no part id"
                self._queue(frame_id, box.box_id, "gate", gate_reason, obj, box.crop_b64)
                objects.append(ObjectResult(**obj, action=Action.escalate, reason=gate_reason,
                                            fallback="human_queue", acted=False))
                continue

            if self.debouncer and self.debouncer.is_repeat(part_id, box.xyxy):
                objects.append(ObjectResult(**obj, action=Action.log, reason="already logged (debounced)",
                                            fallback=fallback, acted=False))
                continue

            # --- Decide ------------------------------------------------------
            try:
                dec = self.c.decide(DecideRequest(frame_id=frame_id, box_id=box.box_id, part_id=part_id,
                                                  match_confidence=1.0 if fallback == "parent" else rec.confidence))
                lat["decide"] += dec.latency_ms
            except Exception as e:  # G5
                log.warning("frame=%s box=%s decide child error: %s", frame_id, box.box_id, e)
                self._queue(frame_id, box.box_id, "decide", f"decide error: {e}", obj, box.crop_b64)
                objects.append(ObjectResult(**obj, action=Action.escalate, reason="decide child error",
                                            fallback="human_queue", acted=False))
                continue
            obj["decide_confidence"] = dec.confidence

            if dec.confidence < self.th.decide_accept:
                reason = f"uncertain decision ({dec.action.value} p={dec.confidence:.2f})"
                self._queue(frame_id, box.box_id, "decide", reason, {**obj, "decide": dec.model_dump()},
                            box.crop_b64)
                objects.append(ObjectResult(**obj, action=Action.escalate, reason=reason,
                                            fallback="human_queue", acted=False))
            elif dec.action == Action.escalate:
                self._queue(frame_id, box.box_id, "decide", dec.reason, {**obj, "decide": dec.model_dump()},
                            box.crop_b64)
                objects.append(ObjectResult(**obj, action=dec.action, reason=dec.reason,
                                            fallback="human_queue", acted=False))
            else:
                if self.write:
                    self.db.log_event(frame_id, box.box_id, part_id, dec.action.value, dec.reason,
                                      {**obj, "trace": [t.model_dump() for t in dec.trace]})
                objects.append(ObjectResult(**obj, action=dec.action, reason=dec.reason,
                                            fallback=fallback, acted=True))

        lat["total"] = (time.perf_counter() - t0) * 1000
        objects.sort(key=lambda o: o.box_id)
        log.info("frame=%s boxes=%d acted=%d escalated=%d total_ms=%.0f", frame_id, len(see.boxes),
                 sum(o.acted for o in objects), sum(o.action == Action.escalate for o in objects), lat["total"])
        return FrameResult(frame_id=frame_id, objects=objects,
                           status="empty" if not see.boxes else "ok",
                           latency_ms={k: round(v, 1) for k, v in lat.items()})


# --------------------------------------------------------------------------- #
# In-process transport (used for evaluation and single-container deployments)
# --------------------------------------------------------------------------- #
class LocalChildren:
    def __init__(self, catalogue: Catalogue, see_backend: Optional[str] = None, load_decide: bool = True) -> None:
        from smartcam.children.recognise import RecogniseChild
        from smartcam.children.see import SeeChild, b64_to_image
        self._img = b64_to_image
        self._see = SeeChild(backend=see_backend)
        self._rec = RecogniseChild()
        self._db = catalogue
        self._dec = None
        if load_decide:
            from smartcam.children.decide import DecideChild
            self._dec = DecideChild()

    def see(self, frame_id: str, image_b64: str) -> SeeResponse:
        return self._see(frame_id, self._img(image_b64))

    def recognise(self, frame_id: str, box_id: int, crop_b64: str) -> RecogniseResponse:
        return self._rec(frame_id, box_id, self._img(crop_b64))

    def decide(self, req: DecideRequest) -> DecideResponse:
        if self._dec is None:
            raise RuntimeError("Decide child not loaded (load_decide=False)")
        return self._dec.run(req, self._db.lookup_part)


def encode_file(path: str | os.PathLike) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()
