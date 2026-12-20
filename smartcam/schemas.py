"""JSON contracts between the orchestrator and each child.

These Pydantic models are the *only* way children talk to the orchestrator.
`python -m smartcam.schemas` exports them as JSON Schema files to
docs/schemas/ so they can be reviewed without reading Python.

Design rules
- Every child response carries `confidence` in [0, 1] and `latency_ms`.
- Every child response carries `model` (name + version) for traceability.
- Children never call each other; only the orchestrator chains them.
"""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"


class ModelInfo(BaseModel):
    name: str
    version: str = "1"


# --------------------------------------------------------------------------- #
# Child 1 - See: image -> boxes + crops
# --------------------------------------------------------------------------- #
class SeeRequest(BaseModel):
    schema_version: str = SCHEMA_VERSION
    frame_id: str
    image_b64: str = Field(..., description="JPEG/PNG bytes, base64-encoded")


class Box(BaseModel):
    box_id: int
    xyxy: Annotated[list[float], Field(min_length=4, max_length=4, description="Pixel coords x1,y1,x2,y2")]
    confidence: float = Field(..., ge=0, le=1)
    crop_b64: str = Field(..., description="JPEG crop of the box, base64")


class SeeResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    frame_id: str
    image_size: Annotated[list[int], Field(min_length=2, max_length=2, description="width,height")]
    boxes: list[Box]
    confidence: float = Field(..., ge=0, le=1, description="Max box confidence; 0 if no boxes")
    latency_ms: float
    model: ModelInfo


# --------------------------------------------------------------------------- #
# Child 2 - Recognise: crop -> part ID + similarity
# --------------------------------------------------------------------------- #
class RecogniseRequest(BaseModel):
    schema_version: str = SCHEMA_VERSION
    frame_id: str
    box_id: int
    crop_b64: str


class Candidate(BaseModel):
    part_id: str
    similarity: float


class RecogniseResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    frame_id: str
    box_id: int
    part_id: Optional[str] = Field(None, description="Best catalogue match, or null if unknown")
    similarity: float = Field(..., description="Cosine similarity of best match")
    margin: float = Field(..., description="Similarity gap to the best *other* part")
    is_known: bool = Field(..., description="similarity >= calibrated threshold")
    confidence: float = Field(..., ge=0, le=1, description="Calibrated P(match is correct); for unknown objects min(p, 1-p) <= 0.5")
    top_k: list[Candidate]
    latency_ms: float
    model: ModelInfo


# --------------------------------------------------------------------------- #
# Child 3 - Decide: part ID -> log | flag | escalate (via tool calls on SQLite)
# --------------------------------------------------------------------------- #
class Action(str, Enum):
    log = "log_part"
    flag = "flag_part"
    escalate = "escalate"


class DecideRequest(BaseModel):
    schema_version: str = SCHEMA_VERSION
    frame_id: str
    box_id: int
    part_id: Optional[str]
    match_confidence: float
    station: str = "bench-1"


class ToolCall(BaseModel):
    tool: str
    arguments: dict


class DecideResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    frame_id: str
    box_id: int
    action: Action
    reason: str
    confidence: float = Field(..., ge=0, le=1, description="P(action) from the model's own logits")
    action_probs: dict[str, float]
    trace: list[ToolCall] = Field(..., description="Tool calls the model made, in order")
    latency_ms: float
    model: ModelInfo


# --------------------------------------------------------------------------- #
# Orchestrator output
# --------------------------------------------------------------------------- #
FallbackKind = Literal["none", "human_queue", "parent"]


class ObjectResult(BaseModel):
    box_id: int
    xyxy: list[float]
    det_confidence: float
    part_id: Optional[str]
    part_name: Optional[str]
    similarity: Optional[float]
    rec_confidence: Optional[float]
    action: Action
    reason: str
    decide_confidence: Optional[float]
    fallback: FallbackKind
    acted: bool = Field(..., description="True only if the system acted autonomously (logged/flagged)")


class FrameResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    frame_id: str
    objects: list[ObjectResult]
    status: Literal["ok", "empty", "degraded"]
    latency_ms: dict[str, float] = Field(..., description="Per-stage and total wall time")


def export_json_schemas(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in (SeeRequest, SeeResponse, RecogniseRequest, RecogniseResponse,
              DecideRequest, DecideResponse, FrameResult):
        (out_dir / f"{m.__name__}.json").write_text(json.dumps(m.model_json_schema(), indent=2))


if __name__ == "__main__":
    from smartcam.config import ROOT
    export_json_schemas(ROOT / "docs" / "schemas")
    print("wrote docs/schemas/*.json")
