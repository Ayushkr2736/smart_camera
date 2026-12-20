"""Orchestrator HTTP service + demo dashboard.

    uvicorn smartcam.services.orchestrator_app:app --port 8000

Endpoints
  POST /v1/frame                 {"image_b64": ...}      -> FrameResult
  POST /v1/frame/upload          multipart image file     -> FrameResult
  POST /v1/tools/lookup_part     {"part_id": ...}        -> catalogue record (tool for Decide)
  GET  /v1/events, /v1/review_queue, /v1/catalogue, /health
  GET  /                          demo dashboard (static HTML, no CDN, works offline)

Transport: CHILDREN_MODE=http (default in Docker; children are separate
containers) or CHILDREN_MODE=local (all models in this process).
"""
from __future__ import annotations

import base64
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, TypeVar

import requests
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from smartcam.catalogue import Catalogue
from smartcam.config import CATALOGUE_DB, MAX_FRAME_BYTES, Thresholds
from smartcam.logging_setup import setup_logging
from smartcam.orchestrator import Children, LocalChildren, Orchestrator
from smartcam.schemas import (
    DecideRequest,
    DecideResponse,
    FrameResult,
    RecogniseRequest,
    RecogniseResponse,
    SeeRequest,
    SeeResponse,
)

setup_logging()
log = logging.getLogger("smartcam.orchestrator_app")
M = TypeVar("M", bound=BaseModel)

MODE = os.environ.get("CHILDREN_MODE", "http")
TIMEOUT = float(os.environ.get("CHILD_TIMEOUT_S", "20"))
URLS = {"see": os.environ.get("SEE_URL", "http://see:8001"),
        "recognise": os.environ.get("RECOGNISE_URL", "http://recognise:8002"),
        "decide": os.environ.get("DECIDE_URL", "http://decide:8003")}


class HttpChildren:
    """Talks to child containers using the JSON schemas. Errors raise -> fail closed."""

    def __init__(self) -> None:
        self.s = requests.Session()

    def _post(self, child: str, path: str, body: BaseModel, model: type[M]) -> M:
        r = self.s.post(f"{URLS[child]}{path}", data=body.model_dump_json(),
                        headers={"content-type": "application/json"}, timeout=TIMEOUT)
        r.raise_for_status()
        return model.model_validate_json(r.content)  # schema-validated on the way in

    def see(self, frame_id: str, image_b64: str) -> SeeResponse:
        return self._post("see", "/v1/see", SeeRequest(frame_id=frame_id, image_b64=image_b64), SeeResponse)

    def recognise(self, frame_id: str, box_id: int, crop_b64: str) -> RecogniseResponse:
        return self._post("recognise", "/v1/recognise",
                          RecogniseRequest(frame_id=frame_id, box_id=box_id, crop_b64=crop_b64), RecogniseResponse)

    def decide(self, req: DecideRequest) -> DecideResponse:
        return self._post("decide", "/v1/decide", req, DecideResponse)


db = Catalogue(CATALOGUE_DB)
_orch: Optional[Orchestrator] = None
_orch_lock = threading.Lock()


def orch() -> Orchestrator:
    """Build the orchestrator once. Double-checked lock: two requests arriving
    together at start-up must not load the models twice."""
    global _orch
    if _orch is None:
        with _orch_lock:
            if _orch is None:
                children: Children = LocalChildren(db) if MODE == "local" else HttpChildren()
                _orch = Orchestrator(children, db, Thresholds.load(require_calibrated=True),
                                     debounce=os.environ.get("DEBOUNCE", "0") == "1")
                log.info("orchestrator ready (mode=%s, parent_fallback=%s)", MODE, _orch.parent_fallback)
    return _orch


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    orch()  # fail fast at start-up (e.g. missing calibrated thresholds), not on the first frame
    yield


app = FastAPI(title="smartcam orchestrator", lifespan=lifespan)
MAX_B64 = MAX_FRAME_BYTES * 4 // 3 + 4


class FrameIn(BaseModel):
    image_b64: str = Field(..., max_length=MAX_B64)
    frame_id: Optional[str] = Field(None, max_length=64)


class LookupIn(BaseModel):
    part_id: Optional[str] = Field(None, max_length=64)


@app.get("/health")
def health() -> dict:
    status = {"orchestrator": True, "mode": MODE, "parts": len(db.all_parts())}
    if MODE == "http":
        for k, u in URLS.items():
            try:
                status[k] = requests.get(f"{u}/health", timeout=2).json().get("ready", False)
            except Exception:
                status[k] = False
    return status


@app.post("/v1/frame", response_model=FrameResult)
def frame(body: FrameIn) -> FrameResult:
    return orch().process(body.image_b64, body.frame_id)


@app.post("/v1/frame/upload", response_model=FrameResult)
async def frame_upload(file: UploadFile = File(...)) -> FrameResult:
    data = await file.read(MAX_FRAME_BYTES + 1)  # never read more than the limit into memory
    if len(data) > MAX_FRAME_BYTES:
        raise HTTPException(413, f"upload exceeds {MAX_FRAME_BYTES} bytes")
    # process() is blocking (it waits on the children). Run it in the thread pool: on the event
    # loop it would block the server, and Decide's lookup_part callback to this same server would
    # time out (a deadlock until the 5 s tool timeout).
    return await run_in_threadpool(orch().process, base64.b64encode(data).decode())


@app.post("/v1/tools/lookup_part")
def lookup_part(body: LookupIn) -> dict:
    return db.lookup_part(body.part_id)


@app.get("/v1/events")
def events(limit: int = Query(30, ge=1, le=500)) -> list[dict]:
    return db.recent("events", limit)


@app.get("/v1/review_queue")
def review_queue(limit: int = Query(30, ge=1, le=500)) -> list[dict]:
    return db.recent("review_queue", limit)


@app.get("/v1/catalogue")
def catalogue() -> list[dict]:
    return db.all_parts()


@app.get("/v1/thresholds")
def thresholds() -> dict:
    return orch().th.__dict__


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
