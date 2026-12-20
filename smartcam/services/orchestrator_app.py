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
import os
from pathlib import Path

import requests
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from smartcam.catalogue import Catalogue
from smartcam.config import CATALOGUE_DB, Thresholds
from smartcam.orchestrator import LocalChildren, Orchestrator
from smartcam.schemas import (DecideRequest, DecideResponse, FrameResult, RecogniseRequest,
                              RecogniseResponse, SeeRequest, SeeResponse)

MODE = os.environ.get("CHILDREN_MODE", "http")
TIMEOUT = float(os.environ.get("CHILD_TIMEOUT_S", "20"))
URLS = {"see": os.environ.get("SEE_URL", "http://see:8001"),
        "recognise": os.environ.get("RECOGNISE_URL", "http://recognise:8002"),
        "decide": os.environ.get("DECIDE_URL", "http://decide:8003")}


class HttpChildren:
    """Talks to child containers using the JSON schemas. Errors raise -> fail closed."""

    def __init__(self):
        self.s = requests.Session()

    def _post(self, child, path, body: BaseModel, model):
        r = self.s.post(f"{URLS[child]}{path}", data=body.model_dump_json(),
                        headers={"content-type": "application/json"}, timeout=TIMEOUT)
        r.raise_for_status()
        return model.model_validate_json(r.content)  # schema-validated on the way in

    def see(self, frame_id, image_b64) -> SeeResponse:
        return self._post("see", "/v1/see", SeeRequest(frame_id=frame_id, image_b64=image_b64), SeeResponse)

    def recognise(self, frame_id, box_id, crop_b64) -> RecogniseResponse:
        return self._post("recognise", "/v1/recognise",
                          RecogniseRequest(frame_id=frame_id, box_id=box_id, crop_b64=crop_b64), RecogniseResponse)

    def decide(self, req: DecideRequest) -> DecideResponse:
        return self._post("decide", "/v1/decide", req, DecideResponse)


app = FastAPI(title="smartcam orchestrator")
db = Catalogue(CATALOGUE_DB)
_orch: Orchestrator | None = None


def orch() -> Orchestrator:
    global _orch
    if _orch is None:
        children = LocalChildren(db) if MODE == "local" else HttpChildren()
        _orch = Orchestrator(children, db, Thresholds.load(),
                             debounce=os.environ.get("DEBOUNCE", "0") == "1")
    return _orch


class FrameIn(BaseModel):
    image_b64: str
    frame_id: str | None = None


class LookupIn(BaseModel):
    part_id: str | None


@app.get("/health")
def health():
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
    return orch().process(base64.b64encode(await file.read()).decode())


@app.post("/v1/tools/lookup_part")
def lookup_part(body: LookupIn) -> dict:
    return db.lookup_part(body.part_id)


@app.get("/v1/events")
def events(limit: int = 30):
    return db.recent("events", limit)


@app.get("/v1/review_queue")
def review_queue(limit: int = 30):
    return db.recent("review_queue", limit)


@app.get("/v1/catalogue")
def catalogue():
    return db.all_parts()


@app.get("/v1/thresholds")
def thresholds():
    return orch().th.__dict__


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
