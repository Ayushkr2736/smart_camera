"""FastAPI apps for the three children. One process per child in Docker Compose.

    CHILD=see        uvicorn smartcam.services.children_app:app --port 8001
    CHILD=recognise  uvicorn smartcam.services.children_app:app --port 8002
    CHILD=decide     uvicorn smartcam.services.children_app:app --port 8003

Each child exposes exactly one POST endpoint taking/returning the JSON schemas
in smartcam/schemas.py, plus GET /health. The Decide child executes its
`lookup_part` tool by calling back the *orchestrator* (ORCHESTRATOR_URL), so it
never talks to anything except the orchestrator.
"""
from __future__ import annotations

import os

import requests
from fastapi import FastAPI, HTTPException

from smartcam.schemas import (DecideRequest, DecideResponse, RecogniseRequest, RecogniseResponse,
                              SeeRequest, SeeResponse)

CHILD = os.environ.get("CHILD", "see")
ORCH = os.environ.get("ORCHESTRATOR_URL", "http://orchestrator:8000")
app = FastAPI(title=f"smartcam child: {CHILD}")
_model = None


@app.on_event("startup")
def load() -> None:
    global _model
    if CHILD == "see":
        from smartcam.children.see import SeeChild
        _model = SeeChild()
    elif CHILD == "recognise":
        from smartcam.children.recognise import RecogniseChild
        _model = RecogniseChild()
    elif CHILD == "decide":
        from smartcam.children.decide import DecideChild
        _model = DecideChild()
    else:
        raise RuntimeError(f"unknown CHILD={CHILD}")


@app.get("/health")
def health() -> dict:
    return {"child": CHILD, "ready": _model is not None}


if CHILD == "see":
    @app.post("/v1/see", response_model=SeeResponse)
    def see(req: SeeRequest) -> SeeResponse:
        from smartcam.children.see import b64_to_image
        try:
            img = b64_to_image(req.image_b64)
        except Exception:
            raise HTTPException(422, "image_b64 is not a decodable image")
        return _model(req.frame_id, img)

elif CHILD == "recognise":
    @app.post("/v1/recognise", response_model=RecogniseResponse)
    def recognise(req: RecogniseRequest) -> RecogniseResponse:
        from smartcam.children.see import b64_to_image
        try:
            img = b64_to_image(req.crop_b64)
        except Exception:
            raise HTTPException(422, "crop_b64 is not a decodable image")
        return _model(req.frame_id, req.box_id, img)

elif CHILD == "decide":
    def _lookup(part_id):
        r = requests.post(f"{ORCH}/v1/tools/lookup_part", json={"part_id": part_id}, timeout=5)
        r.raise_for_status()
        return r.json()

    @app.post("/v1/decide", response_model=DecideResponse)
    def decide(req: DecideRequest) -> DecideResponse:
        return _model.run(req, _lookup)
