"""HTTP layer: orchestrator endpoints, input limits and child error paths.

Models are replaced by fakes, so this runs in about a second.
"""
from __future__ import annotations

import base64
import importlib
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tests.test_orchestrator import TH, FakeChildren


def png_b64(size=(32, 32)) -> str:
    buf = io.BytesIO()
    Image.new("L", size).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def orch_app(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARTCAM_DB", str(tmp_path / "api.sqlite"))
    monkeypatch.setenv("CHILDREN_MODE", "local")
    import smartcam.config as config
    importlib.reload(config)
    import smartcam.services.orchestrator_app as app_mod
    app_mod = importlib.reload(app_mod)
    app_mod.db.upsert_part({"part_id": "P-HAM-01", "name": "hammer", "category": "hand tool",
                            "description": "d", "status": "active", "restricted": 0})
    from smartcam.orchestrator import Orchestrator
    app_mod._orch = Orchestrator(FakeChildren(), app_mod.db, TH, parent_fallback=False)
    with TestClient(app_mod.app) as client:  # runs the lifespan (reuses the fake orchestrator)
        yield client, app_mod
    importlib.reload(config)


def test_frame_acts_and_is_listed(orch_app):
    client, _ = orch_app
    r = client.post("/v1/frame", json={"image_b64": png_b64(), "frame_id": "f1"})
    assert r.status_code == 200 and r.json()["objects"][0]["acted"]
    events = client.get("/v1/events").json()
    assert len(events) == 1 and events[0]["frame_id"] == "f1"


def test_health_and_catalogue(orch_app):
    client, _ = orch_app
    assert client.get("/health").json()["parts"] == 1
    assert client.get("/v1/catalogue").json()[0]["part_id"] == "P-HAM-01"


def test_lookup_tool(orch_app):
    client, _ = orch_app
    assert client.post("/v1/tools/lookup_part", json={"part_id": "P-HAM-01"}).json()["name"] == "hammer"
    assert client.post("/v1/tools/lookup_part", json={"part_id": "NOPE"}).json()["error"] == "not_found"
    assert client.post("/v1/tools/lookup_part", json={"part_id": None}).json()["error"] == "no_part_id"


def test_list_limit_is_bounded(orch_app):
    client, _ = orch_app
    assert client.get("/v1/events?limit=0").status_code == 422
    assert client.get("/v1/events?limit=100000").status_code == 422


def test_upload_over_limit_is_rejected(orch_app, monkeypatch):
    client, app_mod = orch_app
    monkeypatch.setattr(app_mod, "MAX_FRAME_BYTES", 100)
    r = client.post("/v1/frame/upload", files={"file": ("x.jpg", b"0" * 101, "image/jpeg")})
    assert r.status_code == 413


def test_oversized_json_frame_is_rejected(orch_app):
    client, app_mod = orch_app
    r = client.post("/v1/frame", json={"image_b64": "A" * (app_mod.MAX_B64 + 1)})
    assert r.status_code == 422


class FakeSee:
    def __call__(self, frame_id, img):
        raise AssertionError("should not be reached for bad input")


@pytest.fixture
def see_app(monkeypatch):
    monkeypatch.setenv("CHILD", "see")
    import smartcam.services.children_app as child_mod
    child_mod = importlib.reload(child_mod)
    child_mod._model = FakeSee()
    return TestClient(child_mod.app), child_mod  # no `with`: skip lifespan (would load YOLO)


def test_child_rejects_undecodable_image(see_app):
    client, _ = see_app
    r = client.post("/v1/see", json={"frame_id": "f", "image_b64": base64.b64encode(b"junk").decode()})
    assert r.status_code == 422


def test_child_rejects_decompression_bomb(see_app, monkeypatch):
    client, _ = see_app
    import smartcam.children.see as see_mod
    monkeypatch.setattr(see_mod, "MAX_IMAGE_PIXELS", 32 * 32 - 1)
    r = client.post("/v1/see", json={"frame_id": "f", "image_b64": png_b64((32, 32))})
    assert r.status_code == 413


def test_child_health(see_app):
    client, _ = see_app
    assert client.get("/health").json() == {"child": "see", "ready": True}


def test_upload_does_not_block_the_event_loop(orch_app):
    """Regression: /v1/frame/upload ran process() on the event loop, so Decide's lookup_part
    callback to the orchestrator could not be served (deadlock until the tool timeout)."""
    import threading
    client, app_mod = orch_app
    seen = {}

    class CallbackChildren(FakeChildren):
        def decide(self, req):
            # simulate the Decide container calling back into the orchestrator mid-request
            t = threading.Thread(target=lambda: seen.update(r=client.get("/health").status_code))
            t.start()
            t.join(timeout=5)
            seen["finished"] = not t.is_alive()
            return super().decide(req)

    from smartcam.orchestrator import Orchestrator
    app_mod._orch = Orchestrator(CallbackChildren(), app_mod.db, TH, parent_fallback=False)
    buf = base64.b64decode(png_b64())
    r = client.post("/v1/frame/upload", files={"file": ("x.png", buf, "image/png")})
    assert r.status_code == 200 and seen.get("finished") and seen.get("r") == 200
