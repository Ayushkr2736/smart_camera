"""One logging format for every service: timestamp, level, logger, message.

LOG_LEVEL (default INFO) controls verbosity. Frame-level lines carry
`frame=<id>` so one frame can be followed across the orchestrator and children
with `docker compose logs | grep frame=<id>`.
"""
from __future__ import annotations

import logging
import os


def setup_logging() -> None:
    root = logging.getLogger()
    if any(getattr(h, "_smartcam", False) for h in root.handlers):
        return
    h = logging.StreamHandler()
    h._smartcam = True  # type: ignore[attr-defined]
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(h)
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
