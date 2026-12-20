"""Central configuration: paths, model names and safety thresholds.

Every threshold that decides "act" vs "fall back" lives here so it can be
audited in one place. Thresholds marked (calibrated) are overwritten at build
time by values chosen on the *validation* split (never the test split) and
stored in artifacts/thresholds.json.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger("smartcam.config")

ROOT = Path(os.environ.get("SMARTCAM_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
RAW = DATA / "raw"
IMAGES = DATA / "images"
LABELS = DATA / "labels"
ARTIFACTS = Path(os.environ.get("SMARTCAM_ARTIFACTS", ROOT / "artifacts"))
REPORTS = ROOT / "reports"

# ---- Parent (teacher) -------------------------------------------------------
PARENT_MODEL = os.environ.get("PARENT_MODEL", "qwen2.5vl:3b")  # Qwen2.5-VL-3B-Instruct, Q4_K_M, 3.75B params
PARENT_PARAMS = 3_750_000_000
# (qwen2.5vl:7b was tried first: on an 8 GB laptop it swaps and takes >600 s per image - see report)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# ---- Children ---------------------------------------------------------------
SEE_BASE = "yolo11n.pt"                      # Ultralytics YOLO11n, 2.6M params, AGPL-3.0
RECOGNISE_BASE = "facebook/dinov2-small"     # 22M params, Apache-2.0
DECIDE_BASE = "HuggingFaceTB/SmolLM2-360M-Instruct"  # 362M params, Apache-2.0

SEE_WEIGHTS = ARTIFACTS / "see" / "best.pt"
SEE_ONNX = ARTIFACTS / "see" / "best.onnx"
SEE_ONNX_INT8 = ARTIFACTS / "see" / "best_int8.onnx"
RECOGNISE_DIR = ARTIFACTS / "recognise"
DECIDE_DIR = ARTIFACTS / "decide" / "merged"
CATALOGUE_DB = Path(os.environ.get("SMARTCAM_DB", ARTIFACTS / "catalogue.sqlite"))
THRESHOLDS_FILE = ARTIFACTS / "thresholds.json"

# ---- Runtime tuning (env-overridable; not calibrated) ------------------------
# Objects processed per frame. Boxes beyond this are NOT dropped: they go to the
# human queue as "too many objects in frame" (fail closed).
MAX_OBJECTS = int(os.environ.get("SMARTCAM_MAX_OBJECTS", "6"))
DEBOUNCE_TTL_S = float(os.environ.get("SMARTCAM_DEBOUNCE_TTL_S", "10"))      # same part, same place
DEBOUNCE_CELL_PX = int(os.environ.get("SMARTCAM_DEBOUNCE_CELL_PX", "64"))    # grid cell for "same place"
PARENT_FALLBACK_MIN_CONF = float(os.environ.get("SMARTCAM_PARENT_MIN_CONF", "0.8"))
CROP_PAD = float(os.environ.get("SMARTCAM_CROP_PAD", "0.08"))                # context around each box
RECOGNISE_K = int(os.environ.get("SMARTCAM_RECOGNISE_K", "10"))              # neighbours searched
# Input limits: protect memory against oversized uploads / decompression bombs.
MAX_FRAME_BYTES = int(os.environ.get("SMARTCAM_MAX_FRAME_BYTES", str(10 * 1024 * 1024)))   # 10 MB encoded
MAX_IMAGE_PIXELS = int(os.environ.get("SMARTCAM_MAX_IMAGE_PIXELS", str(40_000_000)))       # ~ 8K x 5K
# Parent fallback/Platt defaults used ONLY when SMARTCAM_ALLOW_UNCALIBRATED=1.
DEFAULT_REC_PLATT = [12.0, 6.0, -8.0]


class UncalibratedError(RuntimeError):
    """Raised at start-up when calibrated thresholds are required but missing."""


def allow_uncalibrated() -> bool:
    return os.environ.get("SMARTCAM_ALLOW_UNCALIBRATED", "0") == "1"


@dataclass
class Thresholds:
    # Child 1 (See): boxes below det_min are discarded as noise; boxes between
    # det_min and det_accept are "uncertain detections" -> human queue.
    det_min: float = 0.25
    det_accept: float = 0.50
    # Child 2 (Recognise): (calibrated) min cosine similarity to accept a
    # catalogue match; below it the object is treated as unknown -> escalate.
    rec_min_similarity: float = 0.55
    # (calibrated) min calibrated probability-of-correct to act on a match.
    rec_accept: float = 0.70
    # Child 3 (Decide): min probability of the chosen action.
    decide_accept: float = 0.80
    # Extra fields written by calibration (logistic params etc.)
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, require_calibrated: bool = False) -> Thresholds:
        """Load calibrated thresholds from artifacts/thresholds.json.

        require_calibrated=True (every runtime service) refuses to start without
        the file, because the defaults below were never validated on this data.
        Set SMARTCAM_ALLOW_UNCALIBRATED=1 to override (tests / first build only).
        Build steps that *write* the file call load() without the requirement.
        """
        if THRESHOLDS_FILE.exists():
            d = json.loads(THRESHOLDS_FILE.read_text())
            th = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
            log.info("thresholds loaded from %s: %s", THRESHOLDS_FILE,
                     {k: v for k, v in asdict(th).items() if k != "extra"})
            return th
        msg = f"{THRESHOLDS_FILE} not found: thresholds are uncalibrated defaults"
        if require_calibrated and not allow_uncalibrated():
            raise UncalibratedError(msg + " (run `make index` or set SMARTCAM_ALLOW_UNCALIBRATED=1)")
        log.warning(msg)
        return cls()

    def save(self) -> None:
        THRESHOLDS_FILE.parent.mkdir(parents=True, exist_ok=True)
        THRESHOLDS_FILE.write_text(json.dumps(asdict(self), indent=2))


def load_catalogue_spec() -> dict:
    return json.loads((ROOT / "configs" / "catalogue_spec.json").read_text())
