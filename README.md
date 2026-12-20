# Smart camera that recognises parts: a parent → children model swarm

A camera above a workbench recognises which part is placed in front of it, looks it up in a local
parts catalogue and logs it. Everything runs **on a laptop CPU, offline**.

A large vision-language **parent** (Qwen2.5-VL-3B, 3.75 B params) labels raw images. Three small
**children**, each trained or built from the parent's output and each at least **10× smaller**, do
one job each. A plain-Python **orchestrator** chains them through JSON schemas and refuses to act
when any child is unsure.

```
frame ─► Child 1 · See ───────► Child 2 · Recognise ─────► Child 3 · Decide ──────► log / flag
         YOLO11n (2.6 M)        DINOv2-small + FAISS      SmolLM2-360M + LoRA       │
         boxes + crops          part ID + similarity      tool calls on SQLite      └─► human review queue
         trained on parent      gallery = parent labels   trained on parent traces      (any gate fails)
```

<!-- RESULTS:START -->
Held-out test split (122 images, 168 human-labelled objects), laptop CPU (Apple A18 Pro, 8 GB):

| Target from the brief | Result |
|---|---|
| Detection mAP@0.5, child 1 vs parent labels | **0.528** (0.455 vs human boxes) |
| Top-1 match accuracy, child 2 | **0.831** vs parent labels · **0.907** vs human labels (parent: 0.893) |
| Unknown objects correctly escalated | **99.0%** of unknown-class crops · **97.3%** end to end |
| Decide tool-call accuracy vs policy, child 3 | **0.982** on unseen notes (parent teacher: 0.555) |
| End-to-end latency per frame on CPU | **79 ms p50 / 155 ms p95** perception · 2.7 s when a new Decide call runs |
| Precision of autonomous actions (full chain) | **0.967**; everything unsure goes to the human queue |
| INT8 accuracy loss (stretch) | **−0.002 mAP@0.5**, 2.4× smaller file |
<!-- RESULTS:END -->

Full numbers: [`reports/REPORT.md`](reports/REPORT.md) (evaluation report) · [`reports/APPENDIX.md`](reports/APPENDIX.md) · [`reports/metrics.json`](reports/metrics.json)

## Run it (3 commands)

The trained artifacts (≈650 MB zip) are produced by the pipeline below, or downloaded from the
[v1.0 release](https://github.com/Ayushkr2736/smart_camera/releases/tag/v1.0) and unzipped in the repo root.

```bash
docker compose up --build -d          # 4 containers: orchestrator, see, recognise, decide
open http://localhost:8000            # dashboard: drop a photo, watch the decision and latency
python scripts/demo.py                # normal, low-confidence and failure cases via the API
```

`scripts/demo.py` runs on the host and needs `requests` (`pip install requests`, or use the
`make setup` venv). The services refuse to start without calibrated thresholds
(`artifacts/thresholds.json`), so a missing or half-copied artifacts folder fails loudly instead of
running with untested defaults.

Optional: `PARENT_FALLBACK=1 docker compose --profile parent up` also starts the parent (local
Ollama) as an escalation target for low-confidence crops.

API: `POST /v1/frame {"image_b64": ...}` → `FrameResult`. The schemas are in
[`docs/schemas/`](docs/schemas/) and [`smartcam/schemas.py`](smartcam/schemas.py).

Runtime settings (environment variables, defaults in [`smartcam/config.py`](smartcam/config.py)):

| Variable | Default | Meaning |
|---|---|---|
| `SMARTCAM_MAX_OBJECTS` | 6 | Objects analysed per frame; extra ones are **queued for a human**, never dropped |
| `SMARTCAM_MAX_FRAME_BYTES` | 10 MB | Larger uploads get HTTP 413 |
| `SMARTCAM_MAX_IMAGE_PIXELS` | 40 M | Larger images (or decompression bombs) are rejected before decoding |
| `SMARTCAM_DEBOUNCE_TTL_S` / `_CELL_PX` | 10 s / 64 px | "Same part, same place" window when `DEBOUNCE=1` |
| `SMARTCAM_PARENT_MIN_CONF` | 0.8 | Parent fallback answer is used only above this |
| `SMARTCAM_ALLOW_UNCALIBRATED` | 0 | Set to 1 only for tests: allows start-up without `thresholds.json` |
| `LOG_LEVEL` | INFO | Every service logs one line per frame (`frame=<id>`), every escalation and every child error |

## Reproduce everything from scratch

```bash
make setup                 # Python 3.12 venv (uv) with training deps
make parent-pull           # ollama pull qwen2.5vl:3b   (≈3.2 GB, fits an 8 GB laptop)
make build-models          # all steps below, in order
make check                 # ruff + mypy + 74 unit tests (what CI runs; no models needed)
```

| Step | Script | What it does |
|---|---|---|
| 0–1 | `pipeline/00_stream_train_boxes.py`, `01_fetch_data.py` | Picks Open Images V7 images for 15 catalogue parts + 7 non-catalogue classes |
| 2 | `02_parent_label.py` | **Parent auto-labels** every image: boxes, name, description (resumable) |
| 3 | `03_audit_parent.py` | Checks the parent against OI human boxes; writes `review/hand_check.html` for a **hand check** |
| 4 | `04_make_splits.py` | Image-level 70/10/20 splits; unknown classes split into val-only and test-only |
| 5 | `05_train_see.py` | **Distils YOLO11n** from the parent's boxes (class-agnostic) |
| 6 | `06_build_index.py` | DINOv2 gallery from parent-labelled crops; **calibrates thresholds on val** |
| 7 | `07_make_decide_data.py` | Parent writes catalogue text, handling notes and **decision traces** |
| 8 | `08_train_decide.py` | **LoRA fine-tune** of SmolLM2-360M on policy-checked parent traces |
| 9 | `09_export_onnx_int8.py` | ONNX + static INT8 for child 1 (stretch) |
| eval | `eval/evaluate.py`, `eval/robustness.py` | Held-out metrics, latency, sizes; 9 perturbations + 6 edge cases (`make robustness` = the perception-only run in the report; `make robustness-full` adds Decide) |

`make children` rebuilds steps 4–9 from the committed `data/labels/parent_labels.jsonl` **without
running the parent**.

## How the hard constraints are met

| Constraint | How |
|---|---|
| 1 · Parent | `qwen2.5vl:3b` = Qwen2.5-VL-3B-Instruct, Q4_K_M GGUF, 3.75 B params, self-hosted with Ollama |
| 2 · Children ≥10× smaller, one trained | See 2.6 M (≈1 400×), Recognise 22 M (≈170×), Decide 362 M (≈10.4×). **See** and **Decide** are trained on parent-produced data; Recognise's gallery labels come from the parent. |
| 3 · Offline | No internet at run time: weights load from `./artifacts` only (`HF_HUB_OFFLINE=1`). The children's Docker network is `internal: true`. `smartcam/offline_guard.py` blocks any non-private socket (tested in `tests/test_offline_guard.py`). The optional parent fallback is a local container. |
| 4 · Hardware | Whole swarm on CPU, about 3 GB RAM. Measured on an 8 GB laptop. Latency per child and end to end is in the report. |
| 5 · Safety | Every child returns `confidence`. Five gates (G1–G5) send low-confidence, unknown and error cases to the human queue; see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). |
| 6 · Data | Open Images V7 (CC BY 4.0 annotations, CC BY 2.0 images) plus data we generated; see [`docs/DATA_AND_LICENCES.md`](docs/DATA_AND_LICENCES.md) |

## Repository layout

```
smartcam/            runtime package
  schemas.py         JSON contracts (Pydantic → docs/schemas/*.json)
  orchestrator.py    chaining + safety gates G1–G5 + debounce
  children/          see.py · recognise.py · decide.py
  services/          FastAPI apps + offline dashboard
  catalogue.py       SQLite: parts, events, review_queue
  parent.py          local Ollama client (labelling + optional escalation)
  offline_guard.py   blocks outbound network at run time
pipeline/            00–09 build steps (data → parent → children)
eval/                evaluate.py, robustness.py
tests/               pytest: gates, contracts, offline guard, API, parent parsing, scoring, KV cache
docs/                architecture, licences, demo script, next steps, AI usage
reports/             REPORT.md + generated metrics and plots
data/labels/         parent labels and splits (small, committed)
docker/, docker-compose.yml, Makefile, pyproject.toml (package + ruff/mypy/pytest config)
.github/workflows/   CI: lint, type-check, unit tests
```

## Documents

- Architecture diagram: [`docs/architecture.png`](docs/architecture.png), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Evaluation report: [`reports/REPORT.md`](reports/REPORT.md)
- 3 more months / not shipping yet: [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md)
- Demo video (generated from real outputs, silent): [`docs/demo_video.mp4`](docs/demo_video.mp4) · script for a live recording: [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md)
- Use of AI assistants: [`docs/AI_USAGE.md`](docs/AI_USAGE.md)
