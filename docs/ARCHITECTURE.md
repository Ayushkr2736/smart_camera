# Architecture

A rendered version is in `docs/architecture.png` (made by `scripts/draw_architecture.py`).

## 1. Build time: the parent teaches the children (offline, on the build machine)

```mermaid
flowchart LR
    OI[("Open Images V7<br/>raw images<br/>CC BY 2.0")] --> P
    subgraph Parent["Parent · Qwen2.5-VL-3B (3.75B) via local Ollama"]
        P["auto-label:<br/>boxes + name + description"]
        PT["write catalogue text,<br/>handling notes and<br/>decision traces"]
    end
    P --> L[("parent_labels.jsonl")]
    L --> H{{"hand check<br/>review/hand_check.html"}}
    L --> A{{"audit vs OI human boxes<br/>(never used for training)"}}
    L --> Y["Child 1 · See<br/>YOLO11n fine-tune<br/>(class-agnostic boxes)"]
    L --> G["Child 2 · Recognise<br/>DINOv2-small embeddings<br/>→ FAISS gallery"]
    G --> C["calibrate thresholds<br/>on VAL split<br/>(incl. unknown classes)"]
    PT --> D[("decide traces<br/>note cleaning + written-policy filter")]
    D --> Q["Child 3 · Decide<br/>SmolLM2-360M + LoRA<br/>(merged)"]
    PT --> DB[("catalogue.sqlite")]
    Y --> X["ONNX / INT8 export"]
```

## 2. Run time: the swarm on the edge box (no internet)

```mermaid
flowchart LR
    CAM["Camera frame"] -->|"POST /v1/frame"| O
    subgraph Edge["Edge box · Docker network 'swarm' is internal: true (no internet route)"]
        O["Orchestrator<br/>(plain Python, safety gates G1–G5)"]
        S["Child 1 · See<br/>YOLO11n · 2.6M"]
        R["Child 2 · Recognise<br/>DINOv2-s + FAISS · 22M"]
        D["Child 3 · Decide<br/>SmolLM2-360M-LoRA · 362M"]
        DB[("SQLite<br/>parts · events · review_queue")]
        O -->|"SeeRequest"| S -->|"SeeResponse: boxes, crops, conf"| O
        O -->|"RecogniseRequest (crop)"| R -->|"part_id, similarity, conf"| O
        O -->|"DecideRequest (part_id, conf)"| D
        D -->|"tool call: lookup_part"| O
        O -->|"record"| D
        D -->|"DecideResponse: log / flag / escalate, P(action)"| O
        O -->|"log / flag (acted)"| DB
        O -->|"low confidence, unknown, error"| HQ["human review queue"]
        HQ --- DB
        O -.->|"optional, PARENT_FALLBACK=1"| PP["Parent (local Ollama)"]
    end
    O --> UI["Dashboard :8000"]
```

## Safety gates (in `smartcam/orchestrator.py`)

| Gate | Condition to act | Otherwise |
|---|---|---|
| G1 | detection confidence ≥ `det_accept` | human queue ("uncertain detection") |
| G2 | similarity ≥ `rec_min_similarity` (calibrated on val) | parent (if enabled) → human queue ("unknown object") |
| G3 | calibrated P(correct match) ≥ `rec_accept` | parent (if enabled) → human queue |
| G4 | P(chosen action) ≥ `decide_accept` | human queue ("uncertain decision") |
| G5 | every child answered with valid JSON in time | human queue (fail closed) |

Unknown objects never reach the Decide child (G2), so a language model can never "decide" what an
unrecognised object is.

Other fail-closed rules around the gates:

- **Too many objects.** At most `SMARTCAM_MAX_OBJECTS` (6) boxes per frame go through the models,
  highest detection confidence first. Every extra box is queued for a human as "too many objects in
  frame", never silently dropped.
- **Missing calibration.** Every service refuses to start if `artifacts/thresholds.json` (or the
  Platt parameters inside it) is missing, instead of running on untested defaults.
- **Oversized input.** Frames above 10 MB or 40 M pixels are rejected (HTTP 413) before decoding.
- **Contract violation.** A Recognise answer that says "known" but carries no part ID is escalated.

## JSON contracts

`smartcam/schemas.py` (Pydantic) → exported to `docs/schemas/*.json`. Every response carries
`confidence`, `latency_ms` and `model`. Children are stateless and never call each other. The only
call a child makes is Decide's `lookup_part` tool, which goes back to the orchestrator, the sole
owner of the database.
