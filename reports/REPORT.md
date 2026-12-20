# Evaluation report: smart camera parts swarm

**System.** A parent vision-language model (Qwen2.5-VL-3B, 3.75 B params, self-hosted with Ollama)
labelled 467 raw Open Images photos and wrote decision examples. Three children, each with one job,
were built from that output:

- **See:** YOLO11n, trained on the parent's boxes.
- **Recognise:** DINOv2-small plus an exact cosine index over parent-labelled crops.
- **Decide:** SmolLM2-360M, LoRA-trained on parent decision traces, making tool calls against
  SQLite.

A plain-Python orchestrator chains them through JSON schemas and enforces five safety gates. All
numbers come from `reports/metrics.json` and `reports/robustness.json` (`make eval robustness`; the robustness run is perception-only, `make robustness-full` adds Decide) on
the **held-out test split**: 122 images, never used for training or calibration. They were measured
on CPU on an 8 GB Apple A18 Pro laptop. Detail is in [`APPENDIX.md`](APPENDIX.md).

## 1. Results against the brief's targets

| Target from the brief | Result on held-out test | Context |
|---|---|---|
| Child 1 · See: mAP@0.5 vs parent labels | **0.528** (PyTorch) · 0.502 (INT8) | 0.455 vs *human* boxes |
| Child 2 · Recognise: top-1 match | **0.831** vs parent labels · **0.907** vs human labels | the parent itself: 0.893 vs human on the same crops |
| Unknown-object escalation rate | **99.0%** of 104 crops of held-out unknown classes · **97.3%** (36/37) of detected unknown objects end to end | no unknown object reaches the language model |
| End-to-end latency per frame on CPU (aim < 300 ms) | **79 ms p50 / 155 ms p95** for See → Recognise → gates | a frame that needs a *new* Decide call: 2.7 s (§5) |
| Child 3 · Decide: tool-call accuracy vs written policy | **0.982** (110 scenarios, notes never seen in training) | the parent: 0.555 on the same scenarios |
| Stretch: INT8 accuracy loss | **−0.002 mAP@0.5** vs fp32 ONNX, file 2.4× smaller | not faster on ARM (§5) |
| Safety: precision of autonomous actions (full chain) | **0.967** (29 of 30 correct) | the one error: a phone logged as a calculator (§7) |

## 2. Model sizes (every child must be at least 10× smaller than the parent)

| Model | Params | × smaller than parent | On disk |
|---|---|---|---|
| Parent: Qwen2.5-VL-3B-Instruct (Q4_K_M) | 3.75 B | – | 3.2 GB |
| Child 1 · See: YOLO11n | 2.6 M | **1 440×** | 5.5 MB (.pt), 4.4 MB (INT8 ONNX) |
| Child 2 · Recognise: DINOv2-small + index | 22 M | **170×** | 88 MB + 1.9 MB gallery |
| Child 3 · Decide: SmolLM2-360M + merged LoRA | 362 M | **10.4×** | 727 MB (bf16) |

**Why a 3B parent and not 7B.** Qwen2.5-VL-7B was tried first. On 8 GB, Ollama could put only 34%
of it on the GPU, the machine used 8.6 GB of swap, and one image took more than 600 s. The 3B parent
runs fully on the GPU in about 20 s per image. Keeping the 10× rule with the smaller parent forced
the Decide child down from Qwen2.5-0.5B to SmolLM2-360M.

## 3. How the parent's output became training data

**Images (children 1 and 2).** The parent returns `{bbox_2d, label, name, description}` under a JSON
schema enforced by Ollama. Two bugs had to be fixed before any label was usable (Appendix A):

- Ollama resizes images before Qwen sees them, so boxes came back 1.6× too large. The fix
  reproduces Qwen's `smart_resize`.
- The model sometimes ran away inside a JSON field. The fix is `maxLength` / `maxItems` in the
  schema, plus salvage of complete objects from cut-off output.

The prompt was chosen by ablation against the Open Images *human* boxes, which were used only for
auditing:

| Parent prompt | Box recall @IoU 0.5 | Label accuracy when found | Non-catalogue objects marked "other" |
|---|---|---|---|
| v1 "find these 15 catalogue types or 'other'" | 0.553 | 0.953 | **2 / 116** |
| **v2 open vocabulary, names mapped to the catalogue** | **0.761** | 0.885 | **87 / 116** |

v1 was more accurate per box but blind to anything outside the catalogue. A detector trained on it
could never escalate an unknown object, because it would never see one, so v2 is the training data.
Its label errors are mostly known parts called "other", which is the safe direction. A 60-image
hand-check page (`review/hand_check.html`) complements the automated audit.

**Review of the 60 sampled images.** The human hand check has not been done yet. As a stand-in,
the AI coding agent looked at each of the 60 images and judged every parent box
(`review/ai_review_results.json`, summarised under `ai_review` in `reports/parent_audit.json`).
This is one model checking another, not a person, so treat it as a second opinion:

| Reviewed by the AI agent | Result |
|---|---|
| Boxes judged | 102 |
| Correct (box and label) | 90 (precision 0.882) |
| Wrong label | 6 |
| Wrong box | 5 |
| Should not exist | 1 |
| Objects the parent missed | 24 (recall 0.789) |

It agrees with the automated audit on the kind of error. Of the six wrong labels, three are known
parts called "other" and two are measuring tapes called "adhesive tape". Six of the missed objects are
catalogue parts (three rulers, a chisel, scissors and a flashlight) sitting beside the main object.

**Decision traces (child 3).** The parent wrote the catalogue text, pools of "routine" and
"attention" handling notes (split 80/20, so test notes are phrasings the student never saw), and,
for sampled scenarios, the tool call plus a reason. The scenarios cover the 15 real parts plus 40
invented ones, so the student must *read* the record. A written policy (`oracle()`) checks every
trace, and disagreeing traces are dropped. Of 840 parent traces, **465** were kept for training.

Getting this child right took four iterations, and each problem was found by an evaluation
(Appendix B):

| Version | Change | Test accuracy | Attention notes | Sent to human (G4) |
|---|---|---|---|---|
| v1 | teacher answers in one step | 0.825 | **0.00** | – |
| v2 | teacher first answers `note_requires_check`, then the tool | 0.850 | 0.74 | 58% |
| v3 | parent-note cleaning, first version | 0.765 | 0.26 | 61% |
| **final** | cleaning fixed + 360 focused parent traces | **0.982** | **0.96** | **4.5%** |

The two most useful findings:

1. **The parent's own text was contradictory.** v2 passed its test set but, in the full chain,
   handled 1 of 101 objects, with P(action) ≈ 0.55. The parent had been told that routine notes
   must not ask for a check, and 25 of its 84 did ("Inspect for damage before use"). Another 12
   "attention" notes said all was fine. `smartcam/notes.py` drops these notes; it never relabels
   them.
2. **The cleaning introduced its own bug.** It also removed traces where a part is flagged
   because of its *status*. The student then logged a quarantined drill. Dropping a trace only when
   its note decides the label (pinned by a unit test), plus a second round of parent traces aimed
   at flag cases, took P(correct) on the 15 real parts from 0.50–0.70 to 0.85–1.00.

**Student training.**

- **See:** YOLO11n from COCO weights, 60 epochs, one class-agnostic class "part", so unknown objects
  are still boxed and can be escalated.
- **Recognise:** frozen DINOv2-small with 622 gallery embeddings. Thresholds were calibrated on the
  **validation split**, which holds three unknown classes (teddy bear, banana, watch) absent from
  test:
  - similarity cut-off at the 90th percentile of unknowns, giving 0.588;
  - a Platt-scaled P(correct) from similarity and margin;
  - the act threshold is the lowest P with ≥ 95% precision, giving 0.72.
- **Decide:** LoRA r = 16, 3 epochs on CPU (29 min), loss on the tool calls only, then merged. Its
  confidence is **not a number the model writes**: the allowed tool names are scored under the model
  and P(action) is their softmax.

## 4. Child vs parent on the same held-out test set

| Job | Metric | Parent | Child |
|---|---|---|---|
| Detect | mAP@0.5 vs human labels | P 0.51 / R 0.77 (no scores, so no AP) | **0.455** |
| Recognise | top-1 vs human labels (75 crops) | 0.893 | **0.907** |
| | crops of held-out unknown classes escalated | 87/116 called "other" | **0.990** |
| Decide | tool-call accuracy vs policy (110 scenarios) | 0.555 | **0.982** |

**Two students beat their teacher.** The recogniser does, because retrieval over many labelled crops
averages out single teacher mistakes. Decide does, because it learned only from the parent traces
that the policy accepted. The detector is the weak link: 0.53 mAP against its own teacher, trained
on 265 cluttered photos where the teacher is inconsistent about what counts as one object. Long,
thin tools are confused with each other: top-1 is 0.50 for chisel, 0.67 for pen and 0.70 for
screwdriver.

## 5. Latency (CPU only, models loaded, all 122 test images)

| Stage | p50 | p95 | Runs |
|---|---|---|---|
| Child 1 · See | 30 ms | 40 ms | every frame |
| Child 2 · Recognise (all crops in the frame) | 50 ms | 126 ms | frames with a detection |
| **Perception: See + Recognise + gates** | **79 ms** | **155 ms** | every frame |
| Child 3 · Decide (two tool-call turns) | 2 660 ms | 2 990 ms | objects that pass G1–G3 (~1 frame in 4) |

**The < 300 ms target is met for perception, not for a frame that needs a new decision.** Decide
writes about 25 tokens on a 362 M model in fp32 PyTorch. The dashboard shows the perception result
straight away, and with `DEBOUNCE=1` Decide runs once per part *placement*, not per frame. Next
steps would be Q4 llama.cpp and caching decisions per `(part_id, catalogue version)`. In Docker on
the same laptop (Linux VM, 4 threads, short of memory), frames took 170–420 ms without Decide and
about 9 s with it. The native numbers above are the reference.

**INT8 (stretch).** ONNX Runtime static QDQ, per-channel, detection head kept in fp32:

| Variant | mAP@0.5 vs parent | File | CPU ms/img |
|---|---|---|---|
| ONNX fp32 | 0.504 | 10.7 MB | 74 |
| ONNX INT8 | 0.502 | 4.4 MB | 88 |

The loss is negligible, but INT8 is not faster on an ARM Mac, because ONNX Runtime has no fast INT8
kernels there. x86 VNNI or TensorRT would be faster.

## 6. Safety and robustness

**Gates** (`smartcam/orchestrator.py`), each pinned by `tests/test_orchestrator.py`:

- G1: detection confidence.
- G2: known object (similarity ≥ 0.588).
- G3: P(correct match) ≥ 0.72.
- G4: P(action) ≥ 0.80.
- G5: any child error, timeout or bad JSON fails closed to the human queue.

Unknown objects never reach the language model.

**Robustness.** All 122 test images were run under 9 corruptions (Appendix C):

| Condition | Correct auto | Escalated | Missed | **Wrong auto** |
|---|---|---|---|---|
| clean | 29 | 72 | 66 | **1** |
| blur σ 4 | 10 | 39 | 118 | **1** |
| dark 25% | 28 | 65 | 74 | **1** |
| Gaussian noise | 8 | 38 | 122 | **0** |
| JPEG q10 | 14 | 57 | 96 | **1** |
| rotated 90° | 3 | 6 | 159 | **0** |
| 30% occlusion | 9 | 47 | 112 | **0** |

Wrong autonomous actions stay at 0–1 under every corruption. A worse image means fewer detections
and more escalations, not guessing. None of the 6 edge-case frames produces an action: empty bench,
black, white, noise, wood texture, and undecodable bytes (reported as `degraded`).

**Offline.** `smartcam/offline_guard.py` blocks every non-private socket (tested), weights load only
from `./artifacts`, and the children's Docker network is `internal: true`. All evaluation ran with
the guard on.

## 7. Where it fails

1. **The detector misses a third of the objects.** 36 of 101 catalogue objects and 30 of 67 unknown
   objects get no box at IoU ≥ 0.5. This is the largest loss in the system. It is safe, but not
   useful.
2. **A mobile phone was logged as a calculator.** It matched above both recognise thresholds
   (similarity 0.74). This is the only wrong autonomous action on the test set and the failure case
   in the demo. Near-miss negatives in the gallery would catch it.
3. **Decide's one confident unsafe error.** "Not fit for purpose", a terse phrasing never seen in
   training, was logged at P = 0.81, just above the 0.80 gate. A similar error at P = 0.70 was
   stopped by G4.
4. **Look-alike thin tools** (above). G3 sends most of them to a human: 52% of known crops are
   accepted, at 100% precision.
5. **Rotation:** 159 of 168 objects are missed at 90°. **Latency:** 2.7 s per new decision.

## 8. Limits of this evaluation

- The test set is small: 122 images, about 6 objects per part, so expect ±5–10 points.
- Open Images photos are not a fixed bench camera. Real footage would be easier to detect in, but
  would contain look-alike parts.
- On the structured fields, rules alone would match Decide. The model earns its place on
  free-text notes (0.957 on unseen ones), which is why that is reported separately.

What I would do with 3 more months, and what I would not ship: [`docs/NEXT_STEPS.md`](../docs/NEXT_STEPS.md).
