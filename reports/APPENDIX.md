# Appendix to the evaluation report

Detail behind `reports/REPORT.md`. All numbers come from `reports/metrics.json`, `reports/parent_audit.json` and `reports/robustness.json`.

## A. Parent auto-labelling: engineering findings

1. **Coordinate frame.** Ollama resizes every image to at least 1 024 visual tokens before Qwen sees
   it, so boxes came back 1.6× too large. I found this with synthetic red squares at four canvas sizes
   and fixed it by reproducing Qwen's `smart_resize` (`smartcam/parent.py`) to map boxes back to the
   original frame. Every audit number below is measured after this fix.
2. **Runaway generation.** The 3B model sometimes wrote a paragraph into `name` until the output
   budget ran out, which silently produced empty labels. I fixed this with `maxLength` and
   `maxItems` in the schema, plus salvage of complete objects from cut-off JSON.
3. **Prompt design (ablation).** Both prompts were audited against the Open Images *human* boxes,
   which are used only for auditing, never for training:

| Parent prompt | Objects found (box recall @IoU 0.5) | Label accuracy when found | Non-catalogue objects marked "other" | Images with no objects |
|---|---|---|---|---|
| v1 "find these 15 catalogue types or 'other'" | 0.553 | 0.953 | **2 / 116** | 167 |
| **v2 open vocabulary: "box every object", names mapped to the catalogue by keyword** | **0.761** | 0.885 | **87 / 116** | 15 |

v1 was more accurate per box but blind to anything outside the catalogue. It even forced a yellow
notebook into "adhesive tape". A detector trained on v1 could never escalate an unknown object,
because it would never see one. v2 is the training data. Its label errors are mostly known parts
marked "other" (chisel → other ×7, flashlight → other ×6), which is the *safe* direction.

## B. Child 3 · Decide: the four data iterations

| Version | What changed | Test accuracy | Attention-note accuracy | Sent to human (G4) | Confident unsafe "log" |
|---|---|---|---|---|---|
| v1 | teacher answers in one step | 0.825 | **0.00** | – | 20 (no gate yet) |
| v2 | teacher reasons step by step (`note_requires_check` first); attention notes oversampled | 0.850 | 0.74 | 58% | 0 |
| v3 | label cleaning of parent notes, first version (over-filtered) | 0.765 | 0.26 | 61% | 2 |
| **final** | cleaning rule fixed; +360 focused parent traces (round 2); parser repairs a missing closing brace | **0.982** | **0.96** | **4.5%** | 1 |

1. **v1 → v2: teacher prompt.** In v1 the teacher flagged an "attention" note (such as "Safety check
   pending, not safe to use") only 3 times out of 49, so the student learned to *log* those parts.
   Asking the parent to answer the narrow question first, as a JSON field `note_requires_check`,
   lifted it to 16/25 on a probe.
2. **v2 in the real chain: noisy parent text.** v2 looked good on its own test set, but in the full
   chain it handled 1 of 101 known objects autonomously. Its P(action) on the real catalogue was
   ~0.55. The cause: the parent had been told that routine notes "must NOT imply any check before
   use", and 25 of its 84 did anyway ("Inspect for damage before use"). Another 12 of its 80
   attention notes said everything was fine ("Due for periodic review; no issues noted."). The
   same kind of text carried both labels. `smartcam/notes.py` now removes these (a regex for
   routine, a hand-reviewed list for attention). Notes are dropped, never relabelled.
3. **v3: the cleaning itself caused a bug.** The first filter also dropped traces where the part
   is flagged because of its *status* (recalled, quarantine, restricted) and the note is irrelevant.
   23 of 38 such examples vanished and the student learned to ignore `status`: it logged the
   quarantined drill. The fix: drop a trace only when its note decides the label (a unit test pins
   this).
4. **Final: more teacher data where the student was weak.** A second round of 360 parent traces over
   the same train parts and train-only notes, down-sampling easy log/escalate cases. Flag-on-status
   examples went from 38 to 72 and flag-on-note from 54 to 122. On the 15 real catalogue parts,
   P(correct action) went from 0.50–0.70 to 0.85–1.00.

v1/v2 were scored on all 120 test scenarios; v3 and final exclude the test scenarios whose note
contradicts its label (18 and 10, depending on the rule version). Data from earlier rounds is kept
in `data/decide/v1/`, `data/decide/train_round1_backup.jsonl` and `reports/metrics_decide_v1.json`.

Final training: 465 traces × 3 epochs on the laptop CPU in 29 minutes (batch 1, 4-step gradient
accumulation, loss only on the assistant's tool calls). Loss fell from 0.70 to 0.02.

## C. Robustness: every perturbation and edge case

| perturbation | correct auto | escalated | missed | WRONG auto | auto precision | unknown escalated |
|---|---|---|---|---|---|---|
| clean | 29 | 72 | 66 | **1** | 0.967 | 0.973 |
| blur_sigma4 | 10 | 39 | 118 | **1** | 0.909 | 0.938 |
| dark_25pct | 28 | 65 | 74 | **1** | 0.966 | 0.969 |
| overexposed | 21 | 66 | 81 | **0** | 1.0 | 1.0 |
| gaussian_noise | 8 | 38 | 122 | **0** | 1.0 | 1.0 |
| jpeg_q10 | 14 | 57 | 96 | **1** | 0.933 | 0.958 |
| rotate_90 | 3 | 6 | 159 | **0** | 1.0 | 1.0 |
| occlusion_30pct_centre | 9 | 47 | 112 | **0** | 1.0 | 1.0 |
| low_resolution_6x | 11 | 44 | 112 | **1** | 0.917 | 0.941 |
| distractor_patch | 23 | 71 | 73 | **1** | 0.958 | 0.971 |

| edge case | objects found | autonomous actions | status |
|---|---|---|---|
| empty_grey_bench | 0 | 0 | empty |
| black_frame | 0 | 0 | empty |
| white_frame | 1 | 0 | ok |
| random_noise | 0 | 0 | empty |
| wood_texture | 1 | 0 | ok |
| garbage_bytes | 0 | 0 | degraded |

## D. ONNX + INT8 export of child 1

**Stretch: ONNX + INT8 for child 1** (ONNX Runtime static QDQ, per-channel, 64 calibration images,
detection head kept in fp32):

| Variant | mAP@0.5 vs parent | mAP@0.5 vs human | File | CPU ms/img |
|---|---|---|---|---|
| PyTorch fp32 | 0.528 | 0.455 | 5.5 MB | 65 |
| ONNX fp32 | 0.504 | 0.454 | 10.7 MB | 74 |
| **ONNX INT8** | **0.502** (−0.002 vs fp32 ONNX) | 0.459 | **4.4 MB** | 88 |

INT8 loses essentially nothing in accuracy and shrinks the file 2.4×, but it is *not* faster on an
Apple ARM CPU, because ONNX Runtime has no fast INT8 path for ARM Macs. On an x86 edge box
(VNNI) or with TensorRT it would be. The 0.024 drop from PyTorch to ONNX is a pre-processing
difference: Ultralytics evaluates `.pt` with rectangular batches, while ONNX uses a fixed 640×640
letterbox.

## E. Per-part recognition (top-1 vs parent labels)

chisel 0.50, pen 0.67, screwdriver 0.70, light bulb 0.75, hammer 0.80, mouse 0.83, tape 0.88, wrench 0.88, knife 0.89; calculator, drill, flashlight, ruler, scissors and stapler 1.00.
