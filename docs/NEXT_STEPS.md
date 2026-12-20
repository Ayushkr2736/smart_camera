# What I would do with 3 more months, and what I would not ship yet

## What I would not ship yet

1. **Trained only on internet photos, never on the real bench.** Open Images photos are cluttered,
   varied scenes, not a fixed overhead camera over a workbench. Every number in the report measures
   distribution shift as much as model quality. I would not ship until it has been evaluated on
   footage from the actual camera, lighting and parts.
2. **The Decide child, as an autonomous actor on "flag".** Its policy is simple and a rule engine
   reaches the same accuracy on structured fields. The model only adds value on free-text handling
   notes, which are also where it makes most of its mistakes. In production I would keep the rules
   as the authority and use the model as a second reader of notes, with disagreements going to a
   human.
3. **Thresholds calibrated on a small validation split.** Roughly a hundred validation crops is
   too few for a stable 95%-precision operating point. Expect drift.
4. **The parent's labels as ground truth for parts it is weak on.** The audit shows the classes
   where the teacher itself is unreliable. Students inherit those errors, so those classes need
   human labels first.
5. **Parent-written text without a human pass.** The parent was told that "routine" handling notes
   must not ask for a check before use, and 25 of its 84 did anyway. That label noise cut the Decide
   child's confidence until a rule-based filter plus a manual review removed it
   (`smartcam/notes.py`). Any text the parent generates for training needs a human pass first,
   not only a policy check on the final answer.
6. **AGPL-3.0 YOLO in a closed product.** It needs a commercial licence or a swap to an Apache-2.0
   detector.

## 3-month plan

| Month | Work | Exit criterion |
|---|---|---|
| 1 · Real data | Mount the camera; record ~2 k frames of the real 10–30 parts under shift lighting. Parent pre-labels them; a human corrects them in a labelling tool (CVAT/Label Studio). This is active learning: humans review only frames where the student and parent disagree or confidence is low. | ≥ 1 500 human-verified frames; parent-vs-human error known per class |
| 1 · Unknowns | Collect real "not in catalogue" objects (phones, mugs, hands, packaging); add open-set metrics (AUROC, FPR@95TPR) | Unknown-escalation ≥ 98% at ≤ 10% known deferral |
| 2 · Better students | Soft-label distillation for See (teacher scores, not just boxes). Fine-tune DINOv2 with a metric-learning loss on real crops (child 2 becomes trained too). Use several gallery views per part (top, side, rotated). Add temporal smoothing: decide on a track over 5 frames, not a single frame. | top-1 ≥ 97% on real bench crops; end-to-end p95 < 150 ms on target CPU |
| 2 · Decide | Make the rule engine authoritative and the LLM an advisor on free text; or distil only the note-reading part into a tiny classifier; run it via llama.cpp (Q4) | 0 unsafe "log" errors on 1 000 held-out notes |
| 3 · Productionise | Run the review queue as a real UI whose human answers are fed back as training data. Version models and thresholds together; shadow-deploy new versions; add drift monitors (similarity distribution, escalation rate per hour); an INT8 + OpenVINO/TensorRT build for the target box; signed model artifacts. | Two weeks of shadow mode with escalation rate and precision inside agreed bounds |

## Risks I would track

- Look-alike parts (screwdriver vs chisel vs pen). The confusion table names them. They need
  extra gallery views or a measurement cue (size from a calibrated camera).
- The escalation rate is a cost: a system that escalates everything is safe and useless. Report
  both numbers together, always.
- Using the parent as a run-time fallback adds 10–60 s of latency on CPU. It is fine for a
  review queue, not for a line process.
