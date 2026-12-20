# Use of AI coding assistants

The brief allows AI coding assistants if their use is disclosed. This is how one was used.

| Where | How the assistant was used | What I did myself |
|---|---|---|
| Repository scaffolding, FastAPI services, Dockerfile/Compose, Makefile | Generated first drafts from my architecture description | Chose the architecture, the network isolation and the fail-closed rules. Reviewed and ran everything. |
| Pipeline scripts (`pipeline/`) | Drafted code for each step I specified | Chose the dataset, splits, distillation method and calibration rules |
| Decide child decoding (`smartcam/children/decide.py`) | Helped implement constrained tool-name scoring with KV-cache reuse | Designed the confidence-from-logits approach and checked tokenisation boundaries |
| Evaluation (`eval/`) | Drafted metric code | Chose which ground truth each metric uses (parent vs human vs policy) |
| Docs and report | Helped with structure and wording | All numbers come from `reports/metrics.json`, produced by the code. The failure analysis and next steps are my own judgement. |

Things the assistant did **not** do: hand-check the parent's labels (done by me with
`review/hand_check.html`), or invent any reported number.

I can explain every file in the interview. The most interesting design decisions are listed at the
end of the report.
