# Use of AI assistants

The brief allows AI assistants if their use is disclosed. An AI coding agent (Claude Code, running
locally in my editor) did a large share of the hands-on work on this project, at my direction. This
page says what it did, so a reviewer can weigh the submission accordingly.

## What the AI agent did

| Area | What the agent did |
|---|---|
| Code | Wrote most of the code: the `smartcam/` package, pipeline steps 00–09, `eval/`, tests, FastAPI services, Dockerfile, Compose and Makefile |
| Running the pipeline | Ran data download, parent labelling, training of all three children, INT8 export, evaluation, robustness tests and the Docker smoke test on this laptop |
| Debugging | Found and fixed issues during the runs, including the Ollama box-coordinate frame, runaway JSON generation, a FAISS/torch crash on macOS, MPS memory growth, contradictory parent-written notes, and a missing-brace bug in Decide's output |
| Code review | Reviewed the finished code and, after my approval, applied the fixes: calibrated thresholds required at start-up, extra objects queued instead of dropped, locked SQLite reads, upload and image-size limits, logging, a stricter offline guard, typed code, 42 more tests, lint/type-check config and CI |
| Documents | Drafted the README, the report and appendix, architecture docs, next steps and the demo script |
| Demo video | **Generated** `docs/demo_video.mp4` automatically, not recorded live. Slides are rendered from real system outputs (`scripts/capture_demo_outputs.py` → `scripts/make_demo_video.py`). The published video is silent: the generated text-to-speech narration was removed |

## What it did not do

- **Invent numbers.** Every number in the report comes from `reports/metrics.json`,
  `reports/robustness.json` or `reports/parent_audit.json`, produced by the code in this repo.
- **Use outside APIs at run time.** The system runs fully offline. The AI agent is a development
  tool and is not part of the product.
- **The hand check.** `review/hand_check.html` is a page for a human reviewer. Results only count
  once a person fills in `review/hand_check_results.json`.

## My role

<!-- Fill in honestly before submitting: e.g. choosing the approach and trade-offs, directing the
agent, reviewing and running the code, checking results, and what you can explain in the interview. -->
