# Use of AI assistants

The brief allows AI assistants if their use is disclosed. I built this project with an AI coding
agent (Claude Code, running locally in my editor). It did a large share of the hands-on work at my
direction. This page says what it did and what I did, so a reviewer can weigh the submission
accordingly.

## What the AI agent did

| Area | What the agent did |
|---|---|
| Code | Wrote most of the code: the `smartcam/` package, pipeline steps 00–09, `eval/`, tests, FastAPI services, Dockerfile, Compose and Makefile |

| Debugging | Found and fixed issues during the runs, including the Ollama box-coordinate frame, runaway JSON generation, a FAISS/torch crash on macOS, MPS memory growth, contradictory parent-written notes, and a missing-brace bug in Decide's output |
| Code review | Reviewed the finished code and, after my approval, applied the fixes: calibrated thresholds required at start-up, extra objects queued instead of dropped, locked SQLite reads, upload and image-size limits, logging, a stricter offline guard, typed code, 43 more tests, lint/type-check config and CI |


## What it did not do
| Running the pipeline | Ran data download, parent labelling, training of all three children, INT8 export, evaluation, robustness tests and the Docker smoke tests on my laptop |
| Documents | Drafted the README, the report and appendix, architecture docs, next steps and the demo script, which I reviewed |
| Demo video | **Generated** `docs/demo_video.mp4` automatically, not recorded live. Slides are rendered from real system outputs (`scripts/capture_demo_outputs.py` → `scripts/make_demo_video.py`). The published video is silent: I had the generated text-to-speech narration removed |
- **Invent numbers.** Every number in the report comes from `reports/metrics.json`,
  `reports/robustness.json` or `reports/parent_audit.json`, produced by the code in this repo.
- **Use outside APIs at run time.** The system runs fully offline. The AI agent is a development
  tool and is not part of the product.
- **The hand check.** `review/hand_check.html` is a page for a human reviewer. Results only count
  once a person fills in `review/hand_check_results.json`. That file does not exist yet: I have not
  done the hand check. At my request the AI agent reviewed the same 60 images itself. Its verdicts
  are in `review/ai_review_results.json` and are reported separately as `ai_review`, never as the
  hand check.

## My role

**Background.** I work as an Associate Product Engineer on backend AI systems at Rumik.ai. The
parts of that job closest to this exercise:

- I own end-to-end development of a vision agent and a video-calling feature, from design to
  production release, and I have worked on an avatar model.
- I built the orchestration layer for a computer-use product: coordinating agent workflows and tool
  execution across Android and iOS.
- I have built and tested hundreds of AI agents, validating behaviour and reliability before release.
- I maintain backend services with retries, state management and failure recovery, including
  payment infrastructure across three gateways.

**On this project** I acted as the engineer directing an AI agent:

- **Direction.** I gave the agent the brief, asked for a briefing and a plan before any code was
  written, and then let it work through the build while reporting progress to me.
- **Decisions.** The agent proposed most of the technical choices (for example the 3B parent after
  the 7B model could not run on my 8 GB laptop) and I accepted them. I decided to publish the demo
  video silent, without the synthetic voice, and to publish the repository and model release.
- **Quality gate.** I asked for a full code review of the finished system with the rule that no
  file changed without my approval, received the 20 findings, and approved the fixes.
- **Testing.** I asked for the system to be run locally so I could test it through the dashboard.
  That run exposed a real deadlock in the upload endpoint, which the scripted demo had not hit.
- **Understanding.** I worked through the architecture, each model choice and its alternatives,
  the Decide debugging story and the evaluation numbers, so that I can explain the system in the
  interview.

What I did not do myself: I did not hand-write most of the code or run the training commands by
hand. My experience with agent orchestration, tool calling and fail-safe backend design is what I
bring to judging the agent's output and to explaining and extending this system.
