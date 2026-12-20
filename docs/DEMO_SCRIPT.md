# Demo video script (≤ 5 minutes)

Record with QuickTime (File → New Screen Recording) or OBS. Before recording, run
`make up`, `python scripts/demo.py --pick` and open http://localhost:8000.

| Time | Show | Say (roughly) |
|---|---|---|
| 0:00–0:30 | `docs/architecture.png` | "One parent, Qwen2.5-VL-3B, labelled the images. Three children, each at least 10× smaller, do one job each. The orchestrator chains them through JSON and owns all the safety gates." |
| 0:30–0:50 | Terminal: `docker compose ps`, then `docker network inspect exercisesmartcamera_swarm \| grep Internal` | "Four containers. The children's network is internal, so there is no route to the internet." |
| 0:50–1:50 | Dashboard: drop `demo/1_normal.jpg` | **Normal case.** Point at the box, the part name, the similarity, the decision and its probability, and the latency tiles. Open the event log: "Logged autonomously." |
| 1:50–2:50 | Drop `demo/2_low_confidence.jpg` | **Low-confidence case.** "This object is not in the catalogue. Similarity is below the threshold calibrated on validation, so it never reaches the decision model. It goes to the human review queue." Show the queue entry. |
| 2:50–3:50 | Drop `demo/3_failure.jpg`, then run `python scripts/demo.py` in the terminal (the corrupted-frame injection) | **Failure case.** A mobile phone, which is not in the catalogue, is logged as a calculator (similarity 0.74, above both thresholds). Say plainly: "This is the one wrong autonomous action on the test set. A phone and a calculator are both flat rectangles with buttons. The fix is near-miss negatives in the gallery." Then: "A corrupted frame fails closed, nothing is logged." |
| 3:50–4:30 | `reports/metrics.md` / report table | mAP@0.5 vs parent, top-1, unknown-escalation rate, latency per child and end to end, INT8 loss |
| 4:30–5:00 | `docs/NEXT_STEPS.md` | "What I would not ship yet, and the next three months." |

The Decide child takes about 9 s inside Docker on an 8 GB laptop (2.7 s natively), so say so
rather than cutting it. Alternatively, run the API natively (`CHILDREN_MODE=local uvicorn
smartcam.services.orchestrator_app:app`) for the dashboard part of the video.

Tips: zoom the browser to 125%, close other apps (8 GB RAM), and run one warm-up frame before
recording so the first-call latency doesn't show.
