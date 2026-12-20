"""Render docs/architecture.png (no external tools needed, matplotlib only)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "architecture.png"
C = {"parent": "#6f42c1", "child": "#1f6feb", "orch": "#0f9d58", "data": "#8b949e", "fallback": "#d1242f",
     "bg": "#f6f8fa"}


def box(ax, x, y, w, h, text, color, fs=9, fill=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill or "white", ec=color, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#1f2328", wrap=True)


def arrow(ax, a, b, text="", color="#57606a", style="-|>", ls="-", fs=7.5, off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=color, lw=1.4, ls=ls,
                                 shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=fs, color=color)


fig, ax = plt.subplots(figsize=(15, 9.2))
ax.set_xlim(0, 15)
ax.set_ylim(0, 9.2)
ax.axis("off")

# --- build time ---------------------------------------------------------------
ax.add_patch(FancyBboxPatch((0.2, 5.3), 14.6, 3.7, boxstyle="round,pad=0.02", fc=C["bg"], ec="#d0d7de"))
ax.text(0.4, 8.75, "BUILD TIME  (offline, build machine)  ·  the parent teaches the children", fontsize=11, weight="bold")
box(ax, 0.5, 6.9, 1.9, 1.2, "Open Images V7\nraw images\n(CC BY 2.0)", C["data"])
box(ax, 3.0, 6.7, 2.6, 1.6, "PARENT\nQwen2.5-VL-3B · 3.75B\nlocal Ollama\nauto-labels boxes,\nnames, descriptions", C["parent"], fill="#f3eefc")
box(ax, 6.3, 7.6, 2.2, 0.9, "parent_labels.jsonl", C["data"])
box(ax, 6.3, 6.3, 2.2, 1.0, "hand check +\naudit vs OI humans", C["fallback"], fs=8.5)
box(ax, 9.2, 7.75, 2.5, 0.85, "Child 1: YOLO11n\nfine-tuned on parent boxes", C["child"], fs=8.5)
box(ax, 9.2, 6.75, 2.5, 0.85, "Child 2: DINOv2-s gallery\n+ thresholds (val split)", C["child"], fs=8.5)
box(ax, 9.2, 5.6, 2.5, 0.95, "Child 3: SmolLM2-360M\nLoRA on parent decision\ntraces (policy-filtered)", C["child"], fs=8.2)
box(ax, 3.0, 5.5, 2.6, 0.9, "parent writes catalogue text\n+ decision traces", C["parent"], fs=8.5, fill="#f3eefc")
box(ax, 12.3, 6.7, 2.2, 1.1, "artifacts/\nweights · index\nONNX/INT8 · sqlite", C["data"], fs=8.5)
arrow(ax, (2.4, 7.5), (3.0, 7.5))
arrow(ax, (5.6, 7.8), (6.3, 8.0))
arrow(ax, (7.4, 7.6), (7.4, 7.3), color=C["fallback"])
arrow(ax, (8.5, 8.05), (9.2, 8.15))
arrow(ax, (8.5, 7.9), (9.2, 7.2))
arrow(ax, (5.6, 5.95), (9.2, 6.05))
for y in (8.15, 7.2, 6.1):
    arrow(ax, (11.7, y), (12.3, 7.25))

# --- run time ------------------------------------------------------------------
ax.add_patch(FancyBboxPatch((0.2, 0.2), 14.6, 4.8, boxstyle="round,pad=0.02", fc="#f0fff4", ec="#9be9a8"))
ax.text(0.4, 4.72, "RUN TIME  (edge box, CPU, Docker network 'swarm' is internal: no internet)", fontsize=11, weight="bold")
box(ax, 0.5, 2.2, 1.6, 1.0, "camera\nframe", C["data"])
box(ax, 3.0, 1.7, 2.6, 2.0, "ORCHESTRATOR\nsafety gates G1–G5\nexecutes tool calls\nowns SQLite", C["orch"], fill="#e9f7ef")
box(ax, 6.9, 3.6, 3.4, 0.9, "Child 1 · See\nYOLO11n · 2.6M · boxes + crops", C["child"], fs=8.5)
box(ax, 6.9, 2.25, 3.4, 0.9, "Child 2 · Recognise\nDINOv2-s + FAISS · 22M · part_id, sim", C["child"], fs=8.5)
box(ax, 6.9, 0.9, 3.4, 0.9, "Child 3 · Decide\nSmolLM2-360M-LoRA · log / flag / escalate", C["child"], fs=8.2)
box(ax, 11.0, 3.3, 3.4, 1.0, "SQLite: parts · events\n(log / flag = acted)", C["data"], fs=8.5)
box(ax, 11.0, 1.9, 3.4, 1.0, "HUMAN REVIEW QUEUE\nlow confidence · unknown · error", C["fallback"], fs=8.5, fill="#fff1f0")
box(ax, 11.0, 0.5, 3.4, 0.9, "optional: parent escalation\n(local Ollama, PARENT_FALLBACK=1)", C["parent"], fs=8, fill="#f3eefc")
arrow(ax, (2.1, 2.7), (3.0, 2.7), "POST /v1/frame", off=(0, 0.15))
arrow(ax, (5.6, 3.4), (6.9, 4.05), "image → boxes JSON", off=(-0.35, 0.2))
arrow(ax, (5.6, 2.75), (6.9, 2.75), "crop → part_id", off=(0, 0.1))
arrow(ax, (5.6, 1.95), (6.9, 1.45), "part_id → action", off=(0.1, 0.12))
arrow(ax, (6.9, 1.1), (5.6, 1.75), "lookup_part tool", color=C["orch"], ls="--", off=(-0.1, -0.42))
arrow(ax, (10.3, 4.05), (11.0, 3.8), "acted", color=C["orch"], off=(0, 0.15))
ax.plot([4.3, 4.3, 10.6, 10.6], [1.7, 0.55, 0.55, 2.2], color=C["fallback"], lw=1.4)
arrow(ax, (10.6, 2.2), (11.0, 2.4), "", color=C["fallback"])
ax.text(7.6, 0.64, "fallback: any gate fails", fontsize=7.5, color=C["fallback"], ha="center")
ax.plot([4.0, 4.0], [1.7, 0.35], color=C["parent"], lw=1.2, ls=":")
arrow(ax, (4.0, 0.35), (11.0, 0.52), "", color=C["parent"], ls=":")
fig.savefig(OUT, dpi=160, bbox_inches="tight")
print(f"wrote {OUT}")
