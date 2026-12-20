"""Label cleaning for the parent-written handling notes (Decide child data).

The parent (Qwen2.5-VL-3B) wrote two pools of free-text handling notes: "routine" (log the part)
and "attention" (flag it). Its instructions said routine notes must NOT imply a check before use,
but a manual review found that 25 of its 84 routine notes do ("Inspect for damage before use"), and
12 of its 80 attention notes actually say everything is fine ("Due for periodic review; no issues
noted."). Training on them teaches the student a contradiction: the same text gets both labels.

This module is the single rule used everywhere: the pools in step 7, the training traces in step 8,
the test scenarios in eval, and the catalogue notes. Notes that fail it are dropped, never relabelled.
"""
from __future__ import annotations

import re

# Routine notes that ask for an inspection or check are, by the site policy, attention notes.
ROUTINE_CONTRADICTS = re.compile(
    r"\b(check|checks|inspect|inspected|examine|verify|test|ensure)\b|before (each )?use|do not use if|replace",
    re.I)

# Attention notes that, on manual review, describe a part that is fine or say nothing actionable.
ATTENTION_REVIEWED_OUT = {
    "Due for periodic review; no issues noted.",
    "Environmental impact assessment required; no concerns.",
    "Inspected before use; critical functionality verified.",
    "Item awaiting maintenance; operational safety inspected.",
    "Items require proper storage, avoid direct sunlight, report any issues.",
    "Items require proper storage, avoid direct sunlight.",
    "Not in stock",
    "Quality control issues reported; quality verified.",
    "Reported issues resolved",
    "Safety check in place",
    "Safety protocol verified",
    "Supervisor sign-off needed; operational readiness confirmed.",
}


def note_is_clean(kind: str | None, note: str | None) -> bool:
    """True if the note text agrees with its label (routine -> log, attention -> flag)."""
    if kind is None or note is None:
        return True
    if kind == "routine":
        return not ROUTINE_CONTRADICTS.search(note)
    if kind == "attention":
        return note.strip() not in ATTENTION_REVIEWED_OUT
    return True


def clean_pool(kind: str, notes: list[str]) -> list[str]:
    return [n for n in notes if note_is_clean(kind, n)]


def note_of_example(ex: dict) -> str | None:
    """handling_notes from the lookup result inside a stored trace, if any."""
    import json
    for m in ex.get("messages", []):
        if m.get("role") == "tool":
            try:
                d = json.loads(m["content"])
            except (ValueError, TypeError):
                continue
            if isinstance(d, dict) and "handling_notes" in d:
                return d["handling_notes"]
    return None


def example_is_clean(ex: dict) -> bool:
    """Drop a trace only when its note is what decides the label.

    A part that is recalled, quarantined, discontinued or restricted must be flagged whatever its
    note says, so a noisy routine note there is harmless. (A first version of this filter also
    dropped those traces: 23 of 38 status-flag examples vanished and the student learned to ignore
    `status`; see reports/REPORT.md.)
    """
    if ex.get("note_kind") == "routine" and ex.get("oracle") != "log_part":
        return True
    return note_is_clean(ex.get("note_kind"), note_of_example(ex))
