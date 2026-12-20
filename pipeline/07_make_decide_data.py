"""Step 7 - Build the catalogue and the Decide child's training data with the parent.

7a  Catalogue (SQLite). For each part the parent writes a one-sentence
    catalogue description from its own crop descriptions (step 2). Status /
    restricted flags come from configs/catalogue_spec.json (a site policy),
    and the parent writes the free-text handling notes.
7b  Handling-note pools. The parent writes many short notes of two kinds:
      "routine"   - storage, cleaning, usage tips    -> do not block logging
      "attention" - inspect first, calibration due,   -> must be flagged
                    do not issue, damaged batch ...
    Pools are split 80/20 so test notes are phrasings the child never saw.
7c  Scenarios + teacher traces. We sample requests (part id, match
    confidence) and catalogue records (real parts AND invented parts, so the
    child learns to *read* the record rather than memorise IDs). The parent,
    acting as the decision-maker, writes the tool call + reason.
    A rule-based oracle states the intended policy; teacher traces that
    disagree with it are dropped from training and counted in the report.

Outputs: artifacts/catalogue.sqlite, data/decide/{train,test}.jsonl,
         data/decide/teacher_stats.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam import parent  # noqa: E402
from smartcam.catalogue import Catalogue  # noqa: E402
from smartcam.children.decide import SYSTEM_PROMPT, tool_call_text, user_message  # noqa: E402
from smartcam.config import CATALOGUE_DB, DATA, LABELS, load_catalogue_spec  # noqa: E402
from smartcam.notes import clean_pool  # noqa: E402

OUT = DATA / "decide"
ACTIONS = ["log_part", "flag_part", "escalate"]


# --------------------------------------------------------------------------- #
# Oracle: the written site policy, used to check (not replace) the teacher.
# --------------------------------------------------------------------------- #
def oracle(req: dict, record: dict | None, note_kind: str | None) -> str:
    if req["part_id"] is None or req["match_confidence"] < 0.5:
        return "escalate"
    if record is None or "error" in record:
        return "escalate"
    if record["status"] != "active" or record["restricted"] or note_kind == "attention":
        return "flag_part"
    return "log_part"


# --------------------------------------------------------------------------- #
# 7a / 7b - parent-written text
# --------------------------------------------------------------------------- #
def parent_json(prompt: str, schema: dict, temperature: float = 0.7, num_predict: int = 900) -> dict:
    txt, _ = parent.chat([{"role": "user", "content": prompt}], fmt=schema, temperature=temperature,
                         num_predict=num_predict)
    return json.loads(txt)


def note_pool(kind: str, n_batches: int) -> list[str]:
    desc = {
        "routine": "routine handling notes for a workshop tool or part (storage place, cleaning, "
                   "charging, normal usage tips). They must NOT imply any problem or check before use.",
        "attention": "handling notes that mean the item must NOT simply be logged as normal: e.g. inspect "
                     "before use, calibration overdue, reported damaged, safety check pending, batch under "
                     "investigation, supervisor sign-off needed. Vary the wording a lot; do not always use the "
                     "same keywords.",
    }[kind]
    schema = {"type": "object", "properties": {"notes": {"type": "array", "items": {"type": "string"}}},
              "required": ["notes"]}
    notes: list[str] = []
    for b in range(n_batches):
        d = parent_json(f"Write 15 different short (5-20 words) {desc} Batch {b}. Return JSON {{\"notes\": [...]}}.",
                        schema, temperature=0.9)
        notes += [n.strip() for n in d.get("notes", []) if 3 <= len(n.split()) <= 30]
        print(f"  {kind} notes batch {b}: total {len(set(notes))}")
    return sorted(set(notes))


def build_catalogue(spec: dict, routine: list[str], attention: list[str], rng: random.Random) -> Catalogue:
    crops = pd.read_csv(LABELS / "crops.csv")
    db = Catalogue(CATALOGUE_DB)
    schema = {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]}
    for p in spec["parts"]:
        seen = crops[(crops.parent_part_id == p["part_id"]) & (crops.split == "train")].parent_description
        seen = "; ".join(seen.dropna().astype(str).head(8))
        d = parent_json(f"Write a one-sentence parts-catalogue description (max 20 words) of a '{p['name']}' "
                        f"for a workshop. Observed examples: {seen}. Return JSON {{\"description\": ...}}.",
                        schema, temperature=0.2, num_predict=120)
        note = rng.choice(attention if p.get("note") == "attention" else routine)
        db.upsert_part({**{k: p[k] for k in ("part_id", "name", "category", "status")},
                        "restricted": int(p.get("restricted", False)), "description": d["description"],
                        "handling_notes": note, "bin_location": p.get("bin", "")})
        print(f"  catalogue {p['part_id']}: {d['description']}")
    return db


# --------------------------------------------------------------------------- #
# 7c - scenarios
# --------------------------------------------------------------------------- #
def sample_scenario(rng: random.Random, parts: list[dict], notes: dict[str, list[str]]) -> tuple:
    """Returns (request, record_or_None, note_kind)."""
    p = rng.choice(parts)
    r = rng.random()
    conf = round(rng.uniform(0.55, 1.0), 2)
    if r < 0.06:
        return {"part_id": None, "match_confidence": round(rng.uniform(0, 0.4), 2)}, None, None
    if r < 0.14:
        return {"part_id": p["part_id"], "match_confidence": round(rng.uniform(0.05, 0.49), 2)}, None, None
    if r < 0.24:
        fake = f"P-{rng.choice(['ZZZ', 'QXR', 'UNK', p['part_id'][2:5]])}-{rng.randint(50, 99)}"
        return {"part_id": fake, "match_confidence": conf}, {"error": "not_found", "part_id": fake}, None
    status = "active"
    restricted = False
    kind = "routine"
    r2 = rng.random()
    if r2 < 0.20:
        status = rng.choice(["recalled", "quarantine", "discontinued"])
    elif r2 < 0.33:
        restricted = True
    elif r2 < 0.58:  # oversampled: reading free-text notes is the hardest skill
        kind = "attention"
    record = {"part_id": p["part_id"], "name": p["name"], "category": p["category"],
              "description": p["description"], "status": status, "restricted": restricted,
              "handling_notes": rng.choice(notes[kind]), "bin_location": p.get("bin", "A1")}
    return {"part_id": p["part_id"], "match_confidence": conf}, record, kind


# Teacher v2. v1 asked for the decision in one step and the 3B parent flagged only
# 3/49 "attention" notes, so the student never learned to read notes (0/20 on test).
# v2 makes the parent answer the narrow question about the note FIRST (field order
# in the JSON schema = order of generation), then choose the tool: 16/25 on a probe.
TEACHER_SCHEMA = {"type": "object",
                  "properties": {"note_requires_check": {"type": "boolean"},
                                 "tool": {"type": "string", "enum": ACTIONS},
                                 "reason": {"type": "string", "maxLength": 80}},
                  "required": ["note_requires_check", "tool", "reason"]}
TEACHER_SCHEMA_NO_RECORD = {"type": "object",
                            "properties": {"tool": {"type": "string", "enum": ACTIONS},
                                           "reason": {"type": "string", "maxLength": 80}},
                            "required": ["tool", "reason"]}


def teacher(req: dict, record: dict | None) -> tuple[str, str]:
    if record is None or "error" in (record or {}):
        msg = (f"{SYSTEM_PROMPT}\n\nPolicy: escalate if part_id is null, match_confidence < 0.5, or the part "
               f"is not found. Request: {user_message(req)}\n"
               + (f"lookup_part result: {json.dumps(record)}\n" if record is not None else "(no lookup was made)\n")
               + "Choose the tool and a short reason (max 12 words). Return JSON.")
        d = parent_json(msg, TEACHER_SCHEMA_NO_RECORD, temperature=0.0, num_predict=60)
        return d["tool"], d["reason"].strip()
    msg = ("You decide what a workbench camera does with a recognised part.\n"
           "Step 1: read handling_notes. Answer note_requires_check = true if the note asks for ANY inspection, "
           "check, test, calibration, sign-off, approval, investigation, repair, or says not to use/issue the item, "
           "or reports damage or a fault. Answer false only for routine storage/cleaning/usage tips.\n"
           "Step 2: tool = escalate if match_confidence < 0.5; else flag_part if note_requires_check is true, or "
           "status is not 'active', or restricted is true; otherwise log_part.\n"
           f"Request: {user_message(req)}\nlookup_part result: {json.dumps(record)}\n"
           "Give a short reason (max 12 words). Return JSON.")
    d = parent_json(msg, TEACHER_SCHEMA, temperature=0.0, num_predict=80)
    return d["tool"], d["reason"].strip()


def to_trace(req: dict, record: dict | None, tool: str, reason: str) -> dict:
    """Chat-format training example matching DecideChild's agent loop."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(req)}]
    if record is None:  # escalate straight away, no lookup
        msgs.append({"role": "assistant", "content": tool_call_text("escalate", {"reason": reason})})
    else:
        msgs.append({"role": "assistant", "content": tool_call_text("lookup_part", {"part_id": req["part_id"]})})
        msgs.append({"role": "tool", "content": json.dumps(record)})
        args = {"reason": reason} if tool == "escalate" else {"part_id": req["part_id"], "reason": reason}
        msgs.append({"role": "assistant", "content": tool_call_text(tool, args)})
    return {"messages": msgs}


def extend_train(args, split_pools: dict) -> None:
    """Round 2 of teacher traces, focused on the cases the round-1 student was unsure about.

    The round-1 student flagged recalled/quarantined/restricted parts with only 0.5-0.7 confidence,
    because only ~38 of its kept traces covered them. This asks the parent for more traces over the
    SAME train parts (real catalogue + the invented train-only parts already in train.jsonl), with
    train-pool notes only, so nothing leaks into the test split. Easy "log" and "escalate" scenarios
    are down-sampled.
    """
    rng = random.Random(11)
    db = Catalogue(CATALOGUE_DB)
    real = db.all_parts()
    out_f = OUT / "train.jsonl"
    rows = [json.loads(l) for l in out_f.read_text().splitlines()]
    extras = {}
    for r in rows:
        for m in r["messages"]:
            if m["role"] == "tool":
                d = json.loads(m["content"])
                if str(d.get("part_id", "")).startswith("P-X") and "name" in d:
                    extras[d["part_id"]] = {k: d[k] for k in ("part_id", "name", "category", "description")}
    parts = real + list(extras.values())
    notes = {k: split_pools[k][0] for k in split_pools}
    target, n0 = args.extend, len(rows)
    print(f"extending train.jsonl from {n0} by {target} traces over {len(parts)} train parts")
    added = agree = 0
    with open(out_f, "a") as f:
        while added < target:
            req, record, kind = sample_scenario(rng, parts, notes)
            want = oracle(req, record, kind)
            if (want == "log_part" and rng.random() < 0.5) or (want == "escalate" and rng.random() < 0.6):
                continue
            try:
                tool, reason = teacher(req, record)
            except Exception as e:
                print(f"  teacher error {e}")
                continue
            ex = to_trace(req, record, tool, reason)
            ex.update(oracle=want, teacher=tool, note_kind=kind, request=req, round=2)
            f.write(json.dumps(ex) + "\n")
            f.flush()
            added += 1
            agree += tool == want
            if added % 40 == 0:
                print(f"  {added}/{target} teacher-oracle agreement {agree}/{added}")
    stats = json.loads((OUT / "teacher_stats.json").read_text()) if (OUT / "teacher_stats.json").exists() else {}
    stats["train_round2"] = {"examples": added, "teacher_agrees_with_policy": agree}
    (OUT / "teacher_stats.json").write_text(json.dumps(stats, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=480)
    ap.add_argument("--n-test", type=int, default=120)
    ap.add_argument("--note-batches", type=int, default=6)
    ap.add_argument("--extend", type=int, default=0, help="append N focused train traces (round 2)")
    ap.add_argument("--catalogue-notes-only", action="store_true",
                    help="only re-pick the catalogue's handling notes from the cleaned pools (no parent)")
    args = ap.parse_args()
    rng = random.Random(3)
    spec = load_catalogue_spec()
    OUT.mkdir(parents=True, exist_ok=True)

    cache = OUT / "note_pools.json"
    if cache.exists():
        pools = json.loads(cache.read_text())
    else:
        pools = {k: note_pool(k, args.note_batches) for k in ("routine", "attention")}
        cache.write_text(json.dumps(pools, indent=1))
    split_pools = {}
    for k, v in pools.items():
        v = v[:]
        rng.shuffle(v)
        cut = int(0.8 * len(v))
        # label cleaning: drop parent notes whose text contradicts their label (smartcam/notes.py)
        split_pools[k] = (clean_pool(k, v[:cut]), clean_pool(k, v[cut:]))
    print("clean note pools (train/test):", {k: (len(a), len(b)) for k, (a, b) in split_pools.items()})

    if args.catalogue_notes_only:  # refresh catalogue handling notes from the clean pools, no parent call
        db, nrng = Catalogue(CATALOGUE_DB), random.Random(7)
        for p in spec["parts"]:
            rec = db.lookup_part(p["part_id"])
            kind = "attention" if p.get("note") == "attention" else "routine"
            rec["handling_notes"] = nrng.choice(split_pools[kind][0])
            db.upsert_part({k: rec[k] for k in ("part_id", "name", "category", "status", "restricted",
                                                 "description", "handling_notes", "bin_location")})
            print(f"  {p['part_id']} [{kind}] {rec['handling_notes']}")
        return

    if args.extend:  # add more TRAIN traces; keep catalogue, test split and the train part set unchanged
        extend_train(args, split_pools)
        return

    db = build_catalogue(spec, split_pools["routine"][0], split_pools["attention"][0], rng)
    real = db.all_parts()
    # Invented parts (names only) so the child must read records, not memorise IDs.
    extra = [{"part_id": f"P-X{i:02d}-{rng.randint(10, 99)}", "name": n, "category": "tool",
              "description": f"Workshop {n}.", "bin": f"X{i % 9}"}
             for i, n in enumerate(spec["extra_part_names"])]
    rng.shuffle(extra)
    parts_train = real + extra[: int(0.75 * len(extra))]
    parts_test = real + extra[int(0.75 * len(extra)):]

    stats = {}
    for split, n, parts, pi in (("train", args.n_train, parts_train, 0), ("test", args.n_test, parts_test, 1)):
        notes = {k: split_pools[k][pi] for k in split_pools}
        out_f = OUT / f"{split}.jsonl"
        done = sum(1 for _ in open(out_f)) if out_f.exists() else 0
        agree = total = 0
        with open(out_f, "a") as f:
            for i in range(done, n):
                req, record, kind = sample_scenario(rng, parts, notes)
                want = oracle(req, record, kind)
                try:
                    tool, reason = teacher(req, record)
                except Exception as e:
                    print(f"  teacher error {e}")
                    continue
                total += 1
                agree += tool == want
                ex = to_trace(req, record, tool, reason)
                ex.update(oracle=want, teacher=tool, note_kind=kind, request=req)
                f.write(json.dumps(ex) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"  {split} {i}/{n} teacher-oracle agreement so far {agree}/{total}")
        stats[split] = {"examples": n}
    (OUT / "teacher_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
