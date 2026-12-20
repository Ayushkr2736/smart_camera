"""Step 8 - Fine-tune child 3 (Decide): SmolLM2-360M-Instruct + LoRA on parent traces.

* Training data: data/decide/train.jsonl from step 7, keeping only traces where
  the teacher agreed with the written policy (label cleaning).
* Loss only on assistant turns (the tool calls), not on system/user/tool text.
* LoRA r=16 on all attention + MLP projections; merged into the base weights
  afterwards so inference needs no PEFT and the artifact is a plain HF model.

Usage: python pipeline/08_train_decide.py [--epochs 3] [--device mps|cpu|cuda]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartcam.config import ARTIFACTS, DATA, DECIDE_BASE, DECIDE_DIR, REPORTS  # noqa: E402
from smartcam.notes import example_is_clean  # noqa: E402


def encode(tok, messages: list[dict], max_len: int = 640) -> dict:
    full = tok.apply_chat_template(messages, tokenize=False)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = tok.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        upto = tok.apply_chat_template(messages[:i + 1], tokenize=False)
        assert full.startswith(prefix) and upto.startswith(prefix)
        # include the <|im_end|> that closes the assistant turn
        spans.append((len(prefix), len(upto.rstrip("\n"))))
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_len)
    labels = [tid if any(s <= a and b <= e for s, e in spans) and b > a else -100
              for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"])]
    return {"input_ids": enc["input_ids"], "labels": labels}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation (effective batch = batch*accum)")
    # CPU by default: on an 8 GB Mac the MPS allocator grew past 6 GB with variable-length batches
    # and the run stalled in swap. CPU is steady at ~3 s/step. Use --device mps/cuda on bigger machines.
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in (DATA / "decide" / "train.jsonl").read_text().splitlines()]
    clean = [r for r in rows if example_is_clean(r)]  # note text agrees with its label (smartcam/notes.py)
    kept = [r for r in clean if r["teacher"] == r["oracle"]]
    print(f"{len(rows)} teacher traces, {len(rows) - len(clean)} dropped for contradictory notes, "
          f"{len(kept)} kept after policy check ({len(clean) - len(kept)} dropped)")

    tok = AutoTokenizer.from_pretrained(DECIDE_BASE)
    model = AutoModelForCausalLM.from_pretrained(DECIDE_BASE, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    # memory: on an 8 GB laptop batch 4 swapped (8 GB RSS, full-vocab logits); batch 1 x accumulation 4
    # gives the same effective batch at ~2 GB. (Gradient checkpointing stalled on MPS, so it is off.)
    model.to(args.device).train()

    data = [encode(tok, r["messages"]) for r in kept]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(data) / (args.batch * args.accum)) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    pad = tok.pad_token_id or tok.eos_token_id
    log, step, t0 = [], 0, time.time()
    for ep in range(args.epochs):
        random.shuffle(data)
        for i in range(0, len(data), args.batch):
            b = data[i:i + args.batch]
            L = max(len(x["input_ids"]) for x in b)
            ids = torch.tensor([x["input_ids"] + [pad] * (L - len(x["input_ids"])) for x in b])
            lab = torch.tensor([x["labels"] + [-100] * (L - len(x["labels"])) for x in b])
            att = torch.tensor([[1] * len(x["input_ids"]) + [0] * (L - len(x["input_ids"])) for x in b])
            out = model(input_ids=ids.to(args.device), attention_mask=att.to(args.device), labels=lab.to(args.device))
            (out.loss / args.accum).backward()
            micro = i // args.batch + 1
            if micro % args.accum and i + args.batch < len(data):
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            log.append({"step": step, "epoch": ep, "loss": round(out.loss.item(), 4)})
            if step % 10 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {out.loss.item():.4f} {time.time() - t0:.0f}s", flush=True)

    # merged weights stored as bf16 (724 MB instead of 1.45 GB); DecideChild upcasts to fp32 on load
    model = model.merge_and_unload().to("cpu").to(torch.bfloat16)
    DECIDE_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DECIDE_DIR, safe_serialization=True)
    tok.save_pretrained(DECIDE_DIR)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "decide_train_log.json").write_text(json.dumps(
        {"kept": len(kept), "dropped": len(rows) - len(kept), "dropped_noisy_notes": len(rows) - len(clean), "epochs": args.epochs,
         "minutes": round((time.time() - t0) / 60, 1), "log": log}))
    print(f"saved merged model to {DECIDE_DIR}")


if __name__ == "__main__":
    main()
