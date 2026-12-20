"""Child 3 - Decide: part ID -> log | flag | escalate, via tool calls on SQLite.

Model: SmolLM2-360M-Instruct (Apache-2.0, 362M params, 10.4x smaller than the
parent) + LoRA fine-tuned on
decision traces written by the parent, merged into the base weights.

The child runs a tiny agent loop (max 2 turns):
  turn 1: allowed tools {lookup_part, escalate}
  turn 2: allowed tools {log_part, flag_part, escalate}   (after seeing the DB record)
The orchestrator executes lookup_part against the local SQLite catalogue and
feeds the record back as a tool message.

Confidence is not a number the model *writes*: at each turn we score every
allowed tool name under the model (constrained decoding) and take the softmax
over the candidates' total log-probabilities. The chosen tool's probability is
the child's confidence; the orchestrator falls back to a human if it is low.
The JSON arguments are then generated greedily, and any malformed output is
treated as an escalation (fail closed).

A KV cache is kept across scoring, generation and turns so that each token of
the prompt is processed once (matters on CPU).
"""
from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Optional

import torch

from smartcam.config import DECIDE_DIR
from smartcam.schemas import Action, DecideRequest, DecideResponse, ModelInfo, ToolCall

SYSTEM_PROMPT = (
    "You are the decision module of an offline workbench camera. Tools:\n"
    "lookup_part(part_id): get the catalogue record.\n"
    "log_part(part_id, reason): record a normal part.\n"
    "flag_part(part_id, reason): the part needs attention (recalled, quarantine, discontinued, "
    "restricted, or its handling notes require a check before use).\n"
    "escalate(reason): send to a human (no part id, low match confidence, part not found, or unclear).\n"
    "Reply with exactly one JSON tool call per turn."
)
TURN_TOOLS = [["lookup_part", "escalate"], ["log_part", "flag_part", "escalate"]]
TOOL_PREFIX = '{"tool": "'
TOOL_SUFFIX = '", "arguments": {'


def user_message(req: DecideRequest | dict) -> str:
    d = req.model_dump() if hasattr(req, "model_dump") else req
    return json.dumps({"part_id": d["part_id"], "match_confidence": round(float(d["match_confidence"]), 2),
                       "station": d.get("station", "bench-1")})


def parse_tool_call(text: str) -> dict:
    """json.loads, plus one narrow repair: the 360M model sometimes stops one closing brace short
    (`..."reason": "x" }`). Missing trailing braces are added; anything else still raises, and the
    caller fails closed to escalate."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        missing = text.count("{") - text.count("}")
        if 0 < missing <= 2:
            return json.loads(text.rstrip() + "}" * missing)
        raise


def tool_call_text(tool: str, arguments: dict) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


def build_messages(user: str, turns: list[tuple[str, Optional[str]]]) -> list[dict]:
    """turns = [(assistant_json, tool_result_json_or_None), ...]"""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    for a, t in turns:
        msgs.append({"role": "assistant", "content": a})
        if t is not None:
            msgs.append({"role": "tool", "content": t})
    return msgs


class DecideChild:
    def __init__(self, model_dir: Path = DECIDE_DIR, device: str = "cpu", max_new_tokens: int = 64,
                 warmup: bool = True) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
        self.device, self.max_new = device, max_new_tokens
        self.eos = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}
        self.info = ModelInfo(name="smollm2-360m-decide-lora", version=Path(model_dir).name)
        if warmup:  # first call on a cold CPU process is several times slower; pay it at start-up,
            # not on the first real frame (in Docker it exceeded the 20 s child timeout)
            self.run(DecideRequest(frame_id="warmup", box_id=0, part_id="P-WARMUP", match_confidence=0.9),
                     lambda _pid: {"error": "not_found"})

    # ---- low-level helpers -------------------------------------------------
    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def _extend(self, state: dict, ids: list[int]) -> torch.Tensor:
        """Feed ids on top of the cached state; returns logits of the last position."""
        x = torch.tensor([ids], device=self.device)
        # transformers>=5.27 names the KV cache `cache` (`past_key_values` is deprecated, removed in 5.40)
        out = self.model(input_ids=x, cache=state["cache"], use_cache=True)
        state["cache"] = out.cache
        state["ids"] = state["ids"] + ids
        return out.logits[0]

    def _sync(self, state: dict, target: list[int]) -> torch.Tensor:
        """Bring the cache to `target` ids, reusing the common prefix."""
        n = 0
        while n < min(len(state["ids"]), len(target)) and state["ids"][n] == target[n]:
            n += 1
        if n == len(target):  # need at least one fresh token for logits
            n -= 1
        if n < len(state["ids"]):
            # transformers>=5: crop(-k) removes the last k tokens (crop(+n) is no longer accepted)
            state["cache"].crop(n - len(state["ids"]))
            state["ids"] = state["ids"][:n]
        logits = self._extend(state, target[n:])
        return logits

    @torch.inference_mode()
    def _score_tools(self, state: dict, prompt: str, tools: list[str]) -> tuple[dict[str, float], dict]:
        base = self._ids(prompt + TOOL_PREFIX)
        fulls = {t: self._ids(prompt + TOOL_PREFIX + t + TOOL_SUFFIX) for t in tools}
        # common token prefix of all candidate sequences
        common = min(len(base), *(len(f) for f in fulls.values()))
        for i in range(common):
            if len({f[i] for f in fulls.values()} | {base[i]}) != 1:
                common = i
                break
        logits = self._sync(state, base[:common])
        first = torch.log_softmax(logits[-1].float(), -1)
        logp = {}
        for t, f in fulls.items():
            rest = f[common:]
            # one forward pass per candidate (all its tokens at once) on a copy of the cache
            st = {"cache": copy.deepcopy(state["cache"]), "ids": list(state["ids"])}
            lp = first[rest[0]].item()
            if len(rest) > 1:
                lg = torch.log_softmax(self._extend(st, rest[:-1]).float(), -1)
                lp += sum(lg[i, tok].item() for i, tok in enumerate(rest[1:]))
            logp[t] = lp
        m = max(logp.values())
        z = sum(torch.exp(torch.tensor(v - m)).item() for v in logp.values())
        probs = {t: float(torch.exp(torch.tensor(v - m)).item() / z) for t, v in logp.items()}
        return probs, fulls

    @torch.inference_mode()
    def _generate_args(self, state: dict, ids: list[int]) -> str:
        logits = self._sync(state, ids)
        out: list[int] = []
        last = logits[-1]
        for _ in range(self.max_new):
            nxt = int(torch.argmax(last))
            if nxt in self.eos:
                break
            out.append(nxt)
            last = self._extend(state, [nxt])[-1]
        return str(self.tok.decode(out))

    # ---- public API ----------------------------------------------------------
    def run(self, req: DecideRequest, lookup: Callable[[Optional[str]], dict]) -> DecideResponse:
        t0 = time.perf_counter()
        user = user_message(req)
        from transformers import DynamicCache
        state = {"cache": DynamicCache(), "ids": []}
        turns: list[tuple[str, Optional[str]]] = []
        trace: list[ToolCall] = []
        probs: dict[str, float] = {}
        final_tool, args = "escalate", {"reason": "decide: no decision"}

        for turn_tools in TURN_TOOLS:
            prompt = str(self.tok.apply_chat_template(build_messages(user, turns), tokenize=False,
                                                      add_generation_prompt=True))
            probs, fulls = self._score_tools(state, prompt, turn_tools)
            tool = max(probs, key=lambda t: probs[t])
            rest = self._generate_args(state, fulls[tool])
            text = TOOL_PREFIX + tool + TOOL_SUFFIX + rest
            try:
                call = parse_tool_call(text)
                args = call["arguments"]
                if not isinstance(args, dict):
                    raise TypeError("arguments is not an object")
            except Exception:  # any malformed output fails closed to escalate
                tool, args = "escalate", {"reason": f"malformed tool call: {text[:80]}"}
                trace.append(ToolCall(tool=tool, arguments=args))
                final_tool = tool
                break
            trace.append(ToolCall(tool=tool, arguments=args))
            if tool == "lookup_part":
                record = lookup(args.get("part_id"))
                turns.append((tool_call_text(tool, args), json.dumps(record)))
                continue
            final_tool = tool
            break

        return DecideResponse(
            frame_id=req.frame_id, box_id=req.box_id, action=Action(final_tool),
            reason=str(args.get("reason", ""))[:200], confidence=round(probs.get(final_tool, 0.0), 4),
            action_probs={k: round(v, 4) for k, v in probs.items()}, trace=trace,
            latency_ms=(time.perf_counter() - t0) * 1000, model=self.info)
