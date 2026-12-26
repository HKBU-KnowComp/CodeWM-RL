#!/usr/bin/env python3
"""Cross-domain factored Python world-model feasibility probe.

Tests whether a general, prelude-free Python representation (factored into
StateModel + OutcomeModel, fed a domain-agnostic state-diff summary) works
across 4 distinct domains (arcade physics, gathering/crafting, MiniGrid without
prelude, and BabyAI compositional instructions).

Supports:
  --backend teacher  (DeepSeek API, tracks cost in OUT/cost_ledger.json)
  --backend student  (local Qwen3.5-4B, with optional --thinking and --adapter)
  --backend fake     (CPU smoke test)
  --mode factored | monolithic

Examples:
  python3.11 scripts/general_py_probe.py --backend fake --out /tmp/gprobe_smoke
  python3.11 scripts/general_py_probe.py --backend teacher --mode factored --k 2 --out runs/v2/py_probe/teacher_factored
  sbatch -J dc-pyprobe scripts/slurm/gpu_py.sbatch scripts/general_py_probe.py \\
      --backend student --mode factored --thinking --k 4 --out runs/v2/py_probe/base4b_factored_think
"""

from __future__ import annotations

import argparse
import os
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import schema_code_wm_281 as schema  # noqa: E402
from codewm_rl.config import load_teacher_settings  # noqa: E402
from codewm_rl.cont_param_fit import CONT_FIT_VERSION, fit_state_constants  # noqa: E402
from codewm_rl.diff_summary import SUMMARY_VERSION, summarize_transitions  # noqa: E402
from codewm_rl.factored_py import (  # noqa: E402
    FACTORED_VERSION,
    combine_factored_code,
    eval_monolithic,
    eval_outcome_phase,
    eval_state_phase,
    extract_clean_python,
    strip_thinking,
)
from codewm_rl.gate import field_scales  # noqa: E402
from codewm_rl.llm import chat  # noqa: E402
from codewm_rl.probe_envs import BENCHMARKS, PROBE_ENVS, probe_buffers, probe_hard_gate, make_probe_env  # noqa: E402
from codewm_rl.wm_planner import (  # noqa: E402
    PLANNER_VERSIONS,
    detect_clock_keys,
    run_closed_loop_episode,
    select_effect_fit_code,
)

PROBE_VERSION = "general-py-probe-v1"
TOTAL_COST_CAP = 100.0
ENV_COST_CAP = 0.60

STATE_SYSTEM = (
    "You synthesize the state-transition dynamics of an unknown deterministic environment in Python.\n"
    "Write ONE Python class `StateModel` inside a single ```python code fence:\n"
    "  class StateModel:\n"
    "      def reset(self, state: dict) -> None:  # optional, called at episode start\n"
    "          ...\n"
    "      def predict_state(self, state: dict, action: int) -> dict:\n"
    "          # Return a NEW dict with the exact same keys/types as `state`.\n"
    "Rules:\n"
    "- Only `import math` is allowed (no other imports). Copy lists/dicts cleanly; do not mutate `state`.\n"
    "- Focus ONLY on exact next-state prediction (ignore reward and done for now).\n"
    "- Put no text after the closing ``` fence."
)

OUTCOME_SYSTEM = (
    "You synthesize the reward and termination rules of an unknown deterministic environment in Python.\n"
    "Write ONE Python class `OutcomeModel` inside a single ```python code fence:\n"
    "  class OutcomeModel:\n"
    "      def reset(self, state: dict) -> None:  # optional; use self.mem for cross-step memory\n"
    "          ...\n"
    "      def predict_outcome(self, state: dict, action: int, next_state: dict) -> tuple[float, bool]:\n"
    "          # Return (reward, done). You may update self.mem here.\n"
    "Rules:\n"
    "- Only `import math` is allowed (no other imports). Do not mutate `state` or `next_state`.\n"
    "- Read the spec, mission text (if any), and event rows carefully. Handle varying mission phrasings.\n"
    "- Put no text after the closing ``` fence."
)

MONO_SYSTEM = (
    "You synthesize the complete world model of an unknown deterministic environment in Python.\n"
    "Write ONE Python class `WorldModel` inside a single ```python code fence:\n"
    "  class WorldModel:\n"
    "      def reset(self, state: dict) -> None:  # optional; use self.mem for cross-step memory\n"
    "          ...\n"
    "      def step(self, state: dict, action: int) -> tuple[dict, float, bool]:\n"
    "          # Return (next_state, reward, done). next_state must be a NEW dict with exact keys/types.\n"
    "Rules:\n"
    "- Only `import math` is allowed (no other imports). Do not mutate `state`.\n"
    "- Put no text after the closing ``` fence."
)


LEDGER_ROOT = REPO / "runs"


def spent_all() -> float:
    return sum(
        schema._ledger_read(Path(p))
        for p in glob.glob(str(LEDGER_ROOT / "**" / "cost_ledger.json"), recursive=True)
    )


def _slug(spec: str) -> str:
    return spec.replace(":", "__").replace("/", "_")


def _fence_closed_after_think(raw_text: str, thinking: bool) -> bool:
    s = raw_text or ""
    if thinking:
        if "</think>" not in s:
            return False
        s = s.split("</think>", 1)[1]
    s = s.rstrip()
    return s.endswith("```") and s.count("```") >= 2


def generate_student(
    tok, model, msgs: list[dict], max_new: int, temperature: float, thinking: bool, think_budget: int = 0
) -> tuple[str, dict]:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    from codewm_rl.student_load import assert_text_decode

    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    sampling = (
        {"do_sample": True, "temperature": temperature, "top_p": 0.95}
        if temperature > 0
        else {"do_sample": False}
    )
    stop_ids = {tok.eos_token_id, tok.pad_token_id}
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        stop_ids.add(gen_eos)
    elif gen_eos is not None:
        stop_ids.update(int(x) for x in gen_eos)

    if thinking and think_budget > 0:
        # Stage 1: bounded thinking up to `think_budget` tokens, stopping at </think>
        inp1 = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
        plen1 = int(inp1["input_ids"].shape[1])
        end_think_id = tok.convert_tokens_to_ids("</think>")

        class _ThinkStop(StoppingCriteria):
            def __call__(self, input_ids, scores=None, **kwargs):
                flags = []
                for row in input_ids:
                    gen = row[plen1:]
                    if end_think_id is not None and end_think_id >= 0 and int(gen.shape[0]) > 0:
                        if int(gen[-1].item()) == int(end_think_id):
                            flags.append(True)
                            continue
                    raw = tok.decode(gen.tolist(), skip_special_tokens=False)
                    flags.append("</think>" in raw)
                return torch.tensor(flags, dtype=torch.bool, device=input_ids.device)

        with torch.no_grad():
            out1 = model.generate(
                **inp1,
                max_new_tokens=think_budget,
                pad_token_id=tok.eos_token_id,
                stopping_criteria=StoppingCriteriaList([_ThinkStop()]),
                **sampling,
            )
        t_ids = [int(x) for x in out1[0][plen1:].tolist() if int(x) not in stop_ids]
        think_text = tok.decode(t_ids, skip_special_tokens=False)
        for sp in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"):
            think_text = think_text.replace(sp, "")
        if "</think>" in think_text:
            think_text = think_text.split("</think>", 1)[0] + "</think>\n\n"
        else:
            think_text = think_text.rstrip() + "\n</think>\n\n"

        # Stage 2: generate Python code after </think>
        prompt2 = prompt + think_text
        inp2 = tok(prompt2, add_special_tokens=False, return_tensors="pt").to(model.device)
        plen2 = int(inp2["input_ids"].shape[1])

        class _CodeFenceStop(StoppingCriteria):
            def __call__(self, input_ids, scores=None, **kwargs):
                flags = []
                for row in input_ids:
                    gen = row[plen2:]
                    if int(gen.shape[0]) < 8:
                        flags.append(False)
                        continue
                    raw = tok.decode(gen.tolist(), skip_special_tokens=False)
                    flags.append(_fence_closed_after_think(raw, thinking=False))
                return torch.tensor(flags, dtype=torch.bool, device=input_ids.device)

        with torch.no_grad():
            out2 = model.generate(
                **inp2,
                max_new_tokens=max_new,
                pad_token_id=tok.eos_token_id,
                stopping_criteria=StoppingCriteriaList([_CodeFenceStop()]),
                **sampling,
            )
        c_ids_all = out2[0][plen2:].tolist()
        n_code = 0
        c_ids: list[int] = []
        for tid in c_ids_all:
            n_code += 1
            if int(tid) in stop_ids:
                break
            c_ids.append(int(tid))
        code_text = tok.decode(c_ids, skip_special_tokens=False)
        for sp in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"):
            code_text = code_text.replace(sp, "")
        raw_text = think_text + code_text
        assert_text_decode(code_text or raw_text)
        truncated = (n_code >= max_new) and not _fence_closed_after_think(code_text, thinking=False)
        meta = {
            "prompt_tokens": plen1,
            "think_tokens": len(t_ids),
            "n_new": len(t_ids) + n_code,
            "truncated": bool(truncated),
            "think_chars": len(think_text),
            "code_chars": len(code_text),
        }
        return raw_text, meta

    inp = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    plen = int(inp["input_ids"].shape[1])

    class _PyFenceStop(StoppingCriteria):
        def __call__(self, input_ids, scores=None, **kwargs):
            flags = []
            for row in input_ids:
                gen = row[plen:]
                if int(gen.shape[0]) < 8:
                    flags.append(False)
                    continue
                raw = tok.decode(gen.tolist(), skip_special_tokens=False)
                flags.append(_fence_closed_after_think(raw, thinking))
            return torch.tensor(flags, dtype=torch.bool, device=input_ids.device)

    with torch.no_grad():
        out = model.generate(
            **inp,
            max_new_tokens=max_new,
            pad_token_id=tok.eos_token_id,
            stopping_criteria=StoppingCriteriaList([_PyFenceStop()]),
            **sampling,
        )
    new_ids = out[0][plen:].tolist()
    n_new = 0
    trimmed: list[int] = []
    for tid in new_ids:
        n_new += 1
        if int(tid) in stop_ids:
            break
        trimmed.append(int(tid))
    raw_text = tok.decode(trimmed, skip_special_tokens=False)
    for sp in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"):
        raw_text = raw_text.replace(sp, "")
    clean = strip_thinking(raw_text)
    assert_text_decode(clean or raw_text)
    think_chars = len(raw_text) - len(clean)
    truncated = (n_new >= max_new) and not _fence_closed_after_think(raw_text, thinking)
    meta = {
        "prompt_tokens": plen,
        "n_new": n_new,
        "truncated": bool(truncated),
        "think_chars": max(0, think_chars),
        "code_chars": len(clean),
    }
    return raw_text, meta


def generate_teacher(msgs: list[dict], settings, args) -> tuple[str, dict]:
    resp = chat(
        msgs,
        settings=settings,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        thinking={"type": "enabled"},
        reasoning_effort=args.effort,
    )
    text = resp.choices[0].message.content or ""
    usage = schema._usage(resp)
    if "class " not in text or getattr(resp.choices[0], "finish_reason", None) == "length":
        resp2 = chat(
            msgs + [{"role": "user", "content": "Reply now with only the complete Python class in one ```python fence."}],
            settings=settings,
            temperature=args.temperature,
            max_tokens=4096,
            thinking={"type": "disabled"},
            reasoning_effort="disabled",
        )
        text = resp2.choices[0].message.content or ""
        usage = schema._add_usage(usage, schema._usage(resp2))
        usage["retry"] = 1.0
    return text, usage


def _fake_reply(phase: str) -> tuple[str, dict]:
    if phase == "state":
        txt = "```python\nclass StateModel:\n    def predict_state(self, state, action):\n        return dict(state)\n```"
    elif phase == "outcome":
        txt = "```python\nclass OutcomeModel:\n    def predict_outcome(self, state, action, next_state):\n        return 0.0, False\n```"
    else:
        txt = "```python\nclass WorldModel:\n    def step(self, state, action):\n        return dict(state), 0.0, False\n```"
    return txt, {"cost_usd": 0.0, "n_new": 20, "truncated": False}


def _call_model(phase: str, msgs: list[dict], args, state_ctx: dict) -> tuple[str, dict]:
    if args.backend == "fake":
        return _fake_reply(phase)
    if args.backend == "teacher":
        return generate_teacher(msgs, state_ctx["settings"], args)
    if state_ctx.get("outcome_adapter"):
        target = state_ctx["outcome_adapter"] if phase == "outcome" else state_ctx.get("state_adapter")
        model = state_ctx["model"]
        if target is None:
            model.disable_adapter_layers()
        else:
            model.enable_adapter_layers()
            model.set_adapter(target)
    return generate_student(
        state_ctx["tok"],
        state_ctx["model"],
        msgs,
        args.max_new,
        args.temperature,
        args.thinking,
        args.think_budget,
    )


def _build_phase_a_prompt(summary: str, last_code: str | None, last_fb: str | None) -> str:
    parts = [summary]
    if last_code is not None and last_fb is not None:
        parts.append("Your last StateModel:\n```python\n" + last_code + "\n```")
        parts.append("Verifier report on ALL T_fit rows:\n" + last_fb)
        parts.append("Fix the bugs in StateModel. Reply with the complete corrected `StateModel` in one ```python fence.")
    else:
        parts.append("Write `StateModel` implementing `predict_state(self, state, action)` (and optional `reset(self, state)`).")
    return "\n\n".join(parts)


def _build_phase_b_prompt(
    summary: str,
    locked_state_code: str,
    state_match: float,
    last_code: str | None,
    last_fb: str | None,
) -> str:
    parts = [
        summary,
        f"Phase A `StateModel` is LOCKED (T_fit next_state exact match = {state_match:.3f}). "
        "Now write ONLY `OutcomeModel` implementing `reset(self, state)` (if memory is needed) and "
        "`predict_outcome(self, state, action, next_state) -> (reward, done)`.",
    ]
    if last_code is not None and last_fb is not None:
        parts.append("Your last OutcomeModel:\n```python\n" + last_code + "\n```")
        parts.append("Verifier report on ALL T_fit rows:\n" + last_fb)
        parts.append("Fix the bugs in OutcomeModel. Reply with the complete corrected `OutcomeModel` in one ```python fence.")
    else:
        parts.append("Write `OutcomeModel` in one ```python fence.")
    return "\n\n".join(parts)


def _build_mono_prompt(summary: str, last_code: str | None, last_fb: str | None) -> str:
    parts = [summary]
    if last_code is not None and last_fb is not None:
        parts.append("Your last WorldModel:\n```python\n" + last_code + "\n```")
        parts.append("Verifier report on ALL T_fit rows:\n" + last_fb)
        parts.append("Fix the bugs in WorldModel. Reply with the complete corrected `WorldModel` in one ```python fence.")
    else:
        parts.append("Write `WorldModel` implementing `step(self, state, action) -> (next_state, reward, done)` (and optional `reset`).")
    return "\n\n".join(parts)


def _state_phase(
    spec: str,
    sample: int,
    args,
    state_ctx: dict,
    out: dict,
    over_budget: Callable[[], bool],
    charge: Callable[[dict, str], bool],
    summary: str,
    fit: list[dict],
    kind: str,
    scales: dict | None,
    turns: range,
    init: tuple[str, str] | None = None,
    best_state: tuple[float, int, str, dict] | None = None,
) -> tuple[list[dict], tuple[float, int, str, dict] | None]:
    """StateModel turns over `turns`; `init` = (last_code, last_feedback) continues a repair chain."""
    state_turns: list[dict] = []
    last_code, last_fb = init if init is not None else (None, None)
    for turn in turns:
        if over_budget():
            break
        t0 = time.time()
        msgs = [
            {"role": "system", "content": STATE_SYSTEM},
            {"role": "user", "content": _build_phase_a_prompt(summary, last_code, last_fb)},
        ]
        try:
            raw, meta = _call_model("state", msgs, args, state_ctx)
        except Exception as exc:
            state_turns.append({"turn": turn, "error": str(exc)[:300]})
            break
        charge(meta, f"A{turn}")
        code = extract_clean_python(raw)
        fit_info = None
        if kind == "cont" and args.cont_param_fit and code:
            code, fit_info = fit_state_constants(code, fit, scales=scales)
        res = eval_state_phase(code, fit, kind, scales=scales)
        rec = {
            "turn": turn,
            "compile_ok": res["compile_ok"],
            "next_match": res["next_match"],
            "field_match": res["field_match"],
            "feedback": res["feedback"][:2400],
            "code": code[:8000],
            "meta": meta,
            "seconds": round(time.time() - t0, 1),
        }
        if fit_info is not None:
            rec["cont_fit"] = fit_info
        state_turns.append(rec)
        fit_tag = " fit=True" if (fit_info and fit_info.get("fitted")) else ""
        print(
            f"[{spec}#{sample}] A{turn} compile={res['compile_ok']} state={res['next_match']:.3f}{fit_tag} "
            f"sec={rec['seconds']}s",
            flush=True,
        )
        if res["compile_ok"] and (best_state is None or res["next_match"] > best_state[0]):
            best_state = (res["next_match"], turn, code, res["field_match"])
        if res["compile_ok"] and res["next_match"] >= 1.0:
            break
        last_code, last_fb = code, res["feedback"]
    return state_turns, best_state


def _reused_state(
    src_dir: Path, spec: str, sample: int, fit: list[dict], kind: str, scales: dict | None
) -> tuple[list[dict], tuple[float, int, str, dict] | None]:
    """StateModel turns of the same (env, sample) from an earlier probe, re-scored on this `fit`."""
    rec = json.loads((src_dir / "envs" / f"{_slug(spec)}__s{sample}.json").read_text())
    state_turns = list(rec.get("state_turns") or [])
    best_state: tuple[float, int, str, dict] | None = None
    for t in state_turns:
        code = t.get("code")
        if not t.get("compile_ok") or not code:
            continue
        res = eval_state_phase(code, fit, kind, scales=scales)
        if res["compile_ok"] and (best_state is None or res["next_match"] > best_state[0]):
            best_state = (res["next_match"], int(t["turn"]), code, res["field_match"])
    return state_turns, best_state


def _outcome_phase(
    spec: str,
    sample: int,
    args,
    state_ctx: dict,
    out: dict,
    over_budget: Callable[[], bool],
    charge: Callable[[dict, str], bool],
    summary: str,
    fit: list[dict],
    kind: str,
    scales: dict | None,
    best_state: tuple[float, int, str, dict],
    turns: range,
    init: tuple[str, str] | None = None,
    best_outcome: tuple[float, float, int, str, str] | None = None,
) -> tuple[list[dict], tuple[float, float, int, str, str] | None]:
    """OutcomeModel turns against the locked `best_state`; returns (turns, (e2e, outcome, turn, combined, code))."""
    outcome_turns: list[dict] = []
    last_code, last_fb = init if init is not None else (None, None)
    for turn in turns:
        if over_budget():
            break
        t0 = time.time()
        msgs = [
            {"role": "system", "content": OUTCOME_SYSTEM},
            {"role": "user", "content": _build_phase_b_prompt(summary, best_state[2], best_state[0], last_code, last_fb)},
        ]
        try:
            raw, meta = _call_model("outcome", msgs, args, state_ctx)
        except Exception as exc:
            outcome_turns.append({"turn": turn, "error": str(exc)[:300]})
            break
        charge(meta, f"B{turn}")
        code = extract_clean_python(raw)
        res = eval_outcome_phase(best_state[2], code, fit, kind, scales=scales)
        rec = {
            "turn": turn,
            "compile_ok": res["compile_ok"],
            "oracle_outcome_match": res["oracle_outcome_match"],
            "oracle_reward_match": res["oracle_reward_match"],
            "oracle_done_match": res["oracle_done_match"],
            "e2e_all_match": res["e2e_all_match"],
            "feedback": res["feedback"][:2400],
            "code": code[:8000],
            "meta": meta,
            "seconds": round(time.time() - t0, 1),
        }
        outcome_turns.append(rec)
        print(
            f"[{spec}#{sample}] B{turn} compile={res['compile_ok']} "
            f"out={res['oracle_outcome_match']:.3f} e2e={res['e2e_all_match']:.3f} sec={rec['seconds']}s",
            flush=True,
        )
        if res["compile_ok"] and res["combined_code"]:
            key = (res["e2e_all_match"], res["oracle_outcome_match"])
            if best_outcome is None or key > (best_outcome[0], best_outcome[1]):
                best_outcome = (res["e2e_all_match"], res["oracle_outcome_match"], turn, res["combined_code"], code)
        if res["compile_ok"] and (res["e2e_all_match"] >= 1.0 or (best_state[0] < 1.0 and res["oracle_outcome_match"] >= 1.0)):
            break
        last_code, last_fb = code, res["feedback"]
    return outcome_turns, best_outcome


def _phase_fits(spec: str, env: dict, fit: list[dict], kind: str, args) -> dict[str, tuple]:
    """(fit, scales, summary) for each phase; `--fit-override` swaps in another log for the chosen phases."""
    plain = (fit, field_scales(fit) if kind == "cont" else None, summarize_transitions(env, fit))
    if not args.fit_override:
        return {"state": plain, "outcome": plain}
    alt = json.loads((Path(args.fit_override) / f"{_slug(spec)}.json").read_text())
    swapped = (alt, field_scales(alt) if kind == "cont" else None, summarize_transitions(env, alt))
    return {
        "state": swapped if args.fit_override_phase in ("state", "both") else plain,
        "outcome": swapped if args.fit_override_phase in ("outcome", "both") else plain,
    }


def run_one(spec: str, sample: int, args, state_ctx: dict, ledger: Path) -> dict[str, Any]:
    env, kind, fit, fresh, fit_seeds, fresh_seeds = probe_buffers(spec, args.episodes, args.steps)
    phase_fit = _phase_fits(spec, env, fit, kind, args)
    fit, scales, summary = phase_fit["state"]
    out: dict[str, Any] = {
        "spec": spec,
        "sample": sample,
        "kind": kind,
        "mode": args.mode,
        "backend": args.backend,
        "thinking": bool(args.thinking) if args.backend == "student" else True,
        "think_budget": int(args.think_budget),
        "fit_rows": len(fit),
        "fresh_rows": len(fresh),
        "summary_chars": len(summary),
        "cost_usd": 0.0,
    }
    cost = 0.0

    def _charge(meta: dict, tag: str) -> bool:
        nonlocal cost
        usd = float(meta.get("cost_usd") or 0.0)
        if usd > 0:
            cost += usd
            schema._ledger_add(usd, f"{spec}#{sample}:{tag}", ledger)
        if args.backend == "teacher" and (spent_all() >= TOTAL_COST_CAP or cost >= ENV_COST_CAP):
            out["stopped"] = f"budget: all={spent_all():.4f} env={cost:.4f}"
            return False
        return True

    def _over_budget() -> bool:
        if args.backend == "teacher" and (spent_all() >= TOTAL_COST_CAP or cost >= ENV_COST_CAP):
            out["stopped"] = f"budget: all={spent_all():.4f} env={cost:.4f}"
            return True
        return False

    if args.mode == "factored":
        if args.reuse_state:
            state_turns, best_state = _reused_state(Path(args.reuse_state), spec, sample, fit, kind, scales)
            out["reused_state_from"] = str(args.reuse_state)
        else:
            state_turns, best_state = _state_phase(
                spec, sample, args, state_ctx, out, _over_budget, _charge, summary, fit, kind, scales, range(args.state_turns)
            )
        out["state_turns"] = state_turns
        out["best_state_fit"] = best_state[0] if best_state else 0.0
        out["best_state_field_match"] = best_state[3] if best_state else {}

        outcome_turns: list[dict] = []
        best_outcome = None
        if best_state is not None:
            o_fit, o_scales, o_summary = phase_fit["outcome"]
            outcome_turns, best_outcome = _outcome_phase(
                spec, sample, args, state_ctx, out, _over_budget, _charge, o_summary, o_fit, kind, o_scales,
                best_state, range(args.outcome_turns),
            )
        out["outcome_turns"] = outcome_turns
        out["cost_usd"] = round(cost, 6)
        if best_outcome is None:
            out["final"] = None
            return out
        gate_res = probe_hard_gate(spec, best_outcome[3], kind, fresh, args.steps, scales=scales)
        out["final"] = {
            "fit_state_match": best_state[0],
            "fit_oracle_outcome_match": best_outcome[1],
            "fit_all_match": best_outcome[0],
            "state_turn": best_state[1],
            "outcome_turn": best_outcome[2],
            **gate_res,
        }
        return out

    # Monolithic mode
    mono_turns: list[dict] = []
    last_code, last_fb = None, None
    best_mono: tuple[float, float, int, str, dict] | None = None
    for turn in range(args.turns):
        if args.backend == "teacher" and (spent_all() >= TOTAL_COST_CAP or cost >= ENV_COST_CAP):
            out["stopped"] = f"budget: all={spent_all():.4f} env={cost:.4f}"
            break
        t0 = time.time()
        msgs = [
            {"role": "system", "content": MONO_SYSTEM},
            {"role": "user", "content": _build_mono_prompt(summary, last_code, last_fb)},
        ]
        try:
            raw, meta = _call_model("mono", msgs, args, state_ctx)
        except Exception as exc:
            mono_turns.append({"turn": turn, "error": str(exc)[:300]})
            break
        _charge(meta, f"M{turn}")
        res = eval_monolithic(raw, fit, kind, scales=scales)
        fit_info = None
        if kind == "cont" and args.cont_param_fit and res["compile_ok"]:
            # Fitting targets next_state only, so keep it only if reward/done accuracy survives.
            fitted, fit_info = fit_state_constants(res["clean_code"], fit, scales=scales)
            if fit_info.get("fitted"):
                fres = eval_monolithic(fitted, fit, kind, scales=scales)
                if fres["compile_ok"] and fres["all_match"] >= res["all_match"]:
                    res = fres
                else:
                    fit_info["fitted"] = False
        code = res["clean_code"]
        rec = {
            "turn": turn,
            "compile_ok": res["compile_ok"],
            "next_match": res["next_match"],
            "reward_match": res["reward_match"],
            "done_match": res["done_match"],
            "all_match": res["all_match"],
            "field_match": res.get("field_match", {}),
            "feedback": res["feedback"][:2400],
            "code": code[:8000],
            "meta": meta,
            "seconds": round(time.time() - t0, 1),
        }
        if fit_info is not None:
            rec["cont_fit"] = fit_info
        mono_turns.append(rec)
        print(
            f"[{spec}#{sample}] M{turn} compile={res['compile_ok']} state={res['next_match']:.3f} "
            f"all={res['all_match']:.3f} sec={rec['seconds']}s",
            flush=True,
        )
        if res["compile_ok"] and (best_mono is None or res["all_match"] > best_mono[0]):
            best_mono = (res["all_match"], res["next_match"], turn, code, res.get("field_match", {}))
        if res["compile_ok"] and res["all_match"] >= 1.0:
            break
        last_code, last_fb = code, res["feedback"]

    out["turns"] = mono_turns
    out["best_state_fit"] = best_mono[1] if best_mono else 0.0
    out["best_state_field_match"] = best_mono[4] if best_mono else {}
    out["cost_usd"] = round(cost, 6)
    if best_mono is None:
        out["final"] = None
        return out
    gate_res = probe_hard_gate(spec, best_mono[3], kind, fresh, args.steps, scales=scales)
    out["final"] = {
        "fit_state_match": best_mono[1],
        "fit_all_match": best_mono[0],
        "turn": best_mono[2],
        **gate_res,
    }
    return out


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


def run_env_active(spec: str, args, state_ctx: dict, ledger: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Active exploration at a matched budget of environment episodes and model calls.

    The last `--active-episodes` fit seeds are withheld from the exploration buffer. All k samples
    run the first half of their StateModel/OutcomeModel turns on the remaining episodes; the usual
    `T_fit` selector then picks one model, which plans in the real environment on the withheld
    seeds. Those transitions join `T_fit`, and every sample spends its remaining turns repairing
    against the augmented buffer, which is saved for control-time selection.
    """
    env, kind, fit_all, fresh, fit_seeds, _ = probe_buffers(spec, args.episodes, args.steps)
    act_seeds = [int(x) for x in fit_seeds[-args.active_episodes :]]
    fit = [r for r in fit_all if int(r.get("seed", -1)) not in act_seeds]
    scales = field_scales(fit) if kind == "cont" else None
    summary = summarize_transitions(env, fit)
    s_half = max(1, args.state_turns // 2)
    o_half = max(1, args.outcome_turns // 2)

    samples: list[dict[str, Any]] = []
    for sample in range(args.k):
        out: dict[str, Any] = {
            "spec": spec,
            "sample": sample,
            "kind": kind,
            "mode": "factored",
            "backend": args.backend,
            "thinking": bool(args.thinking) if args.backend == "student" else True,
            "think_budget": int(args.think_budget),
            "fresh_rows": len(fresh),
            "cost_usd": 0.0,
        }
        ctx = {"out": out, "cost": 0.0}

        def _charge(meta: dict, tag: str, ctx=ctx, sample=sample) -> bool:
            usd = float(meta.get("cost_usd") or 0.0)
            if usd > 0:
                ctx["cost"] += usd
                schema._ledger_add(usd, f"{spec}#{sample}:{tag}", ledger)
            return True

        def _over_budget(ctx=ctx) -> bool:
            if args.backend == "teacher" and (spent_all() >= TOTAL_COST_CAP or ctx["cost"] >= ENV_COST_CAP):
                ctx["out"]["stopped"] = f"budget: all={spent_all():.4f} env={ctx['cost']:.4f}"
                return True
            return False

        st, best_s = _state_phase(
            spec, sample, args, state_ctx, out, _over_budget, _charge, summary, fit, kind, scales, range(s_half)
        )
        ot, best_o = [], None
        if best_s is not None:
            ot, best_o = _outcome_phase(
                spec, sample, args, state_ctx, out, _over_budget, _charge, summary, fit, kind, scales, best_s, range(o_half)
            )
        out["state_turns"], out["outcome_turns"] = st, ot
        samples.append({"out": out, "ctx": ctx, "charge": _charge, "over": _over_budget})

    stage1 = out_dir / "_stage1" / _slug(spec)
    (stage1 / "envs").mkdir(parents=True, exist_ok=True)
    for i, smp in enumerate(samples):
        (stage1 / "envs" / f"{_slug(spec)}__s{i}.json").write_text(json.dumps(smp["out"], indent=2) + "\n")
    cand = select_effect_fit_code(stage1, spec, fit, kind=kind, scales=scales, mdl=True, optimism=True, outcome_precision=True)

    clock_keys = detect_clock_keys(fit) if kind == "disc" else frozenset()
    recorded: list[dict] = []
    episodes = []
    for i, sd in enumerate(act_seeds):
        episodes.append(
            run_closed_loop_episode(
                env,
                sd,
                kind,
                policy="wm" if cand is not None else "random",
                wm_code=cand["code"] if cand is not None else None,
                clock_keys=clock_keys,
                scales=scales,
                max_steps=args.steps,
                rng_seed=3000 + i,
                planner=args.active_planner,
                record=recorded,
                explore_eps=args.active_eps,
            )
        )
    fit_aug = fit + _jsonable(recorded)
    (out_dir / "fit").mkdir(parents=True, exist_ok=True)
    (out_dir / "fit" / f"{_slug(spec)}.json").write_text(json.dumps(fit_aug) + "\n")
    active_info = {
        "seeds": act_seeds,
        "rows": len(recorded),
        "planner": args.active_planner,
        "explore_eps": args.active_eps,
        "model_source": cand["source_file"] if cand is not None else None,
        "returns": [e["return"] for e in episodes],
        "divergences": [e["divergences"] for e in episodes],
    }
    print(f"[{spec}] active: {active_info['rows']} rows, divergences={active_info['divergences']}", flush=True)

    scales_aug = field_scales(fit_aug) if kind == "cont" else None
    summary_aug = summarize_transitions(env, fit_aug)
    recs = []
    for i, smp in enumerate(samples):
        out, ctx = smp["out"], smp["ctx"]
        best_s = None
        for t in out["state_turns"]:
            if not t.get("compile_ok"):
                continue
            res = eval_state_phase(t["code"], fit_aug, kind, scales=scales_aug)
            if res["compile_ok"] and (best_s is None or res["next_match"] > best_s[0]):
                best_s = (res["next_match"], t["turn"], t["code"], res["field_match"], res["feedback"])
        if best_s is not None and best_s[0] < 1.0:
            st2, nb = _state_phase(
                spec, i, args, state_ctx, out, smp["over"], smp["charge"], summary_aug, fit_aug, kind, scales_aug,
                range(s_half, args.state_turns), init=(best_s[2], best_s[4]), best_state=best_s[:4],
            )
            out["state_turns"] += st2
            best_s = nb
        elif best_s is not None:
            best_s = best_s[:4]
        best_o = None
        if best_s is not None:
            last = None
            for t in out["outcome_turns"]:
                if not t.get("compile_ok"):
                    continue
                res = eval_outcome_phase(best_s[2], t["code"], fit_aug, kind, scales=scales_aug)
                if res["compile_ok"] and res["combined_code"]:
                    key = (res["e2e_all_match"], res["oracle_outcome_match"])
                    if best_o is None or key > (best_o[0], best_o[1]):
                        best_o = (res["e2e_all_match"], res["oracle_outcome_match"], t["turn"], res["combined_code"], t["code"])
                        last = (t["code"], res["feedback"])
            done = best_o is not None and (best_o[0] >= 1.0 or (best_s[0] < 1.0 and best_o[1] >= 1.0))
            if not done:
                ot2, best_o = _outcome_phase(
                    spec, i, args, state_ctx, out, smp["over"], smp["charge"], summary_aug, fit_aug, kind, scales_aug,
                    best_s, range(o_half, args.outcome_turns), init=last, best_outcome=best_o,
                )
                out["outcome_turns"] += ot2
        out["active"] = active_info
        out["fit_rows"] = len(fit_aug)
        out["summary_chars"] = len(summary_aug)
        out["best_state_fit"] = best_s[0] if best_s else 0.0
        out["best_state_field_match"] = best_s[3] if best_s else {}
        out["cost_usd"] = round(ctx["cost"], 6)
        if best_o is None:
            out["final"] = None
        else:
            gate_res = probe_hard_gate(spec, best_o[3], kind, fresh, args.steps, scales=scales_aug)
            out["final"] = {
                "fit_state_match": best_s[0],
                "fit_oracle_outcome_match": best_o[1],
                "fit_all_match": best_o[0],
                "state_turn": best_s[1],
                "outcome_turn": best_o[2],
                **gate_res,
            }
        recs.append(out)
    return recs


def write_report(out_dir: Path) -> str:
    cfg = json.loads((out_dir / "config.json").read_text()) if (out_dir / "config.json").exists() else {}
    by_env: dict[str, list[dict]] = {}
    for p in sorted((out_dir / "envs").glob("*.json")):
        d = json.loads(p.read_text())
        by_env.setdefault(d["spec"], []).append(d)

    lines = [
        f"# General Python World-Model Probe ({cfg.get('backend', '?')} / {cfg.get('mode', '?')}, thinking={cfg.get('thinking', '?')})",
        "",
        f"episodes={cfg.get('episodes', 8)}, k={cfg.get('k', '?')}, summary={SUMMARY_VERSION}, factored={FACTORED_VERSION}.",
        "",
        "| env | samples | best fit state | mean state field acc | best fit outcome | best fit all | fresh pass | hard pass | best hard all |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    env_pass = samp_pass = samp_tot = 0
    total_cost = 0.0
    for spec in sorted(by_env):
        rows = by_env[spec]
        samp_tot += len(rows)
        total_cost += sum(float(r.get("cost_usd") or 0.0) for r in rows)
        best_st = max((float(r.get("best_state_fit") or 0.0) for r in rows), default=0.0)
        # Mean per-field accuracy of the best state model across samples
        best_facc = 0.0
        for r in rows:
            fm = r.get("best_state_field_match") or {}
            if fm:
                best_facc = max(best_facc, sum(fm.values()) / len(fm))
        best_out = max(
            (
                float((r.get("final") or {}).get("fit_oracle_outcome_match", (r.get("final") or {}).get("fit_all_match", 0.0)))
                for r in rows
            ),
            default=0.0,
        )
        best_all = max((float((r.get("final") or {}).get("fit_all_match") or 0.0) for r in rows), default=0.0)
        f_pass = sum(1 for r in rows if (r.get("final") or {}).get("fresh_cert"))
        h_pass = sum(1 for r in rows if (r.get("final") or {}).get("hard_cert"))
        best_h = max((float((r.get("final") or {}).get("hard_all_match") or 0.0) for r in rows), default=0.0)
        env_pass += int(h_pass > 0)
        samp_pass += h_pass
        lines.append(
            f"| {spec} | {len(rows)} | {best_st:.3f} | {best_facc:.3f} | {best_out:.3f} | {best_all:.3f} "
            f"| {f_pass} | {h_pass} | {best_h:.3f} |"
        )
    lines.append("")
    lines.append(
        f"Hard-gate envs passed: {env_pass}/{len(by_env)}; samples passed: {samp_pass}/{samp_tot}; cost=${total_cost:.4f}"
    )
    text = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(text)
    return text


def main() -> int:
    global TOTAL_COST_CAP, ENV_COST_CAP, LEDGER_ROOT
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["teacher", "student", "fake"], default="teacher")
    p.add_argument("--mode", choices=["factored", "monolithic"], default="factored")
    p.add_argument("--thinking", action="store_true", help="enable thinking mode for student backend")
    p.add_argument("--think-budget", type=int, default=0, help="if >0 with --thinking, cap thinking tokens and force </think>")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", default=None)
    p.add_argument(
        "--outcome-adapter",
        default=None,
        help="optional separate PEFT LoRA adapter for Phase B (OutcomeModel) on the same base model",
    )
    p.add_argument("--suite", choices=sorted(BENCHMARKS), default="probe6")
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--state-turns", type=int, default=3)
    p.add_argument("--outcome-turns", type=int, default=3)
    p.add_argument("--turns", type=int, default=6, help="total turns in monolithic mode")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-new", type=int, default=2048, help="max new tokens for student")
    p.add_argument("--max-tokens", type=int, default=4096, help="max tokens for teacher")
    p.add_argument("--effort", default="medium")
    p.add_argument(
        "--cont-param-fit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="AST-level least-squares float constant fitting on T_fit for kind=='cont' StateModels",
    )
    p.add_argument("--env-cost-cap", type=float, default=ENV_COST_CAP, help="USD cap per (env, sample) for --backend teacher")
    p.add_argument("--total-cost-cap", type=float, default=TOTAL_COST_CAP, help="USD cap over the ledgers in --cost-scope")
    p.add_argument(
        "--cost-scope",
        choices=["all", "out"],
        default="all",
        help="count spend across every runs/**/cost_ledger.json (all) or only this --out dir (out)",
    )
    p.add_argument(
        "--active-episodes",
        type=int,
        default=0,
        help="withhold this many fit episodes and collect them by planning with a mid-run model (factored only)",
    )
    p.add_argument(
        "--reuse-state",
        default=None,
        help="probe dir whose StateModel turns are reused per (env, sample); only the OutcomeModel phase runs",
    )
    p.add_argument("--active-eps", type=float, default=0.1, help="random-action rate during active episodes")
    p.add_argument("--active-planner", choices=PLANNER_VERSIONS, default="wm-planner-v3")
    p.add_argument(
        "--fit-override",
        default=None,
        help="dir of <slug>.json exploration logs (scripts/oracle_fit_logs.py) shown to --fit-override-phase "
        "and copied to OUT/fit/ so control-time selection uses them too",
    )
    p.add_argument("--fit-override-phase", choices=["state", "outcome", "both"], default="both")
    p.add_argument("--out", required=True)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()

    TOTAL_COST_CAP = args.total_cost_cap
    ENV_COST_CAP = args.env_cost_cap
    out_dir = Path(args.out)
    if args.cost_scope == "out":
        LEDGER_ROOT = out_dir
    if args.report:
        print(write_report(out_dir))
        return 0

    (out_dir / "envs").mkdir(parents=True, exist_ok=True)
    envs = args.env if args.env else list(BENCHMARKS[args.suite])
    cfg = {
        "probe_version": PROBE_VERSION,
        "summary_version": SUMMARY_VERSION,
        "factored_version": FACTORED_VERSION,
        "cont_param_fit": bool(args.cont_param_fit),
        "cont_fit_version": CONT_FIT_VERSION,
        "backend": args.backend,
        "mode": args.mode,
        "thinking": bool(args.thinking) if args.backend == "student" else True,
        "think_budget": int(args.think_budget),
        "base_model": args.base_model if args.backend == "student" else (os.getenv("TEACHER_MODEL") or "deepseek"),
        "adapter": args.adapter,
        "outcome_adapter": args.outcome_adapter,
        "episodes": args.episodes,
        "steps": args.steps,
        "k": args.k,
        "state_turns": args.state_turns,
        "outcome_turns": args.outcome_turns,
        "turns": args.turns,
        "temperature": args.temperature,
        "max_new": args.max_new,
        "active_episodes": args.active_episodes,
        "active_eps": args.active_eps if args.active_episodes else None,
        "active_planner": args.active_planner if args.active_episodes else None,
        "fit_override": args.fit_override,
        "fit_override_phase": args.fit_override_phase if args.fit_override else None,
        "envs": envs,
        "argv": sys.argv[1:],
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    state_ctx: dict[str, Any] = {}
    if args.backend == "teacher":
        state_ctx["settings"] = load_teacher_settings()
    elif args.backend == "student":
        import e1_context_grid as e1

        tok, model = e1.load_student(args.base_model, args.adapter)
        if args.outcome_adapter:
            if args.adapter:
                model.load_adapter(args.outcome_adapter, adapter_name="outcome")
                state_ctx["state_adapter"] = "default"
            else:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, args.outcome_adapter, adapter_name="outcome")
                state_ctx["state_adapter"] = None
            state_ctx["outcome_adapter"] = "outcome"
            print(
                f"phase-decoupled adapters loaded: state={args.adapter} ({state_ctx['state_adapter']})"
                f" outcome={args.outcome_adapter} ({state_ctx['outcome_adapter']})",
                flush=True,
            )
        state_ctx["tok"] = tok
        state_ctx["model"] = model

    ledger = out_dir / "cost_ledger.json"
    if args.fit_override and args.active_episodes > 0:
        p.error("--fit-override cannot be combined with --active-episodes")
    if args.fit_override and args.reuse_state and args.fit_override_phase != "outcome":
        p.error("--reuse-state keeps the reused StateModel turns, so --fit-override-phase must be outcome")
    for spec in envs:
        if args.fit_override:
            (out_dir / "fit").mkdir(parents=True, exist_ok=True)
            src = Path(args.fit_override) / f"{_slug(spec)}.json"
            (out_dir / "fit" / f"{_slug(spec)}.json").write_text(src.read_text())
        if args.active_episodes > 0 and args.mode == "factored":
            dsts = [out_dir / "envs" / f"{_slug(spec)}__s{s}.json" for s in range(args.k)]
            if all(d.exists() for d in dsts):
                continue
            if make_probe_env(spec).get("actions"):
                for dst, rec in zip(dsts, run_env_active(spec, args, state_ctx, ledger, out_dir)):
                    dst.write_text(json.dumps(rec, indent=2) + "\n")
                continue
        for s in range(args.k):
            dst = out_dir / "envs" / f"{_slug(spec)}__s{s}.json"
            if dst.exists():
                continue
            rec = run_one(spec, s, args, state_ctx, ledger)
            dst.write_text(json.dumps(rec, indent=2) + "\n")

    print(write_report(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
