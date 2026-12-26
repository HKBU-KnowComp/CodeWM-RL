#!/usr/bin/env python3
"""Budget-matched test-time search baselines (GIF-MCTS and WorldCoder) for factored Python WMs.

Implements two established test-time program synthesis baselines using the exact same
prompts, T_fit execution verifier, constant fitting, and output JSON schema as
`scripts/general_py_probe.py`, so results plug directly into `scripts/eval_wm_control.py`,
`scripts/paper/offline_metrics.py`, and `scripts/paper/per_action_accuracy.py`:

  - `gifmcts`: UCT tree search with Generate / Fix / Improve actions and progressive
    widening (Dainese et al., NeurIPS 2024; matching `baselines/code-world-models`).
  - `worldcoder`: Beta-Bernoulli Thompson sampling over the program pool plus a
    generate-from-scratch root arm (Tang et al., 2024).

With `--budget-state 16 --budget-outcome 16`, total LLM calls match our default
`k=4 x (4 + 4)` independent repair chains (at most 32 calls per environment).

Example:
  python3.11 scripts/search_py_baseline.py --method gifmcts --backend student \
      --suite test16 --cont-param-fit --out runs/v2/py_probe/base4b_gifmcts_test16
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import general_py_probe as gp  # noqa: E402
from codewm_rl.cont_param_fit import fit_state_constants  # noqa: E402
from codewm_rl.diff_summary import summarize_transitions  # noqa: E402
from codewm_rl.factored_py import eval_outcome_phase, eval_state_phase, extract_clean_python  # noqa: E402
from codewm_rl.gate import field_scales  # noqa: E402
from codewm_rl.probe_envs import BENCHMARKS, probe_buffers, probe_hard_gate  # noqa: E402

SEARCH_VERSION = "search-py-baseline-v1"


@dataclass
class SearchNode:
    node_id: int
    parent_id: int | None
    action_type: str  # "root", "generate", "fix", "improve"
    code: str = ""
    feedback: str = ""
    compile_ok: bool = False
    value: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    children: list[int] = field(default_factory=list)
    alpha: float = 1.0
    beta: float = 1.0
    turn_idx: int = -1
    depth: int = 0

    def q_value(self) -> float:
        return (self.value_sum / self.visits) if self.visits > 0 else 0.0


def _score_value(res: dict[str, Any], phase: str, score_mode: str) -> float:
    if not res.get("compile_ok"):
        return 0.0
    if phase == "state":
        if score_mode == "effect":
            return 0.5 * float(res.get("effect_macro_match", res["next_match"])) + 0.5 * float(res["next_match"])
        if score_mode == "macro":
            return float(res.get("macro_action_match", res["next_match"]))
        return float(res["next_match"])
    if score_mode == "effect":
        return 0.5 * float(res.get("effect_outcome_match", res["oracle_outcome_match"])) + 0.5 * float(
            res["oracle_outcome_match"]
        )
    return float(res.get("e2e_all_match", 0.0) if res.get("e2e_all_match", 0.0) > 0 else res.get("oracle_outcome_match", 0.0))


def _run_gifmcts(
    *,
    budget: int,
    eval_fn: Callable[[str | None, str | None, str], tuple[dict[str, Any], float, bool]],
    ucb_c: float,
    v_new_gen: float,
    v_new_fix: float,
    v_new_imp: float,
    max_depth: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int | None]:
    """GIF-MCTS over a single synthesis phase (StateModel or OutcomeModel)."""
    root = SearchNode(node_id=0, parent_id=None, action_type="root", depth=0)
    nodes: list[SearchNode] = [root]
    turns: list[dict[str, Any]] = []
    best_turn: int | None = None
    best_val = -1.0

    for call_idx in range(budget):
        # Selection: descend from root using UCT with a virtual "expand new child" arm at each node.
        cur = root
        chosen_action = "generate"
        while True:
            if cur.node_id == 0:
                new_act, v_new = "generate", v_new_gen
            elif not cur.compile_ok:
                new_act, v_new = "fix", v_new_fix
            else:
                new_act, v_new = "improve", v_new_imp

            can_expand_here = (cur.depth < max_depth) and not (cur.compile_ok and cur.value >= 1.0)
            if not cur.children:
                chosen_action = new_act
                break

            parent_n = max(1, cur.visits)
            best_ucb = -1e9
            best_target: int | None = None  # None means expand a new child of `cur`

            if can_expand_here:
                n_same = sum(1 for cid in cur.children if nodes[cid].action_type == new_act)
                ucb_new = v_new + ucb_c * math.sqrt(math.log(parent_n + 1.0) / (1.0 + n_same))
                ucb_new += rng.uniform(0.0, 1e-6)
                best_ucb = ucb_new
                best_target = None

            for cid in cur.children:
                ch = nodes[cid]
                if ch.depth >= max_depth and not ch.children:
                    continue
                if ch.compile_ok and ch.value >= 1.0:
                    continue
                ucb_c_val = ch.q_value() + ucb_c * math.sqrt(math.log(parent_n + 1.0) / max(1, ch.visits))
                ucb_c_val += rng.uniform(0.0, 1e-6)
                if ucb_c_val > best_ucb:
                    best_ucb = ucb_c_val
                    best_target = cid

            if best_target is None:
                chosen_action = new_act
                break
            cur = nodes[best_target]

        parent_code = cur.code if cur.node_id != 0 else None
        parent_fb = cur.feedback if cur.node_id != 0 else None
        rec, val, done = eval_fn(parent_code, parent_fb, chosen_action)
        rec["turn"] = call_idx
        rec["search_action"] = chosen_action
        rec["parent_turn"] = cur.turn_idx
        turns.append(rec)

        child = SearchNode(
            node_id=len(nodes),
            parent_id=cur.node_id,
            action_type=chosen_action,
            code=rec.get("code", ""),
            feedback=rec.get("feedback", ""),
            compile_ok=bool(rec.get("compile_ok")),
            value=val,
            turn_idx=call_idx,
            depth=cur.depth + 1,
        )
        nodes.append(child)
        cur.children.append(child.node_id)

        # Backpropagate value up to root
        p_id: int | None = child.node_id
        while p_id is not None:
            nd = nodes[p_id]
            nd.visits += 1
            nd.value_sum += val
            p_id = nd.parent_id

        if rec.get("compile_ok") and val > best_val:
            best_val = val
            best_turn = call_idx
        if done:
            break

    return turns, best_turn


def _run_worldcoder(
    *,
    budget: int,
    eval_fn: Callable[[str | None, str | None, str], tuple[dict[str, Any], float, bool]],
    prior_c: float,
    root_prior: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int | None]:
    """WorldCoder-style Beta-Bernoulli Thompson sampling over the program pool."""
    root = SearchNode(
        node_id=0,
        parent_id=None,
        action_type="root",
        alpha=1.0 + prior_c * root_prior,
        beta=1.0 + prior_c * (1.0 - root_prior),
    )
    nodes: list[SearchNode] = [root]
    turns: list[dict[str, Any]] = []
    best_turn: int | None = None
    best_val = -1.0

    for call_idx in range(budget):
        if call_idx == 0:
            chosen = root
        else:
            chosen = max(nodes, key=lambda nd: rng.betavariate(max(1e-3, nd.alpha), max(1e-3, nd.beta)))

        if chosen.node_id == 0:
            act = "generate"
            p_code, p_fb = None, None
        else:
            act = "fix" if not chosen.compile_ok else "improve"
            p_code, p_fb = chosen.code, chosen.feedback

        rec, val, done = eval_fn(p_code, p_fb, act)
        rec["turn"] = call_idx
        rec["search_action"] = act
        rec["parent_turn"] = chosen.turn_idx
        turns.append(rec)

        # Update parent Beta posterior
        v_clip = max(0.0, min(1.0, float(val)))
        chosen.alpha += v_clip
        chosen.beta += 1.0 - v_clip
        chosen.visits += 1
        chosen.value_sum += v_clip

        child = SearchNode(
            node_id=len(nodes),
            parent_id=chosen.node_id,
            action_type=act,
            code=rec.get("code", ""),
            feedback=rec.get("feedback", ""),
            compile_ok=bool(rec.get("compile_ok")),
            value=val,
            alpha=1.0 + prior_c * v_clip,
            beta=1.0 + prior_c * (1.0 - v_clip),
            turn_idx=call_idx,
            depth=chosen.depth + 1,
        )
        nodes.append(child)

        if rec.get("compile_ok") and val > best_val:
            best_val = val
            best_turn = call_idx
        if done:
            break

    return turns, best_turn


def run_env(spec: str, args, state_ctx: dict[str, Any]) -> dict[str, Any]:
    env, kind, fit, fresh, fit_seeds, fresh_seeds = probe_buffers(spec, episodes=args.episodes, steps=args.steps)
    scales = field_scales(fit) if kind == "cont" else None
    summary = summarize_transitions(env, fit)
    rng = random.Random(args.seed + hash(spec) % 100000)

    out: dict[str, Any] = {
        "spec": spec,
        "sample": 0,
        "kind": kind,
        "mode": "factored",
        "search_method": args.method,
        "score_mode": args.score_mode,
        "backend": args.backend,
        "thinking": False,
        "think_budget": 0,
        "fit_rows": len(fit),
        "fresh_rows": len(fresh),
        "summary_chars": len(summary),
        "cost_usd": 0.0,
    }

    # Phase A: StateModel search
    best_state: tuple[float, int, str, dict] | None = None

    def eval_state_call(parent_code: str | None, parent_fb: str | None, action_type: str):
        nonlocal best_state
        t0 = time.time()
        msgs = [
            {"role": "system", "content": gp.STATE_SYSTEM},
            {"role": "user", "content": gp._build_phase_a_prompt(summary, parent_code, parent_fb)},
        ]
        try:
            raw, meta = gp._call_model("state", msgs, args, state_ctx)
        except Exception as exc:
            return {"compile_ok": False, "next_match": 0.0, "feedback": str(exc)[:300], "code": "", "error": str(exc)[:300]}, 0.0, False
        code = extract_clean_python(raw)
        fit_info = None
        if kind == "cont" and args.cont_param_fit and code:
            code, fit_info = fit_state_constants(code, fit, scales=scales)
        res = eval_state_phase(code, fit, kind, scales=scales)
        val = _score_value(res, "state", args.score_mode)
        rec: dict[str, Any] = {
            "compile_ok": res["compile_ok"],
            "next_match": res["next_match"],
            "macro_action_match": res.get("macro_action_match", res["next_match"]),
            "effect_macro_match": res.get("effect_macro_match", res["next_match"]),
            "field_match": res["field_match"],
            "feedback": res["feedback"][:2400],
            "code": code[:8000],
            "meta": meta,
            "seconds": round(time.time() - t0, 1),
        }
        if fit_info is not None:
            rec["cont_fit"] = fit_info
        if res["compile_ok"] and (best_state is None or val > best_state[0]):
            best_state = (val, -1, code, res["field_match"])
        done = bool(res["compile_ok"] and res["next_match"] >= 1.0)
        print(
            f"[{spec}][{args.method}] A({action_type[:3]}) compile={res['compile_ok']} "
            f"state={res['next_match']:.3f} val={val:.3f} sec={rec['seconds']}s",
            flush=True,
        )
        return rec, val, done

    if args.method == "gifmcts":
        state_turns, best_st_turn = _run_gifmcts(
            budget=args.budget_state,
            eval_fn=eval_state_call,
            ucb_c=args.ucb_c,
            v_new_gen=0.5,
            v_new_fix=0.4,
            v_new_imp=0.6,
            max_depth=args.max_depth,
            rng=rng,
        )
    elif args.method == "worldcoder":
        state_turns, best_st_turn = _run_worldcoder(
            budget=args.budget_state,
            eval_fn=eval_state_call,
            prior_c=args.prior_c,
            root_prior=0.5,
            rng=rng,
        )
    else:
        raise ValueError(f"unknown method {args.method}")

    out["state_turns"] = state_turns
    if best_st_turn is not None:
        st_rec = state_turns[best_st_turn]
        best_state = (float(st_rec["next_match"]), best_st_turn, st_rec["code"], st_rec.get("field_match") or {})
    else:
        best_state = None
    out["best_state_fit"] = best_state[0] if best_state else 0.0
    out["best_state_field_match"] = best_state[3] if best_state else {}

    # Phase B: OutcomeModel search (locked Phase A)
    outcome_turns: list[dict[str, Any]] = []
    best_out_code: str | None = None
    best_out_key: tuple[float, float] = (-1.0, -1.0)
    best_out_turn: int | None = None

    if best_state is not None:
        def eval_outcome_call(parent_code: str | None, parent_fb: str | None, action_type: str):
            nonlocal best_out_code, best_out_key, best_out_turn
            t0 = time.time()
            msgs = [
                {"role": "system", "content": gp.OUTCOME_SYSTEM},
                {
                    "role": "user",
                    "content": gp._build_phase_b_prompt(summary, best_state[2], best_state[0], parent_code, parent_fb),
                },
            ]
            try:
                raw, meta = gp._call_model("outcome", msgs, args, state_ctx)
            except Exception as exc:
                return {"compile_ok": False, "oracle_outcome_match": 0.0, "e2e_all_match": 0.0, "feedback": str(exc)[:300], "code": ""}, 0.0, False
            code = extract_clean_python(raw)
            res = eval_outcome_phase(best_state[2], code, fit, kind, scales=scales)
            val = _score_value(res, "outcome", args.score_mode)
            rec = {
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
            if res["compile_ok"] and res["combined_code"]:
                key = (float(res["e2e_all_match"]), float(res["oracle_outcome_match"]))
                if key > best_out_key:
                    best_out_key = key
                    best_out_code = res["combined_code"]
            done = bool(res["compile_ok"] and (res["e2e_all_match"] >= 1.0 or (best_state[0] < 1.0 and res["oracle_outcome_match"] >= 1.0)))
            print(
                f"[{spec}][{args.method}] B({action_type[:3]}) compile={res['compile_ok']} "
                f"out={res['oracle_outcome_match']:.3f} e2e={res['e2e_all_match']:.3f} sec={rec['seconds']}s",
                flush=True,
            )
            return rec, val, done

        if args.method == "gifmcts":
            outcome_turns, best_out_turn = _run_gifmcts(
                budget=args.budget_outcome,
                eval_fn=eval_outcome_call,
                ucb_c=args.ucb_c,
                v_new_gen=0.5,
                v_new_fix=0.4,
                v_new_imp=0.6,
                max_depth=args.max_depth,
                rng=rng,
            )
        else:
            outcome_turns, best_out_turn = _run_worldcoder(
                budget=args.budget_outcome,
                eval_fn=eval_outcome_call,
                prior_c=args.prior_c,
                root_prior=0.5,
                rng=rng,
            )
        # Re-identify exact turn index of best_out_key
        if outcome_turns:
            cand_idxs = [i for i, r in enumerate(outcome_turns) if r.get("compile_ok")]
            if cand_idxs:
                best_out_turn = max(cand_idxs, key=lambda i: (float(outcome_turns[i].get("e2e_all_match", 0.0)), float(outcome_turns[i].get("oracle_outcome_match", 0.0))))

    out["outcome_turns"] = outcome_turns
    out["search_meta"] = {
        "search_version": SEARCH_VERSION,
        "method": args.method,
        "budget_state": args.budget_state,
        "budget_outcome": args.budget_outcome,
        "calls_state": len(state_turns),
        "calls_outcome": len(outcome_turns),
        "calls_total": len(state_turns) + len(outcome_turns),
    }
    if best_state is None or best_out_code is None or best_out_turn is None:
        out["final"] = None
        return out

    gate_res = probe_hard_gate(spec, best_out_code, kind, fresh, args.steps, scales=scales)
    out["final"] = {
        "fit_state_match": best_state[0],
        "fit_oracle_outcome_match": best_out_key[1],
        "fit_all_match": best_out_key[0],
        "state_turn": best_state[1],
        "outcome_turn": best_out_turn,
        **gate_res,
    }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", choices=["gifmcts", "worldcoder"], required=True)
    p.add_argument("--backend", choices=["student", "fake"], default="student")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--outcome-adapter", type=Path, default=None)
    p.add_argument("--suite", choices=sorted(BENCHMARKS), default="test16")
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--budget-state", type=int, default=16)
    p.add_argument("--budget-outcome", type=int, default=16)
    p.add_argument("--ucb-c", type=float, default=1.0)
    p.add_argument("--max-depth", type=int, default=4)
    p.add_argument("--prior-c", type=float, default=5.0)
    p.add_argument("--score-mode", choices=["next", "macro", "effect"], default="next")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-new", type=int, default=2048)
    p.add_argument("--cont-param-fit", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    # Compatibility fields expected by general_py_probe._call_model
    args.thinking = False
    args.think_budget = 0

    envs = args.env if args.env else list(BENCHMARKS[args.suite])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "envs").mkdir(exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({
        "search_version": SEARCH_VERSION,
        "method": args.method,
        "backend": args.backend,
        "base_model": args.base_model,
        "adapter": str(args.adapter) if args.adapter else None,
        "outcome_adapter": str(args.outcome_adapter) if args.outcome_adapter else None,
        "suite": args.suite,
        "envs": envs,
        "budget_state": args.budget_state,
        "budget_outcome": args.budget_outcome,
        "score_mode": args.score_mode,
        "cont_param_fit": args.cont_param_fit,
        "argv": sys.argv[1:],
    }, indent=2) + "\n")

    state_ctx: dict[str, Any] = {}
    if args.backend == "student":
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from codewm_rl.student_load import prepare_student_kernels, student_dtype

        prepare_student_kernels()
        proc = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
        tok = getattr(proc, "tokenizer", None) or proc
        model = AutoModelForImageTextToText.from_pretrained(
            args.base_model,
            dtype=student_dtype(),
            device_map={"": 0} if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        if args.adapter is not None:
            model = PeftModel.from_pretrained(model, str(args.adapter))
        if args.outcome_adapter is not None:
            if args.adapter is not None:
                model.load_adapter(str(args.outcome_adapter), adapter_name="outcome")
                state_ctx["state_adapter"] = "default"
            else:
                model = PeftModel.from_pretrained(model, str(args.outcome_adapter), adapter_name="outcome")
                state_ctx["state_adapter"] = None
            state_ctx["outcome_adapter"] = "outcome"
            print(
                f"phase-decoupled adapters loaded: state={args.adapter} outcome={args.outcome_adapter}",
                flush=True,
            )
        model.eval()
        state_ctx["model"] = model
        state_ctx["tok"] = tok

    for spec in envs:
        ep_file = args.out / "envs" / f"{gp._slug(spec)}__s0.json"
        if ep_file.exists():
            print(f"[skip] {ep_file.name} already exists", flush=True)
            continue
        rec = run_env(spec, args, state_ctx)
        ep_file.write_text(json.dumps(rec, indent=2) + "\n")

    gp.write_report(args.out)
    print(f"[search] finished {args.method} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
