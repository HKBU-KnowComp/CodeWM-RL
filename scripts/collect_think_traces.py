#!/usr/bin/env python3
"""Collect verifier-certified thinking traces for SFT (rejection sampling + optional rationalization).

For each sampled task (a fresh procedural world or a training-only real coldstart env, using the
same task stream as `train_py_grpo.py`), the model thinks under a bounded budget and then writes
code. A trace is kept only if its code is exact on both `T_fit` and unseen `T_fresh` transitions.
With `--rationalize`, procedural tasks where every sample fails get one extra sample whose prompt
also shows the ground-truth model as a hint; the saved example uses the original prompt, and traces
that mention the hint are dropped.

Output JSONL rows match `train_py_sft.py` (`messages`, plus `"thinking": true`).

Example:
  python3.11 scripts/collect_think_traces.py --base-model Qwen/Qwen3.5-9B \
      --out runs/v2/py_sft/data/think_traces/self9b_j0.jsonl --n-tasks 300 --k 4 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import general_py_probe as gp  # noqa: E402
import train_py_grpo as tg  # noqa: E402
from codewm_rl.factored_py import extract_clean_python  # noqa: E402

TRACE_VERSION = "think-traces-v1"
HINT_LEAK_WORDS = ("hint", "reference solution", "reference implementation", "provided solution", "given solution", "ground truth", "ground-truth")


def _split_trace(text: str) -> tuple[str, bool]:
    """Return (reasoning, closed_naturally) from a decoded `reasoning</think>...code` completion."""
    if "</think>" not in text:
        return "", False
    reasoning = text.split("</think>", 1)[0].replace("<think>", "").strip()
    return reasoning, True


def _hint_message(task: dict[str, Any], ref: str | None = None) -> str:
    plan = task.get("plan") or {}
    if ref is None:
        ref = task["ref_state_code"] if task["phase"] == "A" else plan.get("ref_outcome_code")
    cls = "StateModel" if task["phase"] == "A" else "OutcomeModel"
    return (
        f"\n\nHINT (private, do not mention it): a correct {cls} is\n```python\n{ref}\n```\n"
        f"Reason step by step from the transitions above as if discovering these rules yourself, "
        f"then write the {cls}."
    )


def load_hint_bank(path: Path) -> dict[tuple[str, str], list[str]]:
    """Map (env spec, phase) to verified programs from an SFT export (e.g. frontier distillation rows)."""
    bank: dict[tuple[str, str], list[str]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        wid = str(r.get("world_id", ""))
        if not wid.startswith("real:"):
            continue
        spec = wid[len("real:") :].split("@", 1)[0].rsplit("#", 1)[0]
        code = extract_clean_python(r["messages"][-1]["content"])
        lst = bank.setdefault((spec, r["phase"]), [])
        if code and code not in lst:
            lst.append(code)
    return bank


def _bank_hint(task: dict[str, Any], bank: dict[tuple[str, str], list[str]], cont_param_fit: bool) -> str | None:
    """First banked program that is exact on this task's own `T_fit` and `T_fresh`."""
    for code in bank.get((task.get("_spec", ""), task["phase"]), [])[:6]:
        fake = f"checking\n</think>\n\n```python\n{code}\n```"
        if _score(task, fake, False, cont_param_fit)["exact"]:
            return code
    return None


def _score(task: dict[str, Any], text: str, trunc: bool, cont_param_fit: bool) -> dict[str, Any]:
    if task["phase"] == "A":
        return tg.score_state_candidate(
            text, task["fit"], task["kind"], task["scales"], fresh=task["fresh"], truncated=trunc,
            require_think_close=True, cont_param_fit=cont_param_fit, reward_mode="effect",
        )
    return tg.score_outcome_candidate(
        task["ref_state_code"], text, task["fit"], task["kind"], task["scales"], fresh=task["fresh"],
        truncated=trunc, require_think_close=True, reward_mode="effect",
    )


def _messages(task: dict[str, Any]) -> list[dict[str, str]]:
    if task["phase"] == "A":
        return [
            {"role": "system", "content": gp.STATE_SYSTEM},
            {"role": "user", "content": gp._build_phase_a_prompt(task["summary"], None, None)},
        ]
    return [
        {"role": "system", "content": gp.OUTCOME_SYSTEM},
        {"role": "user", "content": gp._build_phase_b_prompt(task["summary"], task["ref_state_code"] or "", 1.0, None, None)},
    ]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--adapter", type=Path, default=None, help="optional LoRA adapter to sample from")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-tasks", type=int, default=300)
    p.add_argument("--k", type=int, default=4, help="samples per task")
    p.add_argument("--keep-per-task", type=int, default=1)
    p.add_argument("--think-budget", type=int, default=1024)
    p.add_argument("--max-new", type=int, default=900, help="code tokens after </think>")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--gen-batch-size", type=int, default=4)
    p.add_argument("--max-prompt-len", type=int, default=4600)
    p.add_argument("--family-set", choices=["v1", "v2", "hard", "all"], default="all")
    p.add_argument(
        "--coldstart-pool",
        choices=["broad", "broad_mg", "all34", "hard24", "coldstart12", "hint_bank"],
        default="broad_mg",
        help="hint_bank: exactly the real envs that have a program in --hint-bank",
    )
    p.add_argument("--coldstart-prob", type=float, default=0.4)
    p.add_argument("--rationalize", action="store_true", help="hinted resample for failed procedural tasks")
    p.add_argument(
        "--hint-bank",
        type=Path,
        default=None,
        help="SFT export of verified real-env programs; with --rationalize, failed real tasks get one as a hint",
    )
    p.add_argument("--cont-param-fit", action="store_true")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--env-steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed-offset", type=int, default=7_000_000, help="world index offset disjoint from SFT/RL/eval streams")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from codewm_rl.student_load import prepare_student_kernels, student_dtype

    prepare_student_kernels()
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", None) or proc
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, dtype=student_dtype(), device_map={"": 0} if torch.cuda.is_available() else None, trust_remote_code=True
    )
    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    coldstart_groups: list[list[str]] | None = None
    hint_bank = load_hint_bank(args.hint_bank) if args.hint_bank else {}
    if args.coldstart_pool == "hint_bank":
        coldstart_envs = sorted({spec for spec, _ in hint_bank})
    elif args.coldstart_pool == "broad":
        coldstart_groups = list(tg.broad_training_pools().values())
        coldstart_envs = [s for g in coldstart_groups for s in g]
    elif args.coldstart_pool == "broad_mg":
        coldstart_envs = tg.broad_training_pools()["minigrid"] + list(tg.LEARNABLE_GAME_TRAIN_ENVS)
    elif args.coldstart_pool == "all34":
        coldstart_envs = tg.load_coldstart_minigrid_envs(deterministic_only=True, hard_only=False)
    elif args.coldstart_pool == "hard24":
        coldstart_envs = tg.load_coldstart_minigrid_envs(deterministic_only=True, hard_only=True)
    else:
        coldstart_envs = list(tg.COLDSTART12_ENVS)
    heldout = {s for name in ("dev14", "test16", "confirm6", "fresh10", "cwmb9") for s in tg.BENCHMARKS[name]}
    leaked = sorted(set(coldstart_envs) & heldout)
    if leaked:
        raise SystemExit(f"trace env pool overlaps held-out suites: {leaked}")

    fam_map = {"v1": tg.FAMILIES_V1, "v2": tg.FAMILIES_V2, "hard": tg.FAMILIES_HARD, "all": tg.ALL_FAMILIES}
    fams = fam_map[args.family_set]
    cache: dict[tuple[str, int], dict[str, Any]] = {}
    stats: dict[str, dict[str, int]] = {}
    n_kept = 0
    t0 = time.time()
    meta_path = args.out.with_suffix(".meta.json")

    with args.out.open("a", encoding="utf-8") as fout:
        for ti in range(args.n_tasks):
            task = tg._sample_task(
                rng, ti, fams, seed_offset=args.seed_offset, episodes=args.episodes, steps=args.env_steps,
                include_coldstart=args.coldstart_prob > 0, coldstart_prob=args.coldstart_prob,
                coldstart_envs=coldstart_envs, coldstart_both_phases=True, coldstart_groups=coldstart_groups,
                randomize_coldstart_seeds=True, gate_outcome_observability=True, phase_a_only=False,
                coldstart_cache=cache,
            )
            fam_key = f"{task['family']}:{task['phase']}"
            st = stats.setdefault(fam_key, {"tasks": 0, "samples": 0, "exact": 0, "kept": 0, "rationalized": 0})
            st["tasks"] += 1
            msgs = _messages(task)
            gen = tg._generate_group(
                model, tok, msgs, group_size=args.k, max_new=args.max_new, temperature=args.temperature,
                top_p=args.top_p, max_prompt_len=args.max_prompt_len, device=device,
                gen_batch_size=args.gen_batch_size, thinking=True, think_budget=args.think_budget,
            )
            if gen is None:
                continue
            _, _, texts, truncs = gen
            cands: list[tuple[str, str, bool, dict[str, Any]]] = []
            n_trunc = n_comp = 0
            best_fit = 0.0
            for txt, tr in zip(texts, truncs):
                st["samples"] += 1
                sc = _score(task, txt, tr, args.cont_param_fit)
                n_trunc += bool(tr)
                n_comp += bool(sc.get("compile_ok"))
                best_fit = max(best_fit, float(sc.get("fit_match_basis") or 0.0))
                reasoning, _ = _split_trace(txt)
                think_forced = bool(tr)
                if sc["exact"] and reasoning:
                    st["exact"] += 1
                    cands.append((reasoning, extract_clean_python(txt), think_forced, sc))

            kind = "think_first"
            hint_source = None
            hint_ref = None
            if not cands and args.rationalize:
                plan = task.get("plan") or {}
                if task["family"] == "real_coldstart":
                    hint_ref = _bank_hint(task, hint_bank, args.cont_param_fit) if hint_bank else None
                    hint_source = "frontier" if hint_ref else None
                else:
                    hint_ref = task["ref_state_code"] if task["phase"] == "A" else plan.get("ref_outcome_code")
                    hint_source = "procedural" if hint_ref else None
            if hint_ref:
                hinted = [msgs[0], {"role": "user", "content": msgs[1]["content"] + _hint_message(task, hint_ref)}]
                gen_h = tg._generate_group(
                    model, tok, hinted, group_size=1, max_new=args.max_new, temperature=args.temperature,
                    top_p=args.top_p, max_prompt_len=args.max_prompt_len + 1200, device=device,
                    gen_batch_size=1, thinking=True, think_budget=args.think_budget,
                )
                if gen_h is not None:
                    txt, tr = gen_h[2][0], gen_h[3][0]
                    sc = _score(task, txt, tr, args.cont_param_fit)
                    reasoning, _ = _split_trace(txt)
                    leak = any(w in reasoning.lower() for w in HINT_LEAK_WORDS)
                    if sc["exact"] and reasoning and not leak:
                        cands.append((reasoning, extract_clean_python(txt), bool(tr), sc))
                        kind = "think_rationalized"
                        st["rationalized"] += 1

            cands.sort(key=lambda c: (c[2], len(c[0])))
            for reasoning, code, forced, sc in cands[: args.keep_per_task]:
                row = {
                    "world_id": task["world_id"],
                    "family": task["family"],
                    "phase": task["phase"],
                    "kind": kind,
                    "hint_source": hint_source if kind == "think_rationalized" else None,
                    "thinking": True,
                    "think_forced": forced,
                    "fit_basis": sc.get("fit_match_basis"),
                    "fresh_basis": sc.get("fresh_match_basis"),
                    "messages": msgs + [
                        {"role": "assistant", "content": f"<think>\n{reasoning}\n</think>\n\n```python\n{code.strip()}\n```"}
                    ],
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                st["kept"] += 1
                n_kept += 1

            el = time.time() - t0
            print(
                f"[trace] task {ti + 1}/{args.n_tasks} {fam_key:24s} exact={sum(1 for c in cands)}/{len(texts)} "
                f"trunc={n_trunc} comp={n_comp} best_fit={best_fit:.3f} "
                f"kind={kind if cands else '-'} kept_total={n_kept} {el:.0f}s",
                flush=True,
            )
            meta_path.write_text(
                json.dumps(
                    {
                        "trace_version": TRACE_VERSION,
                        "args": {k: str(v) for k, v in vars(args).items()},
                        "tasks_done": ti + 1,
                        "kept": n_kept,
                        "seconds": round(el, 1),
                        "stats": stats,
                    },
                    indent=2,
                )
                + "\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
