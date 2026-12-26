#!/usr/bin/env python3
"""Build large-scale procedural Python SFT + AST-repair dataset (zero API cost).

Generates diverse worlds from `codewm_rl.proc_py_worlds` across all 6 families,
verifies every ground-truth StateModel + OutcomeModel is 1.000 exact on T_fit,
and emits chat-format training examples matching `scripts/general_py_probe.py`:
  1. Phase A first-turn (diff_summary -> StateModel)
  2. Phase B first-turn (diff_summary + locked Phase A -> OutcomeModel)
  3. Phase A AST-mutated repair examples (broken StateModel + real verifier report -> fix)
  4. Phase B AST-mutated repair examples (broken OutcomeModel + real verifier report -> fix)

Example:
  python3.11 scripts/build_py_sft.py --n-per-family 300 --repair-per-phase 1 \\
      --workers 8 --out runs/v2/py_sft/data/proc_v1.jsonl
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import general_py_probe as gp  # noqa: E402
from codewm_rl.diff_summary import SUMMARY_VERSION, summarize_transitions  # noqa: E402
from codewm_rl.factored_py import FACTORED_VERSION, eval_outcome_phase, eval_state_phase  # noqa: E402
from codewm_rl.gate import field_scales  # noqa: E402
from codewm_rl.proc_py_v2 import ALL_FAMILIES, FAMILIES_V2, PROC_PY_V2_VERSION, generate_world_any  # noqa: E402
from codewm_rl.proc_py_worlds import (  # noqa: E402
    FAMILIES,
    PROC_PY_VERSION,
    collect_world_episodes,
)

BUILD_VERSION = "py-sft-v2"


def _py_fence(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def _ast_mutations(code: str, rng: random.Random, max_cands: int = 12) -> list[tuple[str, str]]:
    """Produce (kind, mutated_code) candidates via lightweight Python AST edits."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    cands: list[tuple[str, str]] = []
    # Collect mutable node indices by walking in deterministic order
    nodes = list(ast.walk(tree))
    idxs = list(range(len(nodes)))
    rng.shuffle(idxs)

    cmp_swaps = {
        ast.Lt: ast.LtE,
        ast.LtE: ast.Lt,
        ast.Gt: ast.GtE,
        ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
    }
    bin_swaps = {ast.Add: ast.Sub, ast.Sub: ast.Add}
    bool_swaps = {ast.And: ast.Or, ast.Or: ast.And}

    for ni in idxs:
        if len(cands) >= max_cands:
            break
        node = nodes[ni]
        # 1. Integer constant +/- 1
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            t2 = copy.deepcopy(tree)
            target = list(ast.walk(t2))[ni]
            delta = rng.choice((-1, 1))
            target.value = int(target.value) + delta
            try:
                cands.append(("int_off1", ast.unparse(t2)))
            except Exception:
                pass
        # 1b. Float threshold scaling (for continuous physics/termination repair)
        elif isinstance(node, ast.Constant) and isinstance(node.value, float) and abs(node.value) > 1e-6:
            t2 = copy.deepcopy(tree)
            target = list(ast.walk(t2))[ni]
            scale = rng.choice((0.5, 0.7, 1.5, 2.0))
            target.value = round(float(target.value) * scale, 4)
            try:
                cands.append(("float_scale", ast.unparse(t2)))
            except Exception:
                pass
        # 1c. Continuous vector-key swap (teaches Phase B repair to fix wrong state-key thresholds)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in {
            "o0", "o1", "o2", "o3", "p0", "p1", "p2", "p3", "x", "vx", "ang", "vang"
        }:
            groups = [("o0", "o1", "o2", "o3"), ("p0", "p1", "p2", "p3"), ("x", "vx", "ang", "vang")]
            grp = next((g for g in groups if node.value in g), None)
            if grp is not None:
                t2 = copy.deepcopy(tree)
                target = list(ast.walk(t2))[ni]
                target.value = rng.choice([k for k in grp if k != node.value])
                try:
                    cands.append(("key_swap", ast.unparse(t2)))
                except Exception:
                    pass
        # 2. Comparison swap
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in cmp_swaps:
            t2 = copy.deepcopy(tree)
            target = list(ast.walk(t2))[ni]
            target.ops[0] = cmp_swaps[type(node.ops[0])]()
            try:
                cands.append(("cmp_swap", ast.unparse(t2)))
            except Exception:
                pass
        # 3. Arithmetic +/- swap
        elif isinstance(node, ast.BinOp) and type(node.op) in bin_swaps:
            t2 = copy.deepcopy(tree)
            target = list(ast.walk(t2))[ni]
            target.op = bin_swaps[type(node.op)]()
            try:
                cands.append(("arith_swap", ast.unparse(t2)))
            except Exception:
                pass
        # 4. Boolean and/or swap
        elif isinstance(node, ast.BoolOp) and type(node.op) in bool_swaps:
            t2 = copy.deepcopy(tree)
            target = list(ast.walk(t2))[ni]
            target.op = bool_swaps[type(node.op)]()
            try:
                cands.append(("bool_swap", ast.unparse(t2)))
            except Exception:
                pass
        # 5. Drop an if/elif branch body
        elif isinstance(node, ast.If) and len(node.body) >= 1:
            t2 = copy.deepcopy(tree)
            target = list(ast.walk(t2))[ni]
            target.body = [ast.Pass()]
            try:
                cands.append(("drop_branch", ast.unparse(t2)))
            except Exception:
                pass

    # 6. Domain-general outcome-specific mutations: brittle fixed-index mission parsing / missing timeout
    if "mission" in code and "OutcomeModel" in code:
        brittle = (
            "class OutcomeModel:\n"
            "    def predict_outcome(self, state, action, next_state):\n"
            "        ws = state['mission'].lower().split()\n"
            "        tc = ws[1] if len(ws) > 1 else ''\n"
            "        tt = ws[2] if len(ws) > 2 else ''\n"
            "        got = next_state.get('carrying') == (tt + '_' + tc)\n"
            "        done = got or (next_state.get('step', 0) >= next_state.get('max_steps', 999))\n"
            "        return (1.0 if got else 0.0), done\n"
        )
        cands.insert(0, ("brittle_mission_idx", brittle))
    if "OutcomeModel" in code and "self." in code:
        # Remove memory update lines (simple text mutation)
        lines = [ln for ln in code.splitlines() if not (ln.strip().startswith("self.") and ("=" in ln or ".add(" in ln))]
        if len(lines) < len(code.splitlines()):
            try:
                cand = "\n".join(lines)
                ast.parse(cand)
                cands.insert(0, ("drop_memory", cand))
            except SyntaxError:
                pass

    return cands[:max_cands]


def _build_world_examples(job: tuple[str, int, int, int, int, int]) -> tuple[list[dict], dict[str, int]]:
    family, idx, seed, episodes, steps, repair_per_phase = job
    rng = random.Random(seed * 99991 + idx * 131 + ALL_FAMILIES.index(family) * 17)
    counts: Counter[str] = Counter()
    rows: list[dict] = []

    w = generate_world_any(family, idx, seed=seed)
    fit_seeds = list(range(episodes))
    fit = collect_world_episodes(w, fit_seeds, steps=steps, rng_seed=idx + seed * 1000)
    if len(fit) < 8:
        counts["skip_short"] += 1
        return rows, dict(counts)

    kind = w.env.get("state_kind", "disc")
    scales = field_scales(fit) if kind == "cont" else None

    # Verify reference code is 100% exact on T_fit
    sa_ref = eval_state_phase(w.state_code, fit, kind, scales=scales)
    if not (sa_ref["compile_ok"] and sa_ref["next_match"] == 1.0):
        counts["skip_ref_state"] += 1
        return rows, dict(counts)
    sb_ref = eval_outcome_phase(w.state_code, w.outcome_code, fit, kind, scales=scales)
    if not (sb_ref["compile_ok"] and sb_ref["e2e_all_match"] == 1.0):
        counts["skip_ref_outcome"] += 1
        return rows, dict(counts)

    summary = summarize_transitions(w.env, fit)

    # 1. Phase A first-turn
    rows.append({
        "world_id": w.world_id,
        "family": family,
        "phase": "A",
        "kind": "first",
        "messages": [
            {"role": "system", "content": gp.STATE_SYSTEM},
            {"role": "user", "content": gp._build_phase_a_prompt(summary, None, None)},
            {"role": "assistant", "content": _py_fence(w.state_code)},
        ],
    })
    counts["A_first"] += 1

    # 2. Phase B first-turn
    rows.append({
        "world_id": w.world_id,
        "family": family,
        "phase": "B",
        "kind": "first",
        "messages": [
            {"role": "system", "content": gp.OUTCOME_SYSTEM},
            {"role": "user", "content": gp._build_phase_b_prompt(summary, w.state_code, 1.0, None, None)},
            {"role": "assistant", "content": _py_fence(w.outcome_code)},
        ],
    })
    counts["B_first"] += 1

    # 3. Phase A repair examples
    if repair_per_phase > 0:
        made = 0
        for mkind, broken in _ast_mutations(w.state_code, rng, max_cands=12):
            if made >= repair_per_phase:
                break
            if broken.strip() == w.state_code.strip():
                continue
            res = eval_state_phase(broken, fit, kind, scales=scales)
            if not res["compile_ok"] or res["next_match"] >= 1.0 or res["next_match"] <= 0.0:
                continue
            rows.append({
                "world_id": w.world_id,
                "family": family,
                "phase": "A",
                "kind": f"repair_{mkind}",
                "broken_match": round(res["next_match"], 4),
                "messages": [
                    {"role": "system", "content": gp.STATE_SYSTEM},
                    {"role": "user", "content": gp._build_phase_a_prompt(summary, broken.strip(), res["feedback"][:2400])},
                    {"role": "assistant", "content": _py_fence(w.state_code)},
                ],
            })
            counts[f"A_repair_{mkind}"] += 1
            made += 1

        # 4. Phase B repair examples
        made = 0
        for mkind, broken in _ast_mutations(w.outcome_code, rng, max_cands=12):
            if made >= repair_per_phase:
                break
            if broken.strip() == w.outcome_code.strip():
                continue
            res = eval_outcome_phase(w.state_code, broken, fit, kind, scales=scales)
            if not res["compile_ok"] or res["oracle_outcome_match"] >= 1.0 or res["oracle_outcome_match"] <= 0.0:
                continue
            rows.append({
                "world_id": w.world_id,
                "family": family,
                "phase": "B",
                "kind": f"repair_{mkind}",
                "broken_match": round(res["oracle_outcome_match"], 4),
                "messages": [
                    {"role": "system", "content": gp.OUTCOME_SYSTEM},
                    {"role": "user", "content": gp._build_phase_b_prompt(summary, w.state_code, 1.0, broken.strip(), res["feedback"][:2400])},
                    {"role": "assistant", "content": _py_fence(w.outcome_code)},
                ],
            })
            counts[f"B_repair_{mkind}"] += 1
            made += 1

    counts["worlds_ok"] += 1
    return rows, dict(counts)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--family-set", choices=["v1", "v2", "all"], default="v1")
    p.add_argument("--n-per-family", type=int, default=300)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--repair-per-phase", type=int, default=1)
    p.add_argument("--extra-sft", type=Path, action="append", default=[], help="optional extra verified JSONL files to mix in")
    p.add_argument("--extra-repeat", type=int, default=1, help="repeat count for --extra-sft examples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fams = FAMILIES if args.family_set == "v1" else (FAMILIES_V2 if args.family_set == "v2" else ALL_FAMILIES)
    jobs = [
        (fam, i, args.seed, args.episodes, args.steps, args.repair_per_phase)
        for fam in fams
        for i in range(args.n_per_family)
    ]

    all_rows: list[dict] = []
    totals: Counter[str] = Counter()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rows, cnt in ex.map(_build_world_examples, jobs, chunksize=8):
                all_rows.extend(rows)
                totals.update(cnt)
    else:
        for job in jobs:
            rows, cnt = _build_world_examples(job)
            all_rows.extend(rows)
            totals.update(cnt)

    for extra_p in args.extra_sft:
        extra_rows = [json.loads(x) for x in extra_p.read_text().splitlines() if x.strip()]
        for _ in range(max(1, args.extra_repeat)):
            all_rows.extend(extra_rows)
        totals[f"extra:{extra_p.name}"] += len(extra_rows) * max(1, args.extra_repeat)

    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    with args.out.open("w") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")

    meta = {
        "build_version": BUILD_VERSION,
        "proc_py_version": PROC_PY_VERSION if args.family_set == "v1" else f"{PROC_PY_VERSION}+{PROC_PY_V2_VERSION}",
        "family_set": args.family_set,
        "summary_version": SUMMARY_VERSION,
        "factored_version": FACTORED_VERSION,
        "n_per_family": args.n_per_family,
        "families": list(fams),
        "episodes": args.episodes,
        "steps": args.steps,
        "repair_per_phase": args.repair_per_phase,
        "extra_sft": [str(x) for x in args.extra_sft],
        "extra_repeat": args.extra_repeat,
        "seed": args.seed,
        "total_examples": len(all_rows),
        "seconds": round(time.time() - t0, 1),
        "counts": dict(sorted(totals.items())),
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
