#!/usr/bin/env python3
"""Export verified factored Python solutions & real repair traces from a probe run into SFT JSONL.

Strictly refuses to export any environment that overlaps `configs/split.yaml`
`rl`, `rl_val`, or `test` splits or `DEV14_ENVS`, guaranteeing zero held-out leakage.

Emits:
  1. Phase A exact first-turn example (summary -> verified 1.000 StateModel)
  2. Phase B exact first-turn example (summary + StateModel -> verified 1.000 OutcomeModel)
  3. Real multi-turn repair examples (any broken earlier turn + actual verifier feedback ->
     subsequent verified 1.000 fix)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import general_py_probe as gp  # noqa: E402
from codewm_rl.diff_summary import summarize_transitions  # noqa: E402
from codewm_rl.probe_envs import DEV14_ENVS, probe_buffers  # noqa: E402
from codewm_rl.py_rl_reward import normalize_python_ast  # noqa: E402


def _forbidden_eval_specs() -> set[str]:
    splits = yaml.safe_load((REPO / "configs" / "split.yaml").read_text())["splits"]
    banned = set(DEV14_ENVS)
    for split_name in ("rl", "rl_val", "test"):
        for fam, names in (splits.get(split_name) or {}).items():
            for name in names or []:
                banned.add(f"{fam}:{name}")
    return banned


def _py_fence(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--probe-dir", type=Path, action="append", required=True, help="one or more probe output dirs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-fit", type=float, default=1.0, help="minimum T_fit match required to export")
    p.add_argument("--allow-non-hard-cert", action="store_true", help="allow exporting even if hard_cert is False")
    p.add_argument(
        "--per-phase-hard",
        action="store_true",
        help="export Phase A when hard_next_match>=0.995 and Phase B when hard_reward/done>=0.995 independently",
    )
    p.add_argument(
        "--skip-trivial-coldstart",
        action="store_true",
        help="skip trivial no-interaction MiniGrid envs (Empty/LavaGap/SimpleCrossing/DistShift) that teach no-op shortcuts",
    )
    args = p.parse_args()

    banned = _forbidden_eval_specs()
    trivial_pats = ("Empty-", "DistShift", "LavaGap", "SimpleCrossing", "LavaCrossing")
    summary_cache: dict[tuple[str, int, int], str] = {}
    rows: list[dict] = []
    counts: Counter[str] = Counter()

    for probe_dir in args.probe_dir:
        cfg = json.loads((probe_dir / "config.json").read_text())
        episodes = int(cfg.get("episodes", 8))
        steps = int(cfg.get("steps", 80))

        for pth in sorted((probe_dir / "envs").glob("*.json")):
            rec = json.loads(pth.read_text())
            spec = rec["spec"]
            if spec in banned:
                raise RuntimeError(f"Refusing to export held-out/eval environment {spec!r} into SFT data!")
            if args.skip_trivial_coldstart and any(pat in spec for pat in trivial_pats):
                counts["skip_trivial"] += 1
                continue
            final = rec.get("final") or {}
            hard_ok = bool(final.get("hard_cert"))
            phase_a_ok = hard_ok or args.allow_non_hard_cert or (
                args.per_phase_hard and float(final.get("hard_next_match") or 0.0) >= 0.995
            )
            phase_b_ok = hard_ok or args.allow_non_hard_cert or (
                args.per_phase_hard
                and float(final.get("hard_reward_match") or 0.0) >= 0.995
                and float(final.get("hard_done_match") or 0.0) >= 0.995
            )
            if not phase_a_ok and not phase_b_ok:
                counts["skip_not_hard_cert"] += 1
                continue

            skey = (spec, episodes, steps)
            if skey not in summary_cache:
                env, _kind, fit, _fresh, _, _ = probe_buffers(spec, episodes=episodes, steps=steps)
                summary_cache[skey] = summarize_transitions(env, fit)
            summary = summary_cache[skey]

            # Find best verified Phase A turn
            st_turns = rec.get("state_turns") or []
            best_a = None
            for t in st_turns:
                if t.get("compile_ok") and float(t.get("next_match", 0.0)) >= args.min_fit:
                    best_a = t
                    break
            if best_a is not None and phase_a_ok:
                a_code = best_a["code"].strip()
                rows.append({
                    "world_id": f"real:{spec}#{rec['sample']}",
                    "family": "real_coldstart",
                    "phase": "A",
                    "kind": "real_first",
                    "messages": [
                        {"role": "system", "content": gp.STATE_SYSTEM},
                        {"role": "user", "content": gp._build_phase_a_prompt(summary, None, None)},
                        {"role": "assistant", "content": _py_fence(a_code)},
                    ],
                })
                counts["A_real_first"] += 1

                # Real counterexample -> repair turns before best_a
                best_a_ast = normalize_python_ast(a_code)
                for t in st_turns:
                    if t["turn"] >= best_a["turn"]:
                        break
                    bad_code = (t.get("code") or "").strip()
                    fb = (t.get("feedback") or "").strip()
                    if not bad_code or not fb or normalize_python_ast(bad_code) == best_a_ast:
                        continue
                    rows.append({
                        "world_id": f"real:{spec}#{rec['sample']}",
                        "family": "real_coldstart",
                        "phase": "A",
                        "kind": "real_repair",
                        "broken_match": round(float(t.get("next_match", 0.0)), 4),
                        "messages": [
                            {"role": "system", "content": gp.STATE_SYSTEM},
                            {"role": "user", "content": gp._build_phase_a_prompt(summary, bad_code, fb[:2400])},
                            {"role": "assistant", "content": _py_fence(a_code)},
                        ],
                    })
                    counts["A_real_repair"] += 1

            # Find best verified Phase B turn
            if phase_b_ok:
                out_turns = rec.get("outcome_turns") or []
                best_b = None
                for t in out_turns:
                    if t.get("compile_ok") and float(t.get("oracle_outcome_match", 0.0)) >= args.min_fit:
                        best_b = t
                        break
                if best_b is not None:
                    a_code_ref = best_a["code"].strip() if best_a is not None else ""
                    a_fit_ref = float(best_a["next_match"]) if best_a is not None else float(final.get("fit_state_match") or 1.0)
                    b_code = best_b["code"].strip()
                    rows.append({
                        "world_id": f"real:{spec}#{rec['sample']}",
                        "family": "real_coldstart",
                        "phase": "B",
                        "kind": "real_first",
                        "messages": [
                            {"role": "system", "content": gp.OUTCOME_SYSTEM},
                            {"role": "user", "content": gp._build_phase_b_prompt(summary, a_code_ref, a_fit_ref, None, None)},
                            {"role": "assistant", "content": _py_fence(b_code)},
                        ],
                    })
                    counts["B_real_first"] += 1

                    best_b_ast = normalize_python_ast(b_code)
                    for t in out_turns:
                        if t["turn"] >= best_b["turn"]:
                            break
                        bad_code = (t.get("code") or "").strip()
                        fb = (t.get("feedback") or "").strip()
                        if not bad_code or not fb or normalize_python_ast(bad_code) == best_b_ast:
                            continue
                        rows.append({
                            "world_id": f"real:{spec}#{rec['sample']}",
                            "family": "real_coldstart",
                            "phase": "B",
                            "kind": "real_repair",
                            "broken_match": round(float(t.get("oracle_outcome_match", 0.0)), 4),
                            "messages": [
                                {"role": "system", "content": gp.OUTCOME_SYSTEM},
                                {"role": "user", "content": gp._build_phase_b_prompt(summary, a_code_ref, a_fit_ref, bad_code, fb[:2400])},
                                {"role": "assistant", "content": _py_fence(b_code)},
                            ],
                        })
                        counts["B_real_repair"] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary_out = {
        "probe_dirs": [str(d) for d in args.probe_dir],
        "exported": len(rows),
        "counts": dict(sorted(counts.items())),
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(summary_out, indent=2) + "\n")
    print(json.dumps(summary_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
