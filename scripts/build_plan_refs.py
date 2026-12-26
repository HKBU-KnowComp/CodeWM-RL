#!/usr/bin/env python3
"""Build reference OutcomeModels for the GRPO plannability reward on coldstart envs.

For every TRAINING-ONLY MiniGrid env (configs/split.yaml `coldstart` or `rl`, minus every
held-out suite) covered by the given SFT probe dirs, pools all compiling OutcomeModel
turns and validates them with oracle next states on a larger training-split buffer
(40 fit-seed episodes + 3 x 40 events3 explorer rollouts on the env's fresh seeds). The most accurate candidate is kept only if it is precise on
that buffer. As a diagnostic, the best SFT StateModel is paired with it and run through
the closed-loop planner on 5 training-split seeds.

Example:
  python3.11 scripts/build_plan_refs.py runs/v2/py_probe/sft3_planref_a runs/v2/py_probe/sft3_planref_b \\
      --out runs/v2/plan_refs/sft3_hard24.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import regate  # noqa: E402
import schema_code_wm_281 as schema  # noqa: E402
from codewm_rl.factored_py import (  # noqa: E402
    combine_factored_code,
    eval_outcome_phase,
    eval_state_phase,
    has_salient_outcome,
)
from codewm_rl.plan_reward import PLAN_REWARD_VERSION  # noqa: E402
from codewm_rl.probe_envs import BENCHMARKS, probe_buffers, training_minigrid_envs  # noqa: E402
from codewm_rl.wm_planner import detect_clock_keys, run_closed_loop_episode  # noqa: E402


def _validation_rows(spec: str) -> tuple[dict, list[dict]]:
    rows: list[dict] = []
    env = None
    for off in (0, 8, 16, 24, 32):
        env, _kind, fit, *_ = probe_buffers(spec, episodes=8, steps=80, seed_offset=off)
        rows.extend(fit)
    rows.extend(regate.hard_fresh(spec, "events3", 40, 80, "v2.1", 3))
    return env, rows


def _turns(dirs: list[Path], spec: str, key: str) -> list[str]:
    slug = spec.replace(":", "__").replace("/", "_")
    seen: dict[str, None] = {}
    for d in dirs:
        for pth in sorted((d / "envs").glob(f"{slug}__s*.json")):
            rec = json.loads(pth.read_text())
            if rec.get("spec") != spec:
                continue
            for t in rec.get(key) or []:
                if t.get("compile_ok") and t.get("code"):
                    seen.setdefault(t["code"], None)
    return list(seen)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("probe_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-oracle", type=float, default=0.98, help="min transition-averaged outcome accuracy")
    p.add_argument("--min-effect", type=float, default=0.75, help="min macro accuracy over (salient-reward, done) groups")
    p.add_argument("--diag-seeds", type=int, default=5)
    args = p.parse_args()

    coldstart = set(training_minigrid_envs())
    heldout = {s for name in ("dev14", "test16", "confirm6", "fresh10", "cwmb9") for s in BENCHMARKS[name]}
    specs: set[str] = set()
    for d in args.probe_dirs:
        for pth in (d / "envs").glob("*.json"):
            specs.add(json.loads(pth.read_text())["spec"])
    out: dict[str, dict] = {}
    t0 = time.time()
    for spec in sorted(specs):
        if spec not in coldstart or spec in heldout:
            print(f"[refs] skip {spec} (not a training-only env)", flush=True)
            continue
        env, rows = _validation_rows(spec)
        if not has_salient_outcome(rows, "disc"):
            print(f"[refs] {spec}: no salient reward in validation rows", flush=True)
            continue
        best = None
        for code in _turns(args.probe_dirs, spec, "outcome_turns"):
            res = eval_outcome_phase(None, code, rows, kind="disc")
            if not res["compile_ok"]:
                continue
            key = (float(res["oracle_outcome_match"]), float(res["effect_outcome_match"]))
            if best is None or key > best[0]:
                best = (key, code)
        rec: dict = {"n_val_rows": len(rows)}
        if best is None:
            print(f"[refs] {spec}: no compiling OutcomeModel", flush=True)
            continue
        rec["val_oracle_outcome_match"], rec["val_effect_outcome_match"] = best[0]
        accepted = best[0][0] >= args.min_oracle and best[0][1] >= args.min_effect
        rec["accepted"] = accepted
        if accepted:
            rec["outcome_code"] = best[1]
            best_s = None
            for code in _turns(args.probe_dirs, spec, "state_turns"):
                r = eval_state_phase(code, rows, kind="disc")
                if not r["compile_ok"]:
                    continue
                k = 0.5 * float(r["effect_macro_match"]) + 0.5 * float(r["next_match"])
                if best_s is None or k > best_s[0]:
                    best_s = (k, code)
            if best_s is not None:
                _, fresh = schema.fit_fresh_seeds(spec)
                ck = detect_clock_keys(rows[:200])
                wm_code = combine_factored_code(best_s[1], best[1])
                succ = 0
                for j, sd in enumerate(list(fresh)[: args.diag_seeds]):
                    ep = run_closed_loop_episode(
                        env, sd, "disc", policy="wm", wm_code=wm_code, clock_keys=ck,
                        max_steps=80, max_nodes=700, max_depth=30, rng_seed=2000 + j,
                    )
                    succ += int(float(ep["return"]) > 0.0)
                rec["diag_best_sft_state_match"] = round(best_s[0], 4)
                rec["diag_closed_loop_success"] = round(succ / max(1, args.diag_seeds), 3)
        out[spec] = rec
        print(
            f"[refs] {spec:45s} oracle={rec['val_oracle_outcome_match']:.3f} effect={rec['val_effect_outcome_match']:.3f} "
            f"accepted={accepted} diag_succ={rec.get('diag_closed_loop_success')} {time.time() - t0:.0f}s",
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {"version": PLAN_REWARD_VERSION, "probe_dirs": [str(d) for d in args.probe_dirs], "envs": out},
            indent=2,
        )
        + "\n"
    )
    n_acc = sum(1 for r in out.values() if r.get("accepted"))
    print(f"[refs] accepted {n_acc}/{len(out)} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
