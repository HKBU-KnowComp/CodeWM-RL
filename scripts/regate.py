"""Re-gate finished teacher-probe programs on a harder T_fresh (no API calls).

The probe's own T_fresh uses the run's data policy and as many episodes as T_fit,
so with 8 episodes a rule scored against an episode-initial position can pass
without memory. This re-scores each final program on T_fresh collected with
--policy (default events3) over all 40 fresh seeds, each rolled out --repeat times,
and reports which passes survive. A program counts as passing only if it passed
the probe's own gate too. DSL programs are refit on the run's own T_fit first.

    python scripts/regate.py runs/v2/dsl/teacher_probe/dsl_mission_ep8 [more run dirs]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import dsl_pilot  # noqa: E402
import schema_code_wm_281 as schema  # noqa: E402
from codewm_rl.event_policy import collect_events  # noqa: E402
from codewm_rl.gate import evaluate  # noqa: E402
from codewm_rl.wm_dsl import compile_program  # noqa: E402

_CACHE: dict = {}


def hard_fresh(spec: str, policy: str, episodes: int, steps: int, spec_version: str, repeat: int = 1):
    """T_fresh from the first `episodes` fresh seeds, each rolled out `repeat` times (different actions)."""
    key = (spec, policy, episodes, steps, spec_version, repeat)
    if key not in _CACHE:
        env, _kind, *_ = dsl_pilot.buffers(spec, 1, 1, "random", spec_version)
        _fit_seeds, fresh_seeds = schema.fit_fresh_seeds(spec)
        rng = np.random.default_rng(1)
        _CACHE[key] = collect_events(env, rng, list(fresh_seeds[:episodes]) * repeat, steps,
                                     version=dsl_pilot.POLICIES[policy])
    return _CACHE[key]


def final_program(result: dict, args_run: dict):
    final = result.get("final")
    if not final:
        return None
    if result.get("lang") == "dsl":
        _env, kind, fit, *_ = dsl_pilot.buffers(result["spec"], args_run["episodes"], args_run["steps"],
                                                args_run["policy"], args_run.get("spec_version", "v2"))
        return compile_program(final["program"], fit, kind)[0]
    return result["turns"][final["turn"]]["code"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--policy", default="events3", choices=sorted(dsl_pilot.POLICIES))
    p.add_argument("--episodes", type=int, default=40, help="fresh seeds (there are 40 per env)")
    p.add_argument("--repeat", type=int, default=3, help="rollouts per fresh seed")
    p.add_argument("--out", default=None, help="write the per-program results here as JSON")
    args = p.parse_args()
    rows = []
    for run in args.runs:
        run_args = json.loads((Path(run) / "config.json").read_text())["args"]
        for path in sorted((Path(run) / "envs").glob("*.json")):
            res = json.loads(path.read_text())
            program = final_program(res, run_args)
            if program is None:
                continue
            fresh = hard_fresh(res["spec"], args.policy, args.episodes, run_args["steps"],
                               run_args.get("spec_version", "v2"), args.repeat)
            out = evaluate(program, fresh, "disc")
            row = {"run": Path(run).name, "spec": res["spec"], "sample": res["sample"],
                   "old_cert": bool(res["final"]["cert"]), "new_cert": bool(out["cert"]),
                   "new_all_match": round(float(out["all_match"]), 4), "rows": len(fresh),
                   "reward_events": sum(1 for r in fresh if float(r.get("r", 0.0)) != 0.0)}
            rows.append(row)
            flag = "" if row["old_cert"] == row["new_cert"] else "  <- changed"
            print(f"{row['run']:22s} {res['spec'].split(':')[-1]:32s} s{res['sample']} "
                  f"old={'Y' if row['old_cert'] else 'n'} new={'Y' if row['new_cert'] else 'n'} "
                  f"{row['new_all_match']:.3f} (r!=0 {row['reward_events']}/{row['rows']}){flag}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
