#!/usr/bin/env python3
"""Exploration logs in which the last few fit episodes are planned with the real simulator.

For each environment the probe's own `T_fit` is rebuilt, the rows of its last `--episodes`
fit seeds are dropped, and the same seeds are replayed by the oracle planner (real simulator,
`--eps` random actions) so the log keeps its seeds and episode count but now contains the
goal events random exploration rarely reaches. `general_py_probe.py --fit-override OUT` then
shows this log to one or both synthesis phases.

  python3.11 scripts/oracle_fit_logs.py --suite dev14 --out runs/v2/oracle_fit/dev14
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from codewm_rl.gate import field_scales  # noqa: E402
from codewm_rl.probe_envs import BENCHMARKS, make_probe_env, probe_buffers  # noqa: E402
from codewm_rl.wm_planner import PLANNER_VERSIONS, detect_clock_keys, run_closed_loop_episode  # noqa: E402


def _salient(rows: list[dict]) -> int:
    """Transitions whose reward differs from the modal reward."""
    if not rows:
        return 0
    mode = collections.Counter(float(r["r"]) for r in rows).most_common(1)[0][0]
    return sum(1 for r in rows if float(r["r"]) != mode)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", choices=sorted(BENCHMARKS), default="dev14")
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--fit-episodes", type=int, default=8, help="must match the probe's --episodes")
    p.add_argument("--steps", type=int, default=80, help="must match the probe's --steps")
    p.add_argument("--episodes", type=int, default=2, help="fit episodes replaced by oracle episodes")
    p.add_argument("--eps", type=float, default=0.1, help="random-action rate during oracle episodes")
    p.add_argument("--planner", choices=PLANNER_VERSIONS, default="wm-planner-v3")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    envs = args.env or list(BENCHMARKS[args.suite])
    report = {}
    for spec in envs:
        slug = spec.replace(":", "__").replace("/", "_")
        dst = out / f"{slug}.json"
        env, kind, fit, _fresh, fit_seeds, _ = probe_buffers(spec, args.fit_episodes, args.steps)
        seeds = [int(s) for s in list(fit_seeds[: args.fit_episodes])[-args.episodes :]]
        if not env.get("actions"):
            dst.write_text(json.dumps(_jsonable(fit)) + "\n")
            report[spec] = {"replaced": [], "note": "no discrete or bounded action set; log unchanged"}
            print(f"[{spec}] unchanged", flush=True)
            continue
        kept = [r for r in fit if int(r.get("seed", -1)) not in seeds]
        scales = field_scales(fit) if kind == "cont" else None
        clock_keys = detect_clock_keys(fit) if kind == "disc" else frozenset()
        recorded: list[dict] = []
        eps = []
        for i, sd in enumerate(seeds):
            eps.append(
                run_closed_loop_episode(
                    env, sd, kind, policy="oracle", env_factory=lambda: make_probe_env(spec),
                    clock_keys=clock_keys, scales=scales, max_steps=args.steps, rng_seed=5000 + i,
                    planner=args.planner, record=recorded, explore_eps=args.eps,
                )
            )
        aug = kept + _jsonable(recorded)
        dst.write_text(json.dumps(aug) + "\n")
        report[spec] = {
            "replaced": seeds,
            "rows": [len(fit), len(aug)],
            "salient_reward": [_salient(fit), _salient(aug)],
            "done": [sum(bool(r["done"]) for r in fit), sum(bool(r["done"]) for r in aug)],
            "oracle_returns": [e["return"] for e in eps],
        }
        print(f"[{spec}] {report[spec]}", flush=True)
    (out / "report.json").write_text(json.dumps({"args": vars(args), "envs": report}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
