#!/usr/bin/env python3
"""Closed-loop planning/control evaluation of synthesized Python WorldModels.

Evaluates `random` plus one or more synthesized-model probe directories (selected
strictly by `T_fit` accuracy — zero test leakage) using domain-general online
planning (`codewm_rl.wm_planner`: graph BFS for discrete envs, reward-only
receding-horizon MPC for continuous ODEs) on unseen fresh evaluation seeds.

Example:
  python3.11 scripts/eval_wm_control.py --suite dev14 --episodes 12 \\
      --model student_grpo1=runs/v2/py_probe/pygrpo1_dev14,runs/v2/py_probe/pygrpo1_contfit_ode2 \\
      --model teacher=runs/v2/py_probe/teacher_factored_v2,runs/v2/py_probe/teacher_dev14_new8 \\
      --out runs/v2/control/dev14_grpo1_vs_teacher
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import schema_code_wm_281 as schema  # noqa: E402
from codewm_rl.gate import field_scales  # noqa: E402
from codewm_rl.probe_envs import BENCHMARKS, make_probe_env, probe_buffers  # noqa: E402
from codewm_rl.wm_planner import (  # noqa: E402
    PLANNER_VERSION,
    PLANNER_VERSIONS,
    detect_clock_keys,
    run_closed_loop_episode,
    select_best_fit_code,
    select_effect_fit_code,
)


def _episode_success(spec: str, ep: dict[str, Any], max_steps: int) -> bool:
    ret = float(ep["return"])
    steps = int(ep["steps"])
    done = bool(ep["done"])
    if spec == "cwmb:CartPole-v1":
        return ret >= 100.0
    if spec in ("cwmb:MountainCar-v0", "cwmb:Acrobot-v1"):
        return done and steps < max_steps
    if spec == "cwmb:CliffWalking-v0":
        return done and ret > -50.0
    if spec == "autumn:QFSVC":
        return done
    if spec == "minatar:breakout":
        return ret >= 3.0
    if spec == "minatar:space_invaders":
        return ret >= 7.0
    return ret > 0.0


def _resolve_model(
    dirs: list[Path],
    spec: str,
    select: str = "mean",
    fit: list[dict] | None = None,
    kind: str = "disc",
    scales: dict | None = None,
    pool: bool = False,
    extra: list[dict] | None = None,
    max_samples: int | None = None,
) -> dict[str, Any] | None:
    """Resolve best T_fit model for `spec` across one or more probe dirs (later dirs override,
    or with `pool` all dirs form one candidate set). `extra` rows (transitions observed while
    acting) are appended to whichever fit buffer each dir is selected on."""
    chosen = None
    groups: list[Any] = [[d for d in dirs if (d / "envs").exists()]] if pool else dirs
    slug = spec.replace(":", "__").replace("/", "_")
    for d in groups:
        if not pool and not (d / "envs").exists():
            continue
        d_fit = fit or []
        if not pool:
            # Active-exploration probes collected part of T_fit themselves and store the buffer they saw.
            own = d / "fit" / f"{slug}.json"
            if own.exists():
                d_fit = json.loads(own.read_text())
        if extra:
            d_fit = list(d_fit) + list(extra)
        if select in ("effect", "effect_mdl", "effect_opt", "effect_prec_opt"):
            cand = select_effect_fit_code(
                d,
                spec,
                d_fit,
                kind=kind,
                scales=scales,
                mdl=(select in ("effect_mdl", "effect_opt", "effect_prec_opt")),
                optimism=(select in ("effect_opt", "effect_prec_opt")),
                outcome_precision=(select == "effect_prec_opt"),
                max_samples=max_samples,
            )
        else:
            cand = select_best_fit_code(d, spec)
        if cand is not None:
            chosen = cand
    return chosen


def _agg(spec: str, eps: list[dict[str, Any]], max_steps: int) -> dict[str, Any]:
    rets = [float(e["return"]) for e in eps]
    mean_r = sum(rets) / max(1, len(rets))
    var_r = sum((x - mean_r) ** 2 for x in rets) / max(1, len(rets))
    succ = sum(1 for e in eps if _episode_success(spec, e, max_steps)) / max(1, len(eps))
    div = sum(float(e["div_rate"]) for e in eps) / max(1, len(eps))
    steps = sum(int(e["steps"]) for e in eps) / max(1, len(eps))
    return {
        "n_episodes": len(eps),
        "mean_return": round(mean_r, 3),
        "std_return": round(math.sqrt(var_r), 3),
        "success_rate": round(succ, 3),
        "mean_div_rate": round(div, 4),
        "mean_steps": round(steps, 1),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", choices=sorted(BENCHMARKS), default="dev14")
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--model", action="append", default=[], help="label=dir1[,dir2] (later dir overrides earlier)")
    p.add_argument("--episodes", type=int, default=12, help="number of unseen fresh evaluation episodes per env")
    p.add_argument("--fit-episodes", type=int, default=8, help="fit episodes used to detect clock keys & scales")
    p.add_argument("--max-steps", type=int, default=100, help="max steps per episode for discrete envs")
    p.add_argument("--cont-max-steps", type=int, default=200, help="max steps per episode for continuous ODEs")
    p.add_argument("--max-nodes", type=int, default=900, help="BFS node budget per discrete replan")
    p.add_argument("--max-depth", type=int, default=35, help="BFS max depth per discrete replan")
    p.add_argument("--mpc-samples", type=int, default=64, help="shooting samples per continuous MPC replan")
    p.add_argument("--mpc-horizon", type=int, default=35, help="fine shooting horizon for continuous MPC")
    p.add_argument(
        "--select",
        choices=["mean", "effect", "effect_mdl", "effect_opt", "effect_prec_opt"],
        default="mean",
        help="T_fit selection rule: transition-averaged accuracy, effect-stratified accuracy, "
        "with shortest-program tie-breaks (effect_mdl), planner-optimism filtering (effect_opt), "
        "or precision-safe outcome accuracy + planner-optimism filtering (effect_prec_opt)",
    )
    p.add_argument("--pool", action="store_true", help="pool a model's dirs into one candidate set instead of overriding")
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="effect selectors: use only samples s0..s{N-1} of each probe dir (budget-matched pooling)",
    )
    p.add_argument("--oracle", action="store_true", help="also plan with the real simulator as the model (planner upper bound)")
    p.add_argument("--planner", choices=PLANNER_VERSIONS, default=PLANNER_VERSION)
    p.add_argument("--fallback-exec", type=int, default=1, help="v3: actions of a non-goal plan run before replanning")
    p.add_argument(
        "--online",
        action="store_true",
        help="re-select each model's candidates on T_fit plus the real transitions it has observed so far "
        "(across its evaluation episodes), before each episode and on prediction mismatches",
    )
    p.add_argument(
        "--online-every", type=int, default=8, help="min new observed transitions between mid-episode re-selections"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    models: list[tuple[str, list[Path]]] = []
    for item in args.model:
        if "=" not in item:
            raise ValueError(f"--model must be label=dir1[,dir2], got {item!r}")
        lbl, raw_dirs = item.split("=", 1)
        models.append((lbl.strip(), [Path(x.strip()) for x in raw_dirs.split(",") if x.strip()]))

    envs = args.env if args.env else list(BENCHMARKS[args.suite])
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    all_results: dict[str, Any] = {
        "planner_version": args.planner,
        "episodes": args.episodes,
        "envs": {},
    }

    for spec in envs:
        env, kind, fit, _fresh, _, _ = probe_buffers(spec, episodes=args.fit_episodes, steps=80)
        if not env.get("actions"):
            print(f"[control] skip {spec} (continuous-action env not supported by discrete-action planner)", flush=True)
            continue
        _, fresh_seeds = schema.fit_fresh_seeds(spec)
        eval_seeds = [int(s) for s in fresh_seeds[: args.episodes]]
        clock_keys = detect_clock_keys(fit) if kind == "disc" else frozenset()
        scales = field_scales(fit) if kind == "cont" else None
        ep_max_steps = args.cont_max_steps if kind == "cont" else args.max_steps

        env_rec: dict[str, Any] = {
            "kind": kind,
            "fit_env_steps": len(fit),
            "clock_keys": sorted(clock_keys),
            "eval_seeds": eval_seeds,
            "max_steps": ep_max_steps,
            "policies": {},
        }

        # 1. Random baseline
        rand_eps = [
            run_closed_loop_episode(
                env,
                sd,
                kind,
                policy="random",
                max_steps=ep_max_steps,
                rng_seed=1000 + i,
            )
            for i, sd in enumerate(eval_seeds)
        ]
        env_rec["policies"]["random"] = {"summary": _agg(spec, rand_eps, ep_max_steps), "episodes": rand_eps}

        if args.oracle:
            or_eps = [
                run_closed_loop_episode(
                    env,
                    sd,
                    kind,
                    policy="oracle",
                    env_factory=lambda: make_probe_env(spec),
                    clock_keys=clock_keys,
                    scales=scales,
                    max_steps=ep_max_steps,
                    max_nodes=args.max_nodes,
                    max_depth=args.max_depth,
                    mpc_samples=args.mpc_samples,
                    mpc_horizon=args.mpc_horizon,
                    rng_seed=2000 + i,
                    planner=args.planner,
                    fallback_exec=args.fallback_exec,
                )
                for i, sd in enumerate(eval_seeds)
            ]
            env_rec["policies"]["oracle"] = {"summary": _agg(spec, or_eps, ep_max_steps), "episodes": or_eps}

        # 2. Each synthesized WorldModel policy
        for lbl, dirs in models:
            cand = _resolve_model(
                dirs, spec, args.select, fit, kind, scales, pool=args.pool, max_samples=args.max_samples
            )
            if cand is None:
                continue
            seen: list[dict] = []
            state = {"code": cand["code"], "at": 0, "reselects": 0}

            def _reselect(force: bool = False) -> str | None:
                if not force and len(seen) - state["at"] < args.online_every:
                    return None
                state["at"] = len(seen)
                state["reselects"] += 1
                new = _resolve_model(
                    dirs, spec, args.select, fit, kind, scales, pool=args.pool, extra=seen,
                    max_samples=args.max_samples,
                )
                if new is None or new["code"] == state["code"]:
                    return None
                state["code"] = new["code"]
                return new["code"]

            wm_eps = []
            for i, sd in enumerate(eval_seeds):
                if args.online and seen:
                    _reselect(force=True)
                wm_eps.append(
                    run_closed_loop_episode(
                        env,
                        sd,
                        kind,
                        policy="wm",
                        wm_code=state["code"],
                        clock_keys=clock_keys,
                        scales=scales,
                        max_steps=ep_max_steps,
                        max_nodes=args.max_nodes,
                        max_depth=args.max_depth,
                        mpc_samples=args.mpc_samples,
                        mpc_horizon=args.mpc_horizon,
                        rng_seed=2000 + i,
                        planner=args.planner,
                        fallback_exec=args.fallback_exec,
                        record=seen if args.online else None,
                        on_mismatch=_reselect if args.online else None,
                    )
                )
            env_rec["policies"][lbl] = {
                "online_reselects": state["reselects"],
                "final_code_changed": state["code"] != cand["code"],
                "source_file": cand["source_file"],
                "fit_all_match": cand["fit_all_match"],
                "fit_state_match": cand["fit_state_match"],
                "fit_outcome_match": cand["fit_outcome_match"],
                "summary": _agg(spec, wm_eps, ep_max_steps),
                "episodes": wm_eps,
            }

        all_results["envs"][spec] = env_rec
        row_str = f"[control] {spec:38s} fit={len(fit):3d} | rand={env_rec['policies']['random']['summary']['mean_return']:7.2f} ({env_rec['policies']['random']['summary']['success_rate']:.0%})"
        for lbl in (["oracle"] if args.oracle else []) + [m[0] for m in models]:
            if lbl in env_rec["policies"]:
                sm = env_rec["policies"][lbl]["summary"]
                row_str += f" | {lbl}={sm['mean_return']:7.2f} ({sm['success_rate']:.0%}, div={sm['mean_div_rate']:.1%})"
        print(row_str, flush=True)

    all_results["seconds"] = round(time.time() - t0, 1)
    (args.out / "results.json").write_text(json.dumps(all_results, indent=2) + "\n")

    # Write clean markdown table
    model_labels = (["oracle"] if args.oracle else []) + [lbl for lbl, _ in models]
    hdr = ["env", "fit_steps", "random ret (succ)"] + [f"{lbl} ret (succ, div%)" for lbl in model_labels]
    lines = [
        f"# Closed-Loop World-Model Planning Evaluation ({args.planner})",
        "",
        f"Unseen fresh seeds per env: {args.episodes}. Candidates selected strictly by `T_fit` (zero test leakage).",
        "",
        "| " + " | ".join(hdr) + " |",
        "| " + " | ".join(["---"] * len(hdr)) + " |",
    ]
    succ_sums: dict[str, list[float]] = {"random": []}
    for lbl in model_labels:
        succ_sums[lbl] = []

    for spec in sorted(all_results["envs"]):
        er = all_results["envs"][spec]
        rs = er["policies"]["random"]["summary"]
        succ_sums["random"].append(rs["success_rate"])
        cells = [spec, str(er["fit_env_steps"]), f"{rs['mean_return']:.2f} ({rs['success_rate']:.0%})"]
        for lbl in model_labels:
            if lbl in er["policies"]:
                sm = er["policies"][lbl]["summary"]
                succ_sums[lbl].append(sm["success_rate"])
                cells.append(f"{sm['mean_return']:.2f} ({sm['success_rate']:.0%}, {sm['mean_div_rate']:.1%})")
            else:
                cells.append("-")
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    summary_parts = [f"random={sum(succ_sums['random'])/max(1,len(succ_sums['random'])):.1%}"]
    for lbl in model_labels:
        if succ_sums[lbl]:
            summary_parts.append(f"{lbl}={sum(succ_sums[lbl])/len(succ_sums[lbl]):.1%}")
    lines.append("Mean success rate across evaluated envs: " + ", ".join(summary_parts) + f". Elapsed: {all_results['seconds']}s.")
    report_text = "\n".join(lines) + "\n"
    (args.out / "report.md").write_text(report_text, encoding="utf-8")
    print("\n" + report_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
