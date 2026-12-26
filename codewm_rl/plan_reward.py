"""Plannability reward for StateModel GRPO on training environments.

A candidate `StateModel` f is paired with a reference `OutcomeModel` g_ref and the
pair drives the same closed-loop planner used at evaluation time
(`codewm_rl.wm_planner.run_closed_loop_episode`) in the real training env on a few
training-split seeds that are disjoint from the `T_fit` seeds shown in the prompt.

  - Procedural worlds: g_ref is the generator's ground-truth OutcomeModel and the
    score is the return normalized between a random policy and the planner driven by
    the ground-truth (StateModel, OutcomeModel) pair, clipped to [0, 1].
  - Real coldstart envs: g_ref is a cached SFT OutcomeModel validated on training
    seeds (`scripts/build_plan_refs.py`) and the score is the success rate (return > 0).

Episodes run in forked worker processes so the GPU process only waits on CPU planning.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

from codewm_rl.factored_py import combine_factored_code
from codewm_rl.wm_planner import detect_clock_keys, run_closed_loop_episode

PLAN_REWARD_VERSION = "plan-reward-v1"

_JOBS: list[dict[str, Any]] = []


def load_plan_refs(path: Path | None) -> dict[str, str]:
    """Map coldstart env spec -> reference OutcomeModel code (empty if no file)."""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text())
    return {spec: rec["outcome_code"] for spec, rec in data.get("envs", {}).items() if rec.get("outcome_code")}


def _run_job(i: int) -> dict[str, Any]:
    job = _JOBS[i]
    try:
        ep = run_closed_loop_episode(
            job["env"],
            job["seed"],
            "disc",
            policy=job["policy"],
            wm_code=job.get("code"),
            clock_keys=job["clock_keys"],
            max_steps=job["max_steps"],
            max_nodes=job["max_nodes"],
            max_depth=job["max_depth"],
            rng_seed=job["rng_seed"],
        )
        return {"return": float(ep["return"]), "ok": True}
    except Exception:
        return {"return": 0.0, "ok": False}


def _run_jobs(jobs: list[dict[str, Any]], workers: int, timeout: float) -> list[dict[str, Any]]:
    global _JOBS
    if not jobs:
        return []
    _JOBS = jobs
    try:
        if workers <= 1:
            return [_run_job(i) for i in range(len(jobs))]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(workers, len(jobs))) as pool:
            res = pool.map_async(_run_job, range(len(jobs)), chunksize=1)
            return res.get(timeout=timeout)
    except mp.TimeoutError:
        return [{"return": 0.0, "ok": False} for _ in jobs]
    finally:
        _JOBS = []


def _code_key(code: str) -> str:
    return hashlib.sha1(code.encode("utf-8", "replace")).hexdigest()


class PlanScorer:
    """Scores StateModel candidates of one task by closed-loop planning in the real env."""

    def __init__(
        self,
        *,
        n_seeds: int = 3,
        max_steps: int = 80,
        max_nodes: int = 700,
        max_depth: int = 30,
        workers: int = 6,
        timeout: float = 900.0,
        gate: float = 0.3,
    ) -> None:
        self.n_seeds = n_seeds
        self.max_steps = max_steps
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.workers = workers
        self.timeout = timeout
        self.gate = gate

    def _job(self, env: dict, seed: int, policy: str, code: str | None, clock_keys, rng_seed: int, max_steps: int) -> dict:
        return {
            "env": env,
            "seed": int(seed),
            "policy": policy,
            "code": code,
            "clock_keys": clock_keys,
            "max_steps": max_steps,
            "max_nodes": self.max_nodes,
            "max_depth": self.max_depth,
            "rng_seed": rng_seed,
        }

    def prepare(self, task: dict[str, Any]) -> dict[str, Any] | None:
        """Attach reference baselines to `task["plan"]`; None if the task carries no plan signal."""
        plan = task.get("plan")
        if not plan or task.get("kind") != "disc" or not plan.get("env", {}).get("actions"):
            return None
        if "ready" in plan:
            return plan if plan["ready"] else None
        clock_keys = detect_clock_keys(task["fit"])
        plan["clock_keys"] = clock_keys
        max_steps = min(self.max_steps, int(plan.get("max_steps") or self.max_steps))
        plan["max_steps_eff"] = max_steps
        seeds = list(plan["seeds"])[: self.n_seeds]
        plan["seeds"] = seeds
        if plan["mode"] == "normalized":
            ref_code = combine_factored_code(plan["ref_state_code"], plan["ref_outcome_code"])
            jobs = [self._job(plan["env"], sd, "random", None, clock_keys, 1000 + j, max_steps) for j, sd in enumerate(seeds)]
            jobs += [self._job(plan["env"], sd, "wm", ref_code, clock_keys, 2000 + j, max_steps) for j, sd in enumerate(seeds)]
            out = _run_jobs(jobs, self.workers, self.timeout)
            n = len(seeds)
            plan["rand"] = [o["return"] for o in out[:n]]
            plan["oracle"] = [o["return"] for o in out[n:]]
            gaps = [o - r for o, r in zip(plan["oracle"], plan["rand"])]
            plan["ready"] = any(g > 1e-6 for g in gaps)
        else:
            plan["ready"] = True
        return plan if plan["ready"] else None

    def score(self, task: dict[str, Any], scored: list[dict[str, Any]]) -> list[float | None]:
        """Plannability in [0, 1] for each scored StateModel candidate (None = not planned)."""
        plan = self.prepare(task)
        if plan is None:
            return [None] * len(scored)
        uniq: dict[str, str] = {}
        for sc in scored:
            if sc.get("compile_ok") and float(sc.get("match_basis", 0.0)) >= self.gate and sc.get("code"):
                uniq.setdefault(_code_key(sc["code"]), sc["code"])
        keys = list(uniq)
        jobs = []
        for k in keys:
            code = combine_factored_code(uniq[k], plan["ref_outcome_code"])
            for j, sd in enumerate(plan["seeds"]):
                jobs.append(self._job(plan["env"], sd, "wm", code, plan["clock_keys"], 2000 + j, plan["max_steps_eff"]))
        out = _run_jobs(jobs, self.workers, self.timeout)
        n = len(plan["seeds"])
        per_code: dict[str, float] = {}
        for ci, k in enumerate(keys):
            rets = [o["return"] for o in out[ci * n : (ci + 1) * n]]
            if plan["mode"] == "normalized":
                vals = []
                for r, lo, hi in zip(rets, plan["rand"], plan["oracle"]):
                    if hi - lo > 1e-6:
                        vals.append(min(1.0, max(0.0, (r - lo) / (hi - lo))))
                per_code[k] = sum(vals) / len(vals) if vals else 0.0
            else:
                per_code[k] = sum(1.0 for r in rets if r > 0.0) / max(1, len(rets))
        res: list[float | None] = []
        for sc in scored:
            if not sc.get("compile_ok") or not sc.get("code"):
                res.append(0.0)
                continue
            res.append(per_code.get(_code_key(sc["code"]), 0.0))
        return res


def apply_plan_reward(scored: list[dict[str, Any]], plan_scores: list[float | None], weight: float) -> None:
    """Add `weight * plannability` to each candidate's reward in place."""
    for sc, ps in zip(scored, plan_scores):
        sc["plan"] = ps
        if ps is not None:
            sc["reward"] = round(float(sc["reward"]) + weight * float(ps), 6)
