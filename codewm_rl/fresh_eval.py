"""Student-side fit/fresh sets and the nontrivial verdict, matching the teacher loop.

T_fresh is 60 stratified transitions from a 300-transition pool on the fresh seed
half; a uniform draw of the same size is reported alongside. Repair
counterexamples come from T_fit only, so T_fresh never enters a prompt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from codewm_rl.constructor_task import all_envs, rollout, select  # noqa: E402
from codewm_rl.env_adapter import make  # noqa: E402
from codewm_rl.gate import CEX_FORMAT, GATE_VERSION, certified, evaluate  # noqa: E402
from codewm_rl.split_seeds import seed_halves  # noqa: E402
from codewm_rl.trivial_wm import trivial_best  # noqa: E402

FRESH_POOL = 300
FRESH_K = 60

# Full N=8 prompts over 3500 tokens on the RL split (runs/v2/e0/chain_only.json).
CHAIN_ONLY = {
    "MiniGrid-KeyCorridorS3R3-v0",
    "MiniGrid-MemoryS13-v0",
    "MiniGrid-ObstructedMaze-2Dl-v0",
    "MiniGrid-ObstructedMaze-2Dlhb-v0",
}


EPISODE_CAP = 40


def capped_rollout(env, seeds, n: int, action_seed: int, ep_cap: int = EPISODE_CAP):
    """Random actions, a new seed every `ep_cap` steps or at done, so one trace covers many layouts."""
    rng = np.random.default_rng(int(action_seed))
    out, idx, steps = [], 0, 0
    s = env["reset"](seed=int(seeds[0]))
    while len(out) < n:
        if env["actions"]:
            a = int(rng.integers(0, env["actions"]))
        else:
            a = [float(x) for x in np.clip(rng.uniform(-1, 1, size=env["dim"]), -1, 1)]
        ns, r, done = env["step"](a)
        out.append({"s": dict(s), "a": a, "next": dict(ns), "r": float(r),
                    "done": bool(done), "seed": int(seeds[idx])})
        steps += 1
        if done or steps >= ep_cap:
            idx = (idx + 1) % len(seeds)
            s = env["reset"](seed=int(seeds[idx]))
            steps = 0
        else:
            s = ns
    return out


def load_task(suite: str, name: str, split: str, n_fit: int, seed: int = 0,
              pool: int = FRESH_POOL, k: int = FRESH_K) -> dict:
    """Build env, T_fit, stratified and uniform T_fresh, and the best trivial result.

    `suite` is `game` (16-game API) or `minigrid` (env_adapter, v2 state).
    `seed` picks an index inside each seed half, so different seeds give
    different fit traces without leaving the split's range.
    """
    fit_seeds, fresh_seeds = seed_halves(split)
    i = int(seed) % len(fit_seeds)
    j = int(seed) % len(fresh_seeds)
    if suite == "game":
        env = all_envs()[name]
        t_fit = rollout(env, np.random.default_rng(fit_seeds[i]), n_fit)
        t_pool = rollout(env, np.random.default_rng(fresh_seeds[j]), pool)
        state_version = "game"
    elif suite == "minigrid":
        env = make("minigrid", name, state="v2")
        t_fit = capped_rollout(env, fit_seeds[i:] + fit_seeds[:i], n_fit, fit_seeds[i])
        t_pool = capped_rollout(env, fresh_seeds[j:] + fresh_seeds[:j], pool, fresh_seeds[j])
        state_version = env.get("state_version", "v2")
    else:
        raise ValueError(f"unknown suite {suite!r}")
    gate_kind = "disc" if env.get("actions") else "cont"
    rng = np.random.default_rng(int(seed))
    t_strat = select(t_pool, k, "stratified", rng)
    t_uni = select(t_pool, k, "uniform", rng)
    env_kind = "minigrid" if suite == "minigrid" else ("cont" if gate_kind == "cont" else "disc")
    tb = trivial_best(env_kind, t_fit, t_strat, gate_kind)
    return {
        "suite": suite, "name": name, "split": split, "seed": int(seed),
        "env": env, "fit": t_fit, "fresh_strat": t_strat, "fresh_uniform": t_uni,
        "gate_kind": gate_kind, "trivial": {"name": tb.get("name"), "all_match": tb.get("all_match"),
                                            "cert": bool(tb.get("cert"))},
        "state_version": state_version,
    }


def default_mode(task: dict, mode: str) -> str:
    if task["suite"] == "minigrid" and task["name"] in CHAIN_ONLY and mode == "full":
        return "chain"
    return mode


def verdict(code: str, task: dict) -> dict:
    """Gate the program on T_fit (for repair) and both fresh sets (for scoring)."""
    kind = task["gate_kind"]
    fit = evaluate(code, task["fit"], kind)
    strat = evaluate(code, task["fresh_strat"], kind)
    uni = evaluate(code, task["fresh_uniform"], kind)
    cert = certified(strat, kind)
    return {
        "compile_ok": bool(strat.get("compile_ok")),
        "cert_fit": float(fit["all_match"]),
        "cert_fresh_strat": float(strat["all_match"]),
        "cert_fresh_uniform": float(uni["all_match"]),
        "next_match_strat": float(strat["next_match"]),
        "certified": bool(cert),
        "trivial_best_all_match": task["trivial"]["all_match"],
        "nontrivial": bool(cert and not task["trivial"]["cert"]),
        "fit_counterexamples": fit.get("counterexamples") or [],
        "score_strat": float(strat.get("score", 0.0)),
        "gate_version": GATE_VERSION,
        "cex_format": CEX_FORMAT,
    }
