"""Cross-domain structured environment adapters for the general Python probe.

All 6 probe environments are 100% deterministic, have zero overlap with the test
split, and use no domain-specific prelude:
  - Arcade / discrete physics: game:pong, lite:breakout
  - Gathering & crafting:      lite:craft
  - Grid physics (no prelude): minigrid:MiniGrid-UnlockPickup-v0
  - Compositional language:    minigrid:BabyAI-OpenDoorsOrderN2-v0,
                               minigrid:BabyAI-GoToLocal-v0
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from codewm_rl.envs.lite_games import LiteBreakout, LiteCraft
from codewm_rl.event_policy import POLICY_VERSION_2, collect_events
from codewm_rl.ext_envs import EXT6_ENVS, make_ext_env
from codewm_rl.gate import evaluate

PROBE_ENVS: list[str] = [
    "game:pong",
    "lite:breakout",
    "lite:craft",
    "minigrid:MiniGrid-UnlockPickup-v0",
    "minigrid:BabyAI-OpenDoorsOrderN2-v0",
    "minigrid:BabyAI-GoToLocal-v0",
]

# 14-environment cross-domain held-out dev benchmark (strictly disjoint from
# configs/split.yaml `test` and `coldstart` splits). Covers 5 distinct domains:
# arcade physics, crafting, CWMB tabular + continuous ODEs, MiniGrid rl, BabyAI.
DEV14_ENVS: list[str] = [
    "game:pong",
    "lite:breakout",
    "lite:craft",
    "cwmb:CliffWalking-v0",
    "cwmb:Taxi-v3",
    "cwmb:CartPole-v1",
    "cwmb:MountainCar-v0",
    "minigrid:MiniGrid-UnlockPickup-v0",
    "minigrid:MiniGrid-Fetch-6x6-N2-v0",
    "minigrid:MiniGrid-RedBlueDoors-6x6-v0",
    "minigrid:MiniGrid-PutNear-6x6-N2-v0",
    "minigrid:BabyAI-OpenDoorsOrderN2-v0",
    "minigrid:BabyAI-GoToLocal-v0",
    "minigrid:BabyAI-PickupLoc-v0",
]

# 12 diverse TRAINING-ONLY environments from configs/split.yaml `coldstart` split
# (strictly disjoint from `rl`, `rl_val`, `test`, and `dev14`).
COLDSTART12_ENVS: list[str] = [
    "minigrid:MiniGrid-Empty-6x6-v0",
    "minigrid:MiniGrid-LavaGapS7-v0",
    "minigrid:MiniGrid-DistShift1-v0",
    "minigrid:MiniGrid-DoorKey-16x16-v0",
    "minigrid:MiniGrid-GoToDoor-6x6-v0",
    "minigrid:MiniGrid-GoToObject-6x6-N2-v0",
    "minigrid:MiniGrid-KeyCorridorS3R1-v0",
    "minigrid:MiniGrid-LockedRoom-v0",
    "minigrid:MiniGrid-MemoryS9-v0",
    "minigrid:MiniGrid-PutNear-8x8-N3-v0",
    "minigrid:MiniGrid-SimpleCrossingS9N2-v0",
    "minigrid:MiniGrid-Unlock-v0",
]

def load_coldstart_minigrid_envs(deterministic_only: bool = True, hard_only: bool = False) -> list[str]:
    """Load training-only `coldstart` MiniGrid env specs from `configs/split.yaml`.

    Strictly disjoint from `rl`, `rl_val`, `dev14`, and `test`. When `deterministic_only`
    is True, filters out stochastic `Dynamic-Obstacles` envs (whose moving balls cannot
    be matched 1.000 by a deterministic StateModel). When `hard_only` is True, also
    drops trivial empty/lava/crossing grids already solved 100% by SFT.
    """
    import yaml

    cfg = yaml.safe_load((REPO / "configs" / "split.yaml").read_text())
    names = cfg["splits"]["coldstart"]["minigrid"]
    if deterministic_only:
        names = [n for n in names if "Dynamic-Obstacles" not in n]
    if hard_only:
        trivial = ("Empty-", "DistShift", "LavaGap", "SimpleCrossing", "LavaCrossing")
        names = [n for n in names if not any(t in n for t in trivial)]
    return [f"minigrid:{n}" for n in names]


def training_minigrid_envs() -> list[str]:
    """Deterministic `coldstart` + `rl` MiniGrid envs that belong to no evaluation suite."""
    import yaml

    cfg = yaml.safe_load((REPO / "configs" / "split.yaml").read_text())
    names = cfg["splits"]["coldstart"]["minigrid"] + cfg["splits"]["rl"]["minigrid"]
    heldout = {s for name, suite in BENCHMARKS.items() if name != "coldstart12" for s in suite}
    out: list[str] = []
    for n in names:
        spec = f"minigrid:{n}"
        if "Dynamic-Obstacles" not in n and spec not in heldout and spec not in out:
            out.append(spec)
    return out


# Real arcade/ODE games used by no evaluation suite. `game:cartpole`, `game:breakout` and
# `game:swingup` are excluded because CartPole-v1, lite:breakout and game:pendulum are held out.
GAME_TRAIN_ENVS: list[str] = [
    "game:duffing",
    "game:vanderpol",
    "game:bounce",
    "game:reacher",
    "game:invaders",
    "game:maze",
]

_TRIVIAL_MINIGRID = ("Empty-", "DistShift", "LavaGap", "SimpleCrossing", "LavaCrossing")


# Games where SFT-v3 groups show reward spread. The continuous ones (duffing, vanderpol,
# reacher, bounce) sit at the reward floor for every candidate, so they only add noise updates.
LEARNABLE_GAME_TRAIN_ENVS: list[str] = ["game:maze", "game:invaders"]


def broad_training_pools() -> dict[str, list[str]]:
    """Domain-grouped real training envs: non-trivial `coldstart` + `rl` MiniGrid and the games."""
    minigrid = [s for s in training_minigrid_envs() if not any(t in s for t in _TRIVIAL_MINIGRID)]
    return {"minigrid": minigrid, "game": list(GAME_TRAIN_ENVS)}


# 16-environment zero-leakage cross-domain FINAL TEST benchmark (strictly disjoint
# from `dev14`, `coldstart`, `rl`, and `rl_val`). Covers 4 unseen arcade games,
# 3 unseen continuous ODEs, 6 official `configs/split.yaml` `test` MiniGrid envs,
# and 3 unseen BabyAI compositional-language envs.
TEST16_ENVS: list[str] = [
    "game:catch",
    "game:flappy",
    "game:snake",
    "game:freeway",
    "cwmb:Acrobot-v1",
    "game:pendulum",
    "game:spring",
    "minigrid:MiniGrid-DoorKey-6x6-v0",
    "minigrid:MiniGrid-Empty-Random-6x6-v0",
    "minigrid:MiniGrid-LavaGapS5-v0",
    "minigrid:MiniGrid-GoToObject-8x8-N2-v0",
    "minigrid:MiniGrid-MultiRoom-N2-S4-v0",
    "minigrid:MiniGrid-ObstructedMaze-1Dlh-v0",
    "minigrid:BabyAI-ActionObjDoor-v0",
    "minigrid:BabyAI-FindObjS5-v0",
    "minigrid:BabyAI-GoToObjDoor-v0",
]


def load_test_minigrid_envs(deterministic_only: bool = True) -> list[str]:
    """Load official `test` MiniGrid env specs from `configs/split.yaml`."""
    import yaml

    cfg = yaml.safe_load((REPO / "configs" / "split.yaml").read_text())
    names = cfg["splits"]["test"]["minigrid"]
    if deterministic_only:
        names = [n for n in names if "Dynamic-Obstacles" not in n]
    return [f"minigrid:{n}" for n in names]


CWMB9_ENVS: list[str] = [
    "cwmb:CliffWalking-v0",
    "cwmb:Taxi-v3",
    "cwmb:CartPole-v1",
    "cwmb:MountainCar-v0",
    "cwmb:Acrobot-v1",
    "cwmb:Pendulum-v1",
    "cwmb:MountainCarContinuous-v0",
    "cwmb:InvertedPendulum-v4",
    "cwmb:InvertedDoublePendulum-v4",
]

# Strictly untouched 6-environment interactive confirmation suite (disjoint from
# coldstart, dev14, test16, and cwmb9; added post-design to rule out adaptive reuse).
CONFIRM6_ENVS: list[str] = [
    "minigrid:BabyAI-Pickup-v0",
    "minigrid:BabyAI-PutNextLocalS5N3-v0",
    "minigrid:BabyAI-OpenDoor-v0",
    "minigrid:BabyAI-Unlock-v0",
    "minigrid:BabyAI-UnblockPickup-v0",
    "minigrid:BabyAI-KeyCorridorS3R2-v0",
]

# Pre-registered held-out suite frozen before the plannability-reward work (see
# configs/heldout_fresh10.yaml). Disjoint from every configs/split.yaml split and every
# suite above. Do not evaluate on it until the method and selection rule are final.
FRESH10_ENVS: list[str] = [
    "minigrid:BabyAI-GoToRedBallGrey-v0",
    "minigrid:BabyAI-GoToLocalS6N4-v0",
    "minigrid:BabyAI-GoToObjS6-v1",
    "minigrid:BabyAI-PickupDist-v0",
    "minigrid:BabyAI-OpenRedDoor-v0",
    "minigrid:BabyAI-OpenDoorColor-v0",
    "minigrid:BabyAI-OpenTwoDoors-v0",
    "minigrid:BabyAI-UnlockLocal-v0",
    "minigrid:BabyAI-KeyInBox-v0",
    "minigrid:BabyAI-PutNextS5N2-v0",
]

BENCHMARKS: dict[str, list[str]] = {
    "probe6": PROBE_ENVS,
    "dev14": DEV14_ENVS,
    "coldstart12": COLDSTART12_ENVS,
    "test16": TEST16_ENVS,
    "test_minigrid": load_test_minigrid_envs(deterministic_only=True),
    "cwmb9": CWMB9_ENVS,
    "confirm6": CONFIRM6_ENVS,
    "fresh10": FRESH10_ENVS,
    "ext6": EXT6_ENVS,
}


def _make_lite_breakout() -> dict[str, Any]:
    e = LiteBreakout()

    def _state() -> dict[str, Any]:
        return {
            "px": int(e.px),
            "bx": int(e.bx),
            "by": int(e.by),
            "vy": int(e.vy),
            "bricks": [int(v) for v in e.bricks.tolist()],
            "t": int(e.t),
        }

    def reset(seed=None):
        e.reset(seed=0 if seed is None else int(seed))
        return _state()

    def step(a):
        _, r, d, _ = e.step(int(a))
        return _state(), float(r), bool(d)

    return {
        "reset": reset,
        "step": step,
        "actions": 3,
        "spec": (
            "LiteBreakout: 1D breakout on an 8x8 board (width=8, height=8). "
            "Actions: 0=left, 1=stay, 2=right. Paddle at px on bottom row (y=7); "
            "ball at (bx, by) moves vertically by vy each step; top row (y=0) has 8 bricks (1=intact, 0=broken). "
            "Episode ends on miss, clearing all bricks, or t>=40."
        ),
        "family": "lite",
        "seeded": True,
    }


def _make_lite_craft() -> dict[str, Any]:
    e = LiteCraft()

    def _state() -> dict[str, Any]:
        rows = []
        for y in range(e.n):
            chars = []
            for x in range(e.n):
                w = int(e.wood[y, x])
                st = int(e.stone[y, x])
                chars.append("B" if (w and st) else ("W" if w else ("S" if st else ".")))
            rows.append("".join(chars))
        return {
            "ax": int(e.ax),
            "ay": int(e.ay),
            "grid": rows,
            "inv_wood": int(e.inv_wood),
            "inv_stone": int(e.inv_stone),
            "table": int(e.table),
            "t": int(e.t),
        }

    def reset(seed=None):
        e.reset(seed=0 if seed is None else int(seed))
        return _state()

    def step(a):
        _, r, d, _ = e.step(int(a))
        return _state(), float(r), bool(d)

    return {
        "reset": reset,
        "step": step,
        "actions": 6,
        "spec": (
            "LiteCraft: 8x8 resource gathering and crafting grid. "
            "Actions: 0=up, 1=down, 2=left, 3=right, 4=collect, 5=craft. "
            "grid cell legend: '.'=empty, 'W'=wood, 'S'=stone, 'B'=both wood and stone. "
            "Agent at (ax, ay) collects wood/stone from its cell and can craft a table using wood. "
            "Max steps 80."
        ),
        "family": "lite",
        "seeded": True,
    }


def make_probe_env(spec: str) -> dict[str, Any]:
    if spec == "lite:breakout":
        return _make_lite_breakout()
    if spec == "lite:craft":
        return _make_lite_craft()
    if spec.startswith(("autumn:", "minatar:", "pddl:")):
        return make_ext_env(spec)
    import deepseek_code_wm_real as cw
    import dsl_pilot

    env = cw.make_env(spec, state="v2")
    if spec.startswith("minigrid:"):
        env = dict(env, spec=env["spec"] + dsl_pilot.SPEC_NOTES["v2.1"])
    return env


def probe_buffers(spec: str, episodes: int = 8, steps: int = 80, seed_offset: int = 0):
    """Collect (env, kind, fit, fresh, fit_seeds, fresh_seeds) deterministically."""
    import schema_code_wm_281 as schema

    env = make_probe_env(spec)
    fit_seeds, fresh_seeds = schema.fit_fresh_seeds(spec)
    if seed_offset > 0:
        max_start = max(0, len(fit_seeds) - episodes)
        off = min(int(seed_offset), max_start)
        fit_slice = fit_seeds[off : off + episodes]
    else:
        fit_slice = fit_seeds[:episodes]
    rng = np.random.default_rng(seed_offset)
    if spec.startswith("minigrid:"):
        fit = collect_events(env, rng, fit_slice, steps, version=POLICY_VERSION_2)
        fresh = collect_events(env, rng, fresh_seeds[:episodes], steps, version=POLICY_VERSION_2)
    else:
        fit = schema.collect_seeded(env, rng, fit_slice, steps)
        # For non-MiniGrid games, evaluate fresh on all 40 disjoint fresh seeds for a strong gate
        fresh = schema.collect_seeded(env, rng, fresh_seeds[:40], steps)
    state_is_cont = any(
        isinstance(v, float) and not isinstance(v, bool)
        for r in fit[:1]
        for v in r["s"].values()
    )
    kind = "cont" if (not env["actions"] or env.get("state_kind") == "cont" or state_is_cont) else "disc"
    return env, kind, fit, fresh, fit_slice, fresh_seeds[: (episodes if spec.startswith("minigrid:") else 40)]


def probe_hard_gate(
    spec: str,
    code: str,
    kind: str,
    fresh: list[dict],
    steps: int = 80,
    scales: dict | None = None,
) -> dict[str, Any]:
    """Run fresh gate plus MiniGrid events-v3 hard gate (40 seeds x 3) when applicable."""
    fresh_res = evaluate(code, fresh, kind, scales=scales)
    out = {
        "fresh_all_match": float(fresh_res["all_match"]),
        "fresh_next_match": float(fresh_res["next_match"]),
        "fresh_reward_match": float(fresh_res["reward_match"]),
        "fresh_done_match": float(fresh_res["done_match"]),
        "fresh_field_match": fresh_res.get("field_match", {}),
        "fresh_cert": bool(fresh_res["cert"]),
        "fresh_counterexamples": fresh_res.get("counterexamples", [])[:4],
    }
    if spec.startswith("minigrid:") and kind == "disc":
        import regate

        h_rows = regate.hard_fresh(spec, "events3", 40, steps, "v2.1", 3)
        h_res = evaluate(code, h_rows, kind)
        out["hard_all_match"] = float(h_res["all_match"])
        out["hard_next_match"] = float(h_res["next_match"])
        out["hard_reward_match"] = float(h_res["reward_match"])
        out["hard_done_match"] = float(h_res["done_match"])
        out["hard_cert"] = bool(fresh_res["cert"] and h_res["cert"])
        out["hard_counterexamples"] = h_res.get("counterexamples", [])[:4]
    else:
        out["hard_all_match"] = out["fresh_all_match"]
        out["hard_next_match"] = out["fresh_next_match"]
        out["hard_reward_match"] = out["fresh_reward_match"]
        out["hard_done_match"] = out["fresh_done_match"]
        out["hard_cert"] = out["fresh_cert"]
        out["hard_counterexamples"] = out["fresh_counterexamples"]
    return out
