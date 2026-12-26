"""Unit tests for dev14 split hygiene, proc-py-v2 worlds, verifiable RL reward, and SFT export."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from codewm_rl.cont_param_fit import fit_state_constants
from codewm_rl.factored_py import combine_factored_code, eval_outcome_phase, eval_state_phase
from codewm_rl.gate import field_scales
from codewm_rl.probe_envs import (
    BENCHMARKS,
    COLDSTART12_ENVS,
    DEV14_ENVS,
    TEST16_ENVS,
    load_coldstart_minigrid_envs,
    load_test_minigrid_envs,
)
from codewm_rl.wm_planner import detect_clock_keys, run_closed_loop_episode
from codewm_rl.proc_py_v2 import FAMILIES_V2, sample_world_v2
from codewm_rl.proc_py_worlds import BANNED_SUBSTRINGS, collect_world_episodes
from codewm_rl.py_rl_reward import (
    grpo_advantages,
    normalize_python_ast,
    score_outcome_candidate,
    score_state_candidate,
)

REPO = Path(__file__).resolve().parents[1]


def test_benchmark_split_hygiene():
    splits = yaml.safe_load((REPO / "configs" / "split.yaml").read_text())["splits"]
    test_specs = {
        f"{fam}:{name}"
        for fam, names in (splits.get("test") or {}).items()
        for name in (names or [])
    }
    cold_specs = {
        f"{fam}:{name}"
        for fam, names in (splits.get("coldstart") or {}).items()
        for name in (names or [])
    }
    rl_specs = {
        f"{fam}:{name}"
        for split_name in ("rl", "rl_val")
        for fam, names in (splits.get(split_name) or {}).items()
        for name in (names or [])
    }

    assert set(DEV14_ENVS).isdisjoint(test_specs), "dev14 leaked test split"
    assert set(DEV14_ENVS).isdisjoint(cold_specs), "dev14 leaked coldstart split"
    assert set(COLDSTART12_ENVS).issubset(cold_specs), "coldstart12 must come strictly from coldstart split"
    assert set(COLDSTART12_ENVS).isdisjoint(test_specs | rl_specs | set(DEV14_ENVS))
    all_cs34 = load_coldstart_minigrid_envs(deterministic_only=True)
    assert len(all_cs34) == 34
    assert set(all_cs34).issubset(cold_specs)
    assert set(all_cs34).isdisjoint(test_specs | rl_specs | set(DEV14_ENVS))
    hard_cs24 = load_coldstart_minigrid_envs(deterministic_only=True, hard_only=True)
    assert len(hard_cs24) == 24
    assert set(hard_cs24).issubset(set(all_cs34))
    assert set(TEST16_ENVS).isdisjoint(set(DEV14_ENVS) | cold_specs | rl_specs), "test16 leaked train/dev splits"
    test_mg = load_test_minigrid_envs(deterministic_only=True)
    assert len(test_mg) == 15
    assert set(test_mg).issubset(test_specs)
    assert set(test_mg).isdisjoint(set(DEV14_ENVS) | cold_specs | rl_specs)
    assert set(BENCHMARKS) == {
        "probe6", "dev14", "coldstart12", "test16", "test_minigrid", "cwmb9", "confirm6", "fresh10", "ext6"
    }
    eval_specs = {e for k, v in BENCHMARKS.items() if k != "coldstart12" for e in v}
    distill = [
        ln.strip()
        for ln in (Path(__file__).resolve().parents[1] / "configs" / "distill_envs_v4.txt").read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    assert len(distill) == len(set(distill))
    assert set(distill).isdisjoint(eval_specs | test_specs | rl_specs), "distillation envs leaked eval/rl splits"


def test_proc_py_v2_self_verify_and_no_banned_phrases():
    for fam in FAMILIES_V2:
        for seed in range(6):
            w = sample_world_v2(fam, seed)
            fit = collect_world_episodes(w, list(range(6)), steps=w.env.get("max_steps", 50), rng_seed=seed + 1)
            assert len(fit) >= 6
            kind = w.env.get("state_kind", "disc")
            scales = field_scales(fit) if kind == "cont" else None
            rs = eval_state_phase(w.state_code, fit, kind=kind, scales=scales)
            ro = eval_outcome_phase(w.state_code, w.outcome_code, fit, kind=kind, scales=scales)
            assert rs["compile_ok"] and rs["next_match"] == 1.0, (w.world_id, rs)
            assert ro["compile_ok"] and ro["e2e_all_match"] == 1.0, (w.world_id, ro)
            for row in fit[:12]:
                task = str(row["s"].get("task", "")).lower()
                for banned in BANNED_SUBSTRINGS:
                    assert banned not in task


def test_py_rl_reward_and_grpo_advantages():
    w = sample_world_v2("encoded_state", 3)
    fit = collect_world_episodes(w, list(range(4)), steps=25, rng_seed=7)

    exact = score_state_candidate(f"```python\n{w.state_code}\n```", fit, kind="disc")
    assert exact["compile_ok"] and exact["exact"]
    assert exact["reward"] == 1.0

    trunc = score_state_candidate(f"```python\n{w.state_code}\n```", fit, kind="disc", truncated=True)
    assert trunc["reward"] < exact["reward"]

    broken_code = "class StateModel:\n    def predict_state(self, state, action):\n        return dict(state)\n"
    partial = score_state_candidate(broken_code, fit, kind="disc")
    bad = score_state_candidate("not valid python {{{", fit, kind="disc")
    assert exact["reward"] > partial["reward"] > bad["reward"]

    # Turn-2 verbatim copy (even with added comment/whitespace) gets penalized
    copied_txt = f"```python\n# comment\n{broken_code}\n```"
    assert normalize_python_ast(copied_txt) == normalize_python_ast(broken_code)
    t2_copy = score_state_candidate(
        copied_txt, fit, kind="disc", prev_code=broken_code, prev_match=partial["next_match"]
    )
    assert t2_copy["copied"] is True
    assert t2_copy["reward"] < partial["reward"]

    # Turn-2 exact fix gets improvement bonus on top of 1.0
    t2_fix = score_state_candidate(
        w.state_code, fit, kind="disc", prev_code=broken_code, prev_match=partial["next_match"]
    )
    assert t2_fix["copied"] is False
    assert t2_fix["delta"] > 0
    assert t2_fix["reward"] > exact["reward"]

    # Phase B exact verification (both with locked state_code and oracle-only state_code=None)
    b_exact = score_outcome_candidate(w.state_code, w.outcome_code, fit, kind="disc")
    assert b_exact["compile_ok"] and b_exact["exact"] and b_exact["reward"] == 1.0
    b_oracle = score_outcome_candidate(None, w.outcome_code, fit, kind="disc")
    assert b_oracle["compile_ok"] and b_oracle["exact"] and b_oracle["reward"] == 1.0

    # GRPO advantages
    assert grpo_advantages([0.5, 0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0, 0.0]
    advs = grpo_advantages([0.0, 0.5, 1.0, 1.0])
    assert abs(sum(advs)) < 1e-6
    assert advs[0] < 0 < advs[2] == advs[3]


def test_cont_param_fit_recovers_nonlinear_ode_constants():
    import math

    # True MountainCar-like cosine hill ODE: v' = v + u*0.001 - 0.0025*cos(3*p), p' = p + v'
    def _true_step(s, a):
        u = {0: -1.0, 1: 0.0, 2: 1.0}[a]
        nv = max(-0.07, min(0.07, s["v"] + u * 0.001 - 0.0025 * math.cos(3.0 * s["p"])))
        np_ = max(-1.2, min(0.6, s["p"] + nv))
        if np_ <= -1.2 and nv < 0.0:
            nv = 0.0
        return {"p": np_, "v": nv}

    rows = []
    s = {"p": -0.5, "v": 0.0}
    for i in range(60):
        a = (i * 7) % 3
        ns = _true_step(s, a)
        rows.append({"s": dict(s), "a": a, "next": dict(ns), "r": -1.0, "done": False, "ep": 0, "t": i})
        s = ns
    scales = field_scales(rows)

    # Approximate LLM candidate with wrong constants AND wrong action map signs
    approx_code = """
import math

class StateModel:
    def predict_state(self, state, action):
        p = float(state['p'])
        v = float(state['v'])
        u = {0: 0.0, 1: -1.0, 2: 1.0}.get(action, 0.0)
        nv = v + u * 0.002 - 0.002 * math.cos(2.0 * p)
        nv = max(-0.07, min(0.07, nv))
        np_ = p + nv
        np_ = max(-1.2, min(0.6, np_))
        if np_ <= -1.2 and nv < 0.0:
            nv = 0.0
        return {'p': np_, 'v': nv}
""".strip()

    orig = eval_state_phase(approx_code, rows, kind="cont", scales=scales)
    assert orig["next_match"] < 0.3

    fitted_code, info = fit_state_constants(approx_code, rows, scales=scales)
    assert info["fitted"] is True
    assert info["fitted_match"] == 1.0
    after = eval_state_phase(fitted_code, rows, kind="cont", scales=scales)
    assert after["compile_ok"] and after["next_match"] == 1.0

    # Reward helper with cont_param_fit=True scores the fitted candidate as exact
    scored = score_state_candidate(approx_code, rows, kind="cont", scales=scales, cont_param_fit=True)
    assert scored["exact"] is True and scored["fitted"] is True and scored["reward"] == 1.0


def test_macro_action_reward_penalizes_rare_action_noop_shortcut():
    # Action 0 occurs 90% of the time (x += 1); rare action 1 occurs 10% (flag = 1).
    rows = []
    for i in range(40):
        a = 1 if (i % 10 == 0) else 0
        s = {"x": i, "flag": 0}
        ns = {"x": i + (1 if a == 0 else 0), "flag": 1 if a == 1 else 0}
        rows.append({"s": s, "a": a, "next": ns, "r": 0.0, "done": False, "ep": 0, "t": i})

    lazy_noop = (
        "class StateModel:\n"
        "    def predict_state(self, state, action):\n"
        "        ns = dict(state)\n"
        "        if action == 0:\n"
        "            ns['x'] += 1\n"
        "        return ns\n"
    )
    handles_both_with_1_miss = (
        "class StateModel:\n"
        "    def predict_state(self, state, action):\n"
        "        ns = dict(state)\n"
        "        if action == 0:\n"
        "            ns['x'] += 1\n"
        "        elif action == 1 and state['x'] > 0:\n"
        "            ns['flag'] = 1\n"
        "        return ns\n"
    )
    r_lazy = score_state_candidate(lazy_noop, rows, kind="disc")
    r_real = score_state_candidate(handles_both_with_1_miss, rows, kind="disc")
    assert r_lazy["macro_action_match"] == 0.5
    assert r_real["macro_action_match"] > 0.85
    assert r_real["reward"] > r_lazy["reward"] + 0.10


def test_closed_loop_wm_planner_solves_unseen_seed():
    w = sample_world_v2("comp_grid", 4)
    fit = collect_world_episodes(w, [0, 1, 2], steps=25, rng_seed=0)
    clocks = detect_clock_keys(fit)
    assert len(clocks) >= 1
    comb = combine_factored_code(w.state_code, w.outcome_code)
    ep = run_closed_loop_episode(
        w.env,
        seed=999,
        kind="disc",
        policy="wm",
        wm_code=comb,
        clock_keys=clocks,
        max_steps=40,
        max_nodes=800,
        max_depth=25,
    )
    assert ep["wm_compiled"] is True
    assert ep["divergences"] == 0
    assert ep["return"] > 0.0


def test_oracle_planner_replays_real_simulator():
    w = sample_world_v2("comp_grid", 4)
    fit = collect_world_episodes(w, [0, 1, 2], steps=25, rng_seed=0)
    ep = run_closed_loop_episode(
        w.env,
        seed=999,
        kind="disc",
        policy="oracle",
        env_factory=lambda: sample_world_v2("comp_grid", 4).env,
        clock_keys=detect_clock_keys(fit),
        max_steps=40,
        max_nodes=800,
        max_depth=25,
    )
    assert ep["divergences"] == 0
    assert ep["return"] > 0.0


def test_planner_v3_keeps_oracle_alive_in_breakout():
    from codewm_rl.probe_envs import make_probe_env

    env = make_probe_env("lite:breakout")
    kw = dict(policy="oracle", env_factory=lambda: make_probe_env("lite:breakout"), clock_keys=frozenset({"t"}), max_steps=80)
    v1 = run_closed_loop_episode(env, 0, "disc", **kw)
    v3 = run_closed_loop_episode(env, 0, "disc", planner="wm-planner-v3", **kw)
    assert v1["return"] <= 0.0
    assert v3["return"] > 0.0


def test_closed_loop_records_transitions_with_exploration():
    w = sample_world_v2("comp_grid", 4)
    fit = collect_world_episodes(w, [0, 1], steps=20, rng_seed=0)
    rec: list[dict] = []
    ep = run_closed_loop_episode(
        w.env,
        seed=7,
        kind="disc",
        policy="oracle",
        env_factory=lambda: sample_world_v2("comp_grid", 4).env,
        clock_keys=detect_clock_keys(fit),
        max_steps=30,
        record=rec,
        explore_eps=1.0,
    )
    assert len(rec) == ep["steps"] > 0
    assert {"s", "a", "next", "r", "done", "seed"} <= set(rec[0])
    assert all(r["seed"] == 7 for r in rec)
    assert all(a["next"] == b["s"] for a, b in zip(rec, rec[1:]))


def test_export_probe_sft_rejects_heldout(tmp_path):
    probe_dir = tmp_path / "probe"
    (probe_dir / "envs").mkdir(parents=True)
    (probe_dir / "config.json").write_text('{"episodes": 2, "steps": 10}\n')
    (probe_dir / "envs" / "leak.json").write_text(
        '{"spec": "minigrid:MiniGrid-UnlockPickup-v0", "sample": 0, "final": {"hard_cert": true}}\n'
    )
    out = tmp_path / "out.jsonl"
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "export_probe_sft.py"), "--probe-dir", str(probe_dir), "--out", str(out)],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "Refusing to export" in res.stderr
