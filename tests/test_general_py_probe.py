"""Unit tests for the cross-domain factored Python probe modules."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from codewm_rl.diff_summary import state_schema, summarize_transitions
from codewm_rl.factored_py import (
    combine_factored_code,
    eval_outcome_phase,
    eval_state_phase,
    extract_clean_python,
    strip_thinking,
)
from codewm_rl.probe_envs import PROBE_ENVS, probe_buffers, probe_hard_gate


def test_strip_thinking_and_extract():
    raw = "<think>\n```python\nclass Wrong: pass\n```\n</think>\n\n```python\nclass StateModel:\n    pass\n```"
    assert "Wrong" not in strip_thinking(raw)
    code = extract_clean_python(raw)
    assert "class StateModel" in code and "Wrong" not in code


def test_factored_pong_exact():
    env, kind, fit, fresh, _, _ = probe_buffers("game:pong", episodes=4, steps=40)
    summary = summarize_transitions(env, fit)
    assert "STATE SCHEMA:" in summary and "ACTION-EFFECT DIFFS" in summary
    assert len(summary) < 12000

    state_code = """
class StateModel:
    def predict_state(self, state, action):
        px, bx, by = state["px"], state["bx"], state["by"]
        if action == 0:
            px = max(0, px - 1)
        elif action == 2:
            px = min(7, px + 1)
        return {"px": px, "bx": bx, "by": by + 1}
"""
    outcome_code = """
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        done = next_state["by"] >= 7
        r = (1.0 if next_state["px"] == next_state["bx"] else -1.0) if done else 0.0
        return r, done
"""
    sa = eval_state_phase(state_code, fit, kind)
    assert sa["compile_ok"] and sa["next_match"] == 1.0
    sb = eval_outcome_phase(state_code, outcome_code, fit, kind)
    assert sb["compile_ok"] and sb["oracle_outcome_match"] == 1.0 and sb["e2e_all_match"] == 1.0
    comb = combine_factored_code(state_code, outcome_code)
    g = probe_hard_gate("game:pong", comb, kind, fresh, steps=40)
    assert g["fresh_cert"] and g["hard_cert"]


def test_lite_craft_and_breakout_deterministic_and_summary():
    for spec in ("lite:breakout", "lite:craft"):
        env, kind, fit, fresh, _, _ = probe_buffers(spec, episodes=4, steps=60)
        assert kind == "disc" and len(fit) > 10 and len(fresh) > 40
        sch = state_schema(fit)
        assert sch["keys"]
        text = summarize_transitions(env, fit)
        assert "REWARD / DONE EVENTS" in text
        # Re-collecting with same seeds is deterministic
        _, _, fit2, _, _, _ = probe_buffers(spec, episodes=4, steps=60)
        assert fit == fit2


def test_constant_step_reward_shows_terminal_events():
    env, kind, fit, _, _, _ = probe_buffers("cwmb:CartPole-v1", episodes=8, steps=80)
    assert all(row["r"] == 1.0 for row in fit)
    text = summarize_transitions(env, fit)
    events = text.split("REWARD / DONE EVENTS", 1)[1].split("NON-EVENT CONTRAST ROWS", 1)[0]
    shown = [line for line in events.splitlines() if line.strip().startswith("[ep")]
    n_done = sum(1 for row in fit if row["done"])
    assert f"({n_done} total in T_fit" in events
    assert shown and all("done=True" in line for line in shown)


def test_event_rows_list_distant_objects():
    env, kind, fit, _, _, _ = probe_buffers("minigrid:MiniGrid-RedBlueDoors-6x6-v0", episodes=8, steps=80)
    text = summarize_transitions(env, fit)
    events = text.split("REWARD / DONE EVENTS", 1)[1].split("NON-EVENT CONTRAST ROWS", 1)[0]
    shown = [line for line in events.splitlines() if line.strip().startswith("[ep")]
    assert shown and all("door_red@" in line.split("all_objects=", 1)[-1] for line in shown)
    assert any("near_objects=[door_blue" in line for line in shown)
    actions = text.split("ACTION-EFFECT DIFFS", 1)[1].split("REWARD / DONE EVENTS", 1)[0]
    assert "all_objects" not in actions


def test_fake_probe_cli(tmp_path):
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "general_py_probe.py"),
        "--backend", "fake",
        "--mode", "factored",
        "--env", "game:pong",
        "--env", "lite:breakout",
        "--episodes", "2",
        "--k", "1",
        "--out", str(tmp_path / "out"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "Hard-gate envs passed:" in res.stdout
    assert (tmp_path / "out" / "report.md").exists()
    assert len(PROBE_ENVS) == 6

    reuse_cmd = cmd[:-1] + [str(tmp_path / "reuse"), "--reuse-state", str(tmp_path / "out")]
    res = subprocess.run(reuse_cmd, capture_output=True, text=True, check=True)
    assert " A0 " not in res.stdout
    src = json.loads((tmp_path / "out" / "envs" / "game__pong__s0.json").read_text())
    rec = json.loads((tmp_path / "reuse" / "envs" / "game__pong__s0.json").read_text())
    assert rec["state_turns"] == src["state_turns"]
    assert rec["best_state_fit"] == src["best_state_fit"]
    assert rec["outcome_turns"]


def test_effect_selector_picks_best_monolithic_program(tmp_path):
    from codewm_rl.wm_planner import select_effect_fit_code

    fit = []
    for i in range(6):
        fit.append({"seed": 0, "s": {"x": i}, "a": 0, "next": {"x": i + 1}, "r": 1.0 if i == 5 else 0.0,
                    "done": i == 5})
    good = (
        "class WorldModel:\n    def step(self, state, action):\n"
        "        x = state['x'] + 1\n        return {'x': x}, float(x == 6), x == 6\n"
    )
    bad = "class WorldModel:\n    def step(self, state, action):\n        return dict(state), 0.0, False\n"
    rec = {"spec": "toy:count", "mode": "monolithic", "turns": [
        {"compile_ok": True, "code": bad}, {"compile_ok": True, "code": good}]}
    (tmp_path / "envs").mkdir()
    (tmp_path / "envs" / "toy__count__s0.json").write_text(json.dumps(rec))
    cand = select_effect_fit_code(tmp_path, "toy:count", fit, kind="disc", mdl=True, optimism=True)
    assert cand is not None and cand["code"] == good and cand["fit_all_match"] == 1.0


def test_probe_files_max_samples_keeps_first_samples_per_dir(tmp_path):
    from codewm_rl.wm_planner import _probe_files

    dirs = []
    for name in ("a", "b"):
        d = tmp_path / name
        (d / "envs").mkdir(parents=True)
        for s in range(4):
            (d / "envs" / f"toy__count__s{s}.json").write_text("{}")
        dirs.append(d)
    assert len(_probe_files(dirs, "toy__count")) == 8
    kept = _probe_files(dirs, "toy__count", max_samples=2)
    assert sorted(p.name for p in kept) == ["toy__count__s0.json"] * 2 + ["toy__count__s1.json"] * 2
