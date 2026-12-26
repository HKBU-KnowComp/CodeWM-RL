from codewm_rl.py_rl_reward import score_outcome_candidate, score_state_candidate


def _rows():
    """Toy world: action 0 moves x; action 1 toggles a door only when x == 2, else no-op."""
    rows = []
    x, door, step = 0, 0, 0
    for a in [0, 0, 1, 1, 1, 0, 1, 1, 1, 0] * 4:
        s = {"x": x, "door": door, "step": step}
        if a == 0:
            x = (x + 1) % 4
        elif x == 2:
            door = 1 - door
        step += 1
        rows.append({"s": s, "a": a, "next": {"x": x, "door": door, "step": step}})
    return rows


EXACT = """
class StateModel:
    def predict_state(self, s, a):
        n = dict(s); n["step"] = s["step"] + 1
        if a == 0:
            n["x"] = (s["x"] + 1) % 4
        elif s["x"] == 2:
            n["door"] = 1 - s["door"]
        return n
"""
NOOP = """
class StateModel:
    def predict_state(self, s, a):
        n = dict(s); n["step"] = s["step"] + 1
        if a == 0:
            n["x"] = (s["x"] + 1) % 4
        return n
"""


def test_uniform_and_macro_modes_match_original_formulas():
    rows = _rows()
    sc = score_state_candidate(NOOP, rows, reward_mode="uniform")
    assert abs(sc["reward"] - (0.1 + 0.3 * sc["mean_field"] + 0.4 * sc["next_match"])) < 1e-6
    sc = score_state_candidate(NOOP, rows, reward_mode="macro")
    expect = 0.1 + 0.2 * sc["mean_field"] + 0.2 * sc["next_match"] + 0.3 * sc["macro_action_match"]
    assert abs(sc["reward"] - expect) < 1e-6


def test_effect_mode_penalizes_noop_shortcut_most():
    rows = _rows()
    gaps = {}
    for mode in ("uniform", "macro", "effect"):
        exact = score_state_candidate(EXACT, rows, reward_mode=mode)
        noop = score_state_candidate(NOOP, rows, reward_mode=mode)
        assert exact["exact"] and not noop["exact"]
        gaps[mode] = exact["reward"] - noop["reward"] - 0.2
    assert noop["per_group_match"]["1|eff"] == 0.0
    assert noop["per_group_match"]["1|noop"] == 1.0
    assert gaps["effect"] > gaps["macro"] > gaps["uniform"]


def test_diff_summary_continuous_actions_stays_compact():
    from codewm_rl.diff_summary import summarize_transitions

    env = {"spec": "cwmb:Pendulum-v1", "actions": None, "dim": 1}
    rows = [
        {
            "s": {"x": float(i) * 0.01, "v": 0.1},
            "a": -2.0 + 4.0 * i / 639.0,
            "next": {"x": float(i + 1) * 0.01, "v": 0.12},
            "r": -0.5,
            "done": False,
        }
        for i in range(640)
    ]
    summary = summarize_transitions(env, rows)
    assert "continuous action range=[" in summary
    assert len(summary) < 8000


def test_decoupled_reward_modes_and_confirm6_disjoint():
    from codewm_rl.probe_envs import (
        COLDSTART12_ENVS,
        CONFIRM6_ENVS,
        DEV14_ENVS,
        TEST16_ENVS,
        load_coldstart_minigrid_envs,
    )

    rows = _rows()
    sc_mo = score_state_candidate(NOOP, rows, reward_mode="macro_only")
    assert abs(sc_mo["reward"] - (0.1 + 0.7 * sc_mo["macro_action_match"])) < 1e-6
    sc_ef = score_state_candidate(NOOP, rows, reward_mode="effect_field")
    expect_ef = 0.1 + 0.2 * sc_ef["mean_field"] + 0.5 * sc_ef["effect_macro_match"]
    assert abs(sc_ef["reward"] - expect_ef) < 1e-6
    assert sc_ef["reward"] < sc_mo["reward"]

    seen = set(DEV14_ENVS + TEST16_ENVS + COLDSTART12_ENVS + load_coldstart_minigrid_envs(False, False))
    assert seen.isdisjoint(CONFIRM6_ENVS)
    assert len(CONFIRM6_ENVS) == 6


def test_precision_effect_penalizes_mirage_false_positives():
    """A high-recall outcome rule with 4% false-positive rewards should beat a conservative rule
    under plain `effect` macro-average, but lose under `precision_effect`."""
    rows = []
    # 96 quiet|live steps (x = 0..95) + 4 event|done steps (x = 96..99)
    for x in range(100):
        ev = x >= 96
        rows.append({"s": {"x": x}, "a": 0, "next": {"x": x + 1}, "r": 1.0 if ev else 0.0, "done": ev})

    conservative = """
class OutcomeModel:
    def predict_outcome(self, s, a, n):
        return (1.0, True) if s["x"] >= 97 else (0.0, False)
"""
    mirage = """
class OutcomeModel:
    def predict_outcome(self, s, a, n):
        return (1.0, True) if s["x"] >= 92 else (0.0, False)
"""
    # Plain `effect`: mirage has 100% recall + 95.8% quiet -> beats conservative (75% recall + 100% quiet)
    c_eff = score_outcome_candidate(None, conservative, rows, reward_mode="effect")
    m_eff = score_outcome_candidate(None, mirage, rows, reward_mode="effect")
    assert m_eff["reward"] > c_eff["reward"]

    # `precision_effect`: quiet_acc^8 penalizes 4% false positives strongly
    c_pe = score_outcome_candidate(None, conservative, rows, reward_mode="precision_effect")
    m_pe = score_outcome_candidate(None, mirage, rows, reward_mode="precision_effect")
    assert c_pe["reward"] > m_pe["reward"]


def test_oos_reward_penalizes_tfit_overfitting():
    fit = [{"s": {"x": x, "step": i}, "a": 0, "next": {"x": x + 1, "step": i + 1}} for i, x in enumerate(range(5))]
    fresh = [{"s": {"x": x, "step": i}, "a": 0, "next": {"x": x + 1, "step": i + 1}} for i, x in enumerate(range(10, 15))]
    overfit = """
class StateModel:
    def predict_state(self, s, a):
        n = dict(s); n["step"] = s["step"] + 1
        n["x"] = s["x"] + 1 if s["x"] < 5 else 0
        return n
"""
    general = """
class StateModel:
    def predict_state(self, s, a):
        return {"x": s["x"] + 1, "step": s["step"] + 1}
"""
    in_sample = score_state_candidate(overfit, fit, reward_mode="effect")
    assert in_sample["exact"]
    oos_overfit = score_state_candidate(overfit, fit, fresh=fresh, reward_mode="effect")
    oos_general = score_state_candidate(general, fit, fresh=fresh, reward_mode="effect")
    assert not oos_overfit["exact"] and oos_general["exact"]
    assert oos_overfit["fit_match_basis"] == 1.0 and oos_overfit["fresh_match_basis"] == 0.0
    assert oos_general["reward"] > oos_overfit["reward"] + 0.5


def test_require_think_close_rejects_unclosed_thinking():
    rows = _rows()
    unclosed = "Let me check:\n```python\n" + EXACT + "\n```"
    closed = "Let me check.\n</think>\n```python\n" + EXACT + "\n```"
    sc_bad = score_state_candidate(unclosed, rows, require_think_close=True, reward_mode="effect")
    sc_ok = score_state_candidate(closed, rows, require_think_close=True, reward_mode="effect")
    assert not sc_bad["compile_ok"] and sc_ok["exact"]



