"""cwmb: specs reset from a seed and step inside the real action bounds."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import deepseek_code_wm_real as cw  # noqa: E402


def test_cartpole_reset_is_deterministic_and_state_is_continuous():
    env = cw.make_env("cwmb:CartPole-v1")
    assert env["state_kind"] == "cont"
    assert env["actions"] == 2
    first = env["reset"](seed=0)
    again = env["reset"](seed=0)
    assert first == again
    nxt, reward, done = env["step"](0)
    assert set(nxt) == set(first)
    assert isinstance(reward, float)
    assert isinstance(done, bool)


def test_pendulum_action_is_clipped_to_the_box():
    env = cw.make_env("cwmb:Pendulum-v1")
    assert env["scalar_action"] is True
    assert env["action_low"] == [-2.0]
    assert env["action_high"] == [2.0]
    env["reset"](seed=1)
    nxt, _, _ = env["step"](100.0)
    assert all(np.isfinite(v) for v in nxt.values())


def test_cliffwalking_uses_the_class_and_is_discrete():
    env = cw.make_env("cwmb:CliffWalking-v0")
    assert env["state_kind"] == "disc"
    assert env["actions"] == 4
    state = env["reset"](seed=0)
    assert state == {"s": 36}
    env["reset"](seed=0)
    nxt, _, _ = env["step"](0)
    assert nxt == {"s": 24}
