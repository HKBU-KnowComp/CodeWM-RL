"""PlaNet/Dreamer-style cartpole (DMC swingup / balance), no MuJoCo.

Same cart–pole ODE as CartPoleLite / Gym, but the *task* matches
`dm_control.suite.cartpole`: continuous force, long horizon, dense
upright×centered reward, swingup starts hanging.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class DMCCartPoleConfig:
    gravity: float = 9.81
    masscart: float = 1.0
    masspole: float = 0.1
    length: float = 0.5
    force_mag: float = 10.0
    dt: float = 0.01
    x_threshold: float = 2.4
    max_steps: int = 1000


class DMCCartPole:
    """`task=swingup` (PlaNet) or `task=balance` (upright, still continuous)."""

    def __init__(
        self,
        task: str = "swingup",
        config: DMCCartPoleConfig | None = None,
        seed: int = 0,
    ):
        if task not in ("swingup", "balance"):
            raise ValueError(task)
        self.task = task
        self.cfg = config or DMCCartPoleConfig()
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.x = float(self.rng.uniform(-0.1, 0.1))
        self.x_dot = float(self.rng.uniform(-0.05, 0.05))
        if self.task == "swingup":
            self.theta = float(math.pi + self.rng.uniform(-0.1, 0.1))
        else:
            self.theta = float(self.rng.uniform(-0.05, 0.05))
        self.theta_dot = float(self.rng.uniform(-0.05, 0.05))
        self.t = 0
        self.done = False
        return self.obs()

    def obs(self) -> dict:
        return {
            "x": float(self.x),
            "x_dot": float(self.x_dot),
            "theta": float(self.theta),
            "theta_dot": float(self.theta_dot),
            "cos_theta": float(math.cos(self.theta)),
            "sin_theta": float(math.sin(self.theta)),
            "t": int(self.t),
            "dt": float(self.cfg.dt),
            "gravity": float(self.cfg.gravity),
            "masscart": float(self.cfg.masscart),
            "masspole": float(self.cfg.masspole),
            "length": float(self.cfg.length),
            "force_mag": float(self.cfg.force_mag),
        }

    def reward(self) -> float:
        # DMC-style dense: 1 when upright and centered, 0 when hanging / far.
        upright = 0.5 * (math.cos(self.theta) + 1.0)
        centered = math.exp(-((self.x / 2.0) ** 2))
        return float(upright * centered)

    def step(self, action: float) -> Tuple[dict, float, bool, dict]:
        if self.done:
            raise RuntimeError("Call reset() before step() on a finished episode.")
        a = float(np.clip(action, -1.0, 1.0))
        force = a * self.cfg.force_mag
        c = self.cfg
        costheta = math.cos(self.theta)
        sintheta = math.sin(self.theta)
        total_mass = c.masscart + c.masspole
        pml = c.masspole * c.length
        temp = (force + pml * self.theta_dot**2 * sintheta) / total_mass
        thetaacc = (c.gravity * sintheta - costheta * temp) / (
            c.length * (4.0 / 3.0 - c.masspole * costheta**2 / total_mass)
        )
        xacc = temp - pml * thetaacc * costheta / total_mass
        self.x += c.dt * self.x_dot
        self.x_dot += c.dt * xacc
        self.theta += c.dt * self.theta_dot
        self.theta_dot += c.dt * thetaacc
        self.t += 1
        r = self.reward()
        out_of_bounds = abs(self.x) > c.x_threshold
        truncated = self.t >= c.max_steps
        self.done = out_of_bounds or truncated
        return self.obs(), r, bool(self.done), {"terminated": out_of_bounds, "force": force}

    def describe(self) -> str:
        return (
            f"DMC-style cartpole {self.task}: continuous action in [-1,1], "
            f"dt={self.cfg.dt}, horizon={self.cfg.max_steps}, "
            "reward=(cos(theta)+1)/2 * exp(-(x/2)^2). "
            "swingup starts hanging (theta≈π); balance starts upright."
        )


FORCE_BINS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def euler_predict(obs: dict, action: float) -> dict:
    """One-step Euler with the same ODE (for shooting)."""
    env = DMCCartPole(task="balance")
    env.x = float(obs["x"])
    env.x_dot = float(obs["x_dot"])
    env.theta = float(obs["theta"])
    env.theta_dot = float(obs["theta_dot"])
    env.t = 0
    env.done = False
    nxt, r, done, _ = env.step(action)
    return nxt, r, done


def shooting_action(obs: dict, *, horizon: int = 40, n_samples: int = 48, rng=None) -> float:
    rng = rng or np.random.default_rng(0)
    seqs = rng.choice(FORCE_BINS, size=(n_samples, horizon))
    best_g, best_a = -1e9, 0.0
    for seq in seqs:
        s = dict(obs)
        g = 0.0
        for a in seq:
            s, r, done = euler_predict(s, float(a))
            g += r
            if done:
                break
        if g > best_g:
            best_g = g
            best_a = float(seq[0])
    return best_a


def energy_cem_action(
    obs: dict,
    *,
    horizon: int = 16,
    n: int = 32,
    iters: int = 3,
    elite: float = 0.2,
    repeat: int = 5,
    energy_w: float = 0.08,
    rng=None,
) -> float:
    """CEM with action-repeat + energy shaping on the cart-pole ODE."""
    from codewm_rl.dmc_envgen import energy_cem_action as _cem

    phi = {
        "gravity": float(obs.get("gravity", 9.81)),
        "length": float(obs.get("length", 0.5)),
        "dt": float(obs.get("dt", 0.01)),
    }
    return _cem(obs, phi, horizon=horizon, n=n, iters=iters, elite=elite,
                repeat=repeat, energy_w=energy_w, rng=rng)
