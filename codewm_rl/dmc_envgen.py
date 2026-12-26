"""Environment adapter #2: DMC cartpole (pixels) with a parameterized-Ode code WM.

Mirrors godot_envgen for the DMC pixel contract (`DMCPixelEnv`): the executable
"code" is the cart-pole ODE together with editable φ=(gravity, length). M_E
builds/repairs φ by a replay-gated grid fit on real transitions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

STATE = ("x", "x_dot", "theta", "theta_dot")


def euler_predict_phi(
    obs: dict,
    action: float,
    *,
    gravity: float,
    length: float,
    dt: float,
    masscart: float = 1.0,
    masspole: float = 0.1,
    force_mag: float = 10.0,
) -> dict:
    """One Euler step of the cart-pole ODE with editable φ."""
    x = float(obs["x"]); xd = float(obs["x_dot"])
    th = float(obs["theta"]); thd = float(obs["theta_dot"])
    force = float(np.clip(action, -1.0, 1.0)) * force_mag
    cost, sint = math.cos(th), math.sin(th)
    total = masscart + masspole
    pml = masspole * length
    temp = (force + pml * thd * thd * sint) / total
    thacc = (gravity * sint - cost * temp) / (length * (4.0 / 3.0 - masspole * cost * cost / total))
    xacc = temp - pml * thacc * cost / total
    out = dict(obs)
    out["x"] = x + dt * xd
    out["x_dot"] = xd + dt * xacc
    out["theta"] = th + dt * thd
    out["theta_dot"] = thd + dt * thacc
    return out


def one_step_mse(kind: str, buffer: list[dict], *, gravity: float, length: float, dt: float) -> float:
    sse, n = 0.0, 0
    for tr in buffer:
        pred = euler_predict_phi(tr["obs"], tr["action"], gravity=gravity, length=length, dt=dt)
        for k in STATE:
            sse += (float(pred[k]) - float(tr["next_obs"][k])) ** 2
            n += 1
    return sse / max(n, 1)


@dataclass
class DMCEulerEnvGen:
    """Canned M_E for DMC: build/repair φ=(gravity, length) of the ODE program."""

    gravity: float = 9.81
    length: float = 0.5
    dt: float = 0.01
    source: str = "canned"
    gravity_grid: tuple[float, ...] = (2.0, 5.0, 7.0, 9.81, 12.0, 15.0, 20.0)
    length_grid: tuple[float, ...] = (0.3, 0.4, 0.5, 0.7, 1.0)
    tune_length: bool = True

    @property
    def phi(self) -> dict:
        return {"gravity": self.gravity, "length": self.length, "dt": self.dt}

    def build_world(self, spec: str, examples: list[dict] | None = None) -> dict:
        return {"source": self.source, "phi": dict(self.phi), "code": self.to_code()}

    def to_code(self) -> str:
        return f"ODE(gravity={self.gravity:.4f}, length={self.length:.4f}, dt={self.dt:.4f})"

    def repair_world(self, buffer: list[dict], *, min_rel_improve: float = 0.2) -> dict:
        before = one_step_mse("cartpole", buffer, **self.phi)
        best = (self.gravity, self.length)
        best_mse = before
        for g in self.gravity_grid:
            for L in (self.length_grid if self.tune_length else (self.length,)):
                mse = one_step_mse("cartpole", buffer, gravity=g, length=L, dt=self.dt)
                if mse < best_mse:
                    best_mse = mse
                    best = (g, L)
        accepted = best_mse < before * (1.0 - min_rel_improve)
        if accepted:
            self.gravity, self.length = best
        return {
            "source": self.source,
            "phi": {"gravity": best[0], "length": best[1], "dt": self.dt},
            "code": self.to_code(),
            "mse_before": before,
            "mse_after": best_mse,
            "accepted": bool(accepted),
            "error": None if accepted else "no_improve",
        }


def task_reward(s: dict) -> float:
    upright = 0.5 * (math.cos(float(s["theta"])) + 1.0)
    centered = math.exp(-((float(s["x"]) / 2.0) ** 2))
    return float(upright * centered)


def energy_above_hanging(s: dict, *, gravity: float, length: float) -> float:
    """0 at rest hanging; grows with |θ̇| and height. Used only while hanging."""
    th = float(s["theta"])
    thd = float(s["theta_dot"])
    # E/mL = 0.5 L θ̇² + g (cosθ + 1)   (hanging rest = 0, upright rest = 2g)
    return 0.5 * length * thd * thd + gravity * (math.cos(th) + 1.0)


def shaped_reward(s: dict, *, gravity: float, length: float, energy_w: float = 0.08) -> float:
    """Task reward + energy pump that vanishes once the pole is up."""
    r = task_reward(s)
    upright = 0.5 * (math.cos(float(s["theta"])) + 1.0)
    if energy_w <= 0.0 or upright > 0.75:
        return r
    return r + energy_w * energy_above_hanging(s, gravity=gravity, length=length)


def plan_action_phi(obs: dict, phi: dict, *, horizon: int = 20, n_samples: int = 16, rng=None) -> float:
    """Shooting on the learned ODE WM (so a repaired φ changes the plan)."""
    rng = rng or np.random.default_rng(0)
    bins = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
    cands = rng.choice(bins, size=(n_samples, horizon)).tolist()
    best_g, best_a = -1e9, 0.0
    for seq in cands:
        s = dict(obs)
        g = 0.0
        for a in seq:
            s = euler_predict_phi(s, float(a), gravity=phi["gravity"], length=phi["length"], dt=phi["dt"])
            g += task_reward(s)
            if abs(float(s["x"])) > 2.4:
                break
        if g > best_g:
            best_g = g
            best_a = float(seq[0])
    return best_a


def energy_cem_action(
    obs: dict,
    phi: dict,
    *,
    horizon: int = 16,
    n: int = 32,
    iters: int = 3,
    elite: float = 0.2,
    repeat: int = 5,
    energy_w: float = 0.08,
    rng=None,
) -> float:
    """CEM-MPC with action-repeat + energy shaping.

    Short-horizon shooting on the *task* reward is ~0 from a hanging start, so
    every candidate ties. Pumping energy over a longer effective horizon
    (horizon * repeat env steps) is what actually swings the pole up.
    """
    rng = rng or np.random.default_rng(0)
    mu = np.zeros(horizon)
    sig = np.ones(horizon)
    best = np.zeros(horizon)
    gkw = dict(gravity=phi["gravity"], length=phi["length"], dt=phi["dt"])
    for _ in range(iters):
        S = np.clip(rng.normal(mu, sig, size=(n, horizon)), -1.0, 1.0)
        S[0] = np.clip(mu, -1.0, 1.0)
        R = np.full(n, -1e9)
        for i in range(n):
            s = dict(obs)
            g = 0.0
            dead = False
            for a in S[i]:
                for _r in range(repeat):
                    s = euler_predict_phi(s, float(a), **gkw)
                    g += shaped_reward(s, gravity=gkw["gravity"], length=gkw["length"], energy_w=energy_w)
                    if abs(float(s["x"])) > 2.4:
                        dead = True
                        break
                if dead:
                    break
            R[i] = g
        k = max(1, int(elite * n))
        idx = np.argsort(R)[-k:]
        mu = S[idx].mean(0)
        sig = S[idx].std(0) + 1e-3
        best = S[idx[-1]]
    return float(np.clip(best[0], -1.0, 1.0))
