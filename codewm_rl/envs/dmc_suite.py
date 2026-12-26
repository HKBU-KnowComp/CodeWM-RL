"""DMC pixel tasks for DreamerV3-aligned compares.

Prefers official `dm_control.suite` (64×64 EGL render). If MuJoCo is missing,
falls back to in-repo lite tasks with the same observation contract:
  image: uint8 (64, 64, 3)
  proprio: float vector
  action: continuous in [-1, 1]^n
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from codewm_rl.envs.dmc_cartpole import DMCCartPole, DMCCartPoleConfig

PLANet_TASKS = (
    "cartpole_swingup",
    "reacher_easy",
    "cheetah_run",
    "finger_spin",
    "cup_catch",
    "walker_walk",
)

LITE_TASKS = ("cartpole_swingup", "cartpole_balance", "reacher_easy")


def have_dm_control() -> bool:
    try:
        import dm_control  # noqa: F401
        from dm_control import suite  # noqa: F401

        return True
    except Exception:
        return False


# Domains whose names themselves contain underscores. Matched longest-prefix
# so ``point_mass_hard`` -> (point_mass, hard), not (point, mass_hard).
_MULTIWORD_DOMAINS = ("ball_in_cup", "humanoid_CMU", "point_mass")


def split_task(name: str) -> tuple[str, str]:
    name = name.removeprefix("dmc_")
    if name in ("cup_catch", "ball_in_cup_catch"):
        return "ball_in_cup", "catch"
    for domain in _MULTIWORD_DOMAINS:
        prefix = domain + "_"
        if name.startswith(prefix) and len(name) > len(prefix):
            return domain, name[len(prefix):]
    if "_" not in name:
        raise ValueError(f"cannot split DMC task {name!r}")
    domain, task = name.split("_", 1)
    return domain, task


@dataclass
class DMCStep:
    image: np.ndarray
    proprio: np.ndarray
    reward: float
    done: bool
    info: dict[str, Any]


class DMCPixelEnv:
    """One interface for official DMC and lite fallbacks."""

    def __init__(
        self,
        task: str = "cartpole_swingup",
        *,
        size: tuple[int, int] = (64, 64),
        camera: int = 0,
        seed: int = 0,
        force_lite: bool = False,
    ):
        self.task = task.removeprefix("dmc_")
        self.size = size
        self.camera = camera
        self.seed = seed
        self.backend = "lite"
        self._official = None
        self._lite = None
        # Any dm_control suite task, not just the original PlaNet subset.
        # Lite remains the fallback when MuJoCo is missing or ``force_lite``.
        if (not force_lite) and have_dm_control():
            try:
                self._init_official()
            except Exception:
                if self.task not in LITE_TASKS:
                    raise
                self._official = None
                self._init_lite()
        else:
            self._init_lite()

    def _init_official(self) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from dm_control import suite

        domain, task = split_task(self.task)
        self._official = suite.load(domain, task, task_kwargs={"random": self.seed})
        spec = self._official.action_spec()
        self.act_dim = int(np.prod(spec.shape))
        self.backend = "dm_control"
        ts = self._official.reset()
        self.proprio_dim = int(np.concatenate([np.ravel(v) for v in ts.observation.values()]).size)
        self._last = None

    def _init_lite(self) -> None:
        if self.task in ("cartpole_swingup", "cartpole_balance"):
            kind = "swingup" if "swingup" in self.task else "balance"
            self._lite = DMCCartPole(task=kind, config=DMCCartPoleConfig(), seed=self.seed)
            self.act_dim = 1
            self.proprio_dim = 4
        elif self.task == "reacher_easy":
            self._lite = LiteReacher(seed=self.seed)
            self.act_dim = 2
            self.proprio_dim = 6
        else:
            raise RuntimeError(
                f"{self.task} needs official dm_control (not installed). "
                f"Lite fallbacks: {LITE_TASKS}"
            )
        self.backend = "lite"

    def reset(self, seed: int | None = None) -> DMCStep:
        # Official suite seeds only at load time. Rebuild so reset(seed=s)
        # is deterministic and actually uses s, not the seed from __init__.
        if seed is not None:
            self.seed = int(seed)
            if self._official is not None:
                self._init_official()
        if self._official is not None:
            ts = self._official.reset()
            return self._from_official(ts, 0.0, False)
        assert self._lite is not None
        obs = self._lite.reset(seed=None if seed is None else self.seed)
        img = render_lite(self.task, obs, self.size)
        return DMCStep(img, proprio_lite(self.task, obs), 0.0, False, {"obs": obs})

    def step(self, action) -> DMCStep:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        a = np.clip(a, -1.0, 1.0)
        if self._official is not None:
            spec = self._official.action_spec()
            scaled = spec.minimum + (a + 1.0) * 0.5 * (spec.maximum - spec.minimum)
            try:
                ts = self._official.step(scaled.reshape(spec.shape))
            except Exception:
                # Unstable tasks (lqr, humanoid_CMU) can hit mjWARN_BADQACC and
                # raise PhysicsError. End the episode instead of crashing.
                return self._physics_ended()
            return self._from_official(ts, float(ts.reward or 0.0), bool(ts.last()))
        assert self._lite is not None
        if self.act_dim == 1:
            obs, r, done, info = self._lite.step(float(a[0]))
        else:
            obs, r, done, info = self._lite.step(a)
        img = render_lite(self.task, obs, self.size)
        return DMCStep(img, proprio_lite(self.task, obs), float(r), bool(done), {**info, "obs": obs})

    def _from_official(self, ts, reward: float, done: bool) -> DMCStep:
        img = self._official.physics.render(*self.size, camera_id=self.camera)
        prop = np.concatenate([np.ravel(v) for v in ts.observation.values()]).astype(np.float32)
        step = DMCStep(np.asarray(img, dtype=np.uint8), prop, reward, done, {"time_step": ts})
        self._last = step
        return step

    def _physics_ended(self) -> DMCStep:
        """Return a terminal step after a PhysicsError, reusing the last frame."""
        if self._last is not None:
            return DMCStep(self._last.image, self._last.proprio, 0.0, True, {"physics_error": True})
        h, w = self.size
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        prop = np.zeros(int(getattr(self, "proprio_dim", 1)), dtype=np.float32)
        return DMCStep(blank, prop, 0.0, True, {"physics_error": True})


def proprio_lite(task: str, obs: dict) -> np.ndarray:
    if "reacher" in task:
        return np.array(
            [obs["q1"], obs["q2"], obs["qd1"], obs["qd2"], obs["tx"], obs["ty"]],
            dtype=np.float32,
        )
    return np.array([obs["x"], obs["x_dot"], obs["theta"], obs["theta_dot"]], dtype=np.float32)


def render_lite(task: str, obs: dict, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (18, 18, 22)
    if "reacher" in task:
        cx, cy = w // 2, h // 2
        scale = min(h, w) * 0.18
        x0, y0 = cx, cy
        x1 = int(x0 + scale * math.cos(obs["q1"]))
        y1 = int(y0 + scale * math.sin(obs["q1"]))
        x2 = int(x1 + scale * math.cos(obs["q1"] + obs["q2"]))
        y2 = int(y1 + scale * math.sin(obs["q1"] + obs["q2"]))
        _line(img, x0, y0, x1, y1, (40, 160, 220))
        _line(img, x1, y1, x2, y2, (80, 200, 255))
        tx = int(cx + scale * 2 * obs["tx"])
        ty = int(cy + scale * 2 * obs["ty"])
        _dot(img, tx, ty, (220, 60, 40), 2)
        return img
    # cartpole
    x = float(obs["x"])
    theta = float(obs["theta"])
    col = int(np.clip((x + 2.4) / 4.8 * (w - 1), 0, w - 1))
    row = h // 2 + 8
    img[row - 2 : row + 3, max(0, col - 4) : min(w, col + 5)] = (40, 80, 220)
    pole = int(min(h, w) * 0.28 * (float(obs.get("length", 0.5)) / 0.5))
    end_c = int(np.clip(col + pole * math.sin(theta), 0, w - 1))
    end_r = int(np.clip(row - pole * math.cos(theta), 0, h - 1))
    _line(img, col, row, end_c, end_r, (220, 40, 40))
    return img


def _dot(img, x, y, color, r=2):
    h, w, _ = img.shape
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            yy, xx = y + i, x + j
            if 0 <= yy < h and 0 <= xx < w:
                img[yy, xx] = color


def _line(img, x0, y0, x1, y1, color):
    n = max(abs(x1 - x0), abs(y1 - y0), 1)
    for t in np.linspace(0, 1, n):
        x = int(x0 + t * (x1 - x0))
        y = int(y0 + t * (y1 - y0))
        if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
            img[y, x] = color


class LiteReacher:
    """Planar 2-link reacher (lite stand-in for dmc_reacher_easy)."""

    def __init__(self, seed: int = 0, max_steps: int = 200):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.reset()

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.q1 = float(self.rng.uniform(-math.pi, math.pi))
        self.q2 = float(self.rng.uniform(-math.pi, math.pi))
        self.qd1 = 0.0
        self.qd2 = 0.0
        ang = float(self.rng.uniform(-math.pi, math.pi))
        rad = float(self.rng.uniform(0.15, 0.85))
        self.tx = rad * math.cos(ang)
        self.ty = rad * math.sin(ang)
        self.t = 0
        self.done = False
        return self.obs()

    def obs(self) -> dict:
        return {
            "q1": self.q1,
            "q2": self.q2,
            "qd1": self.qd1,
            "qd2": self.qd2,
            "tx": self.tx,
            "ty": self.ty,
            "t": self.t,
        }

    def fingertip(self) -> tuple[float, float]:
        x = math.cos(self.q1) + math.cos(self.q1 + self.q2)
        y = math.sin(self.q1) + math.sin(self.q1 + self.q2)
        return x, y

    def step(self, action) -> tuple[dict, float, bool, dict]:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        dt = 0.02
        self.qd1 = float(np.clip(self.qd1 + dt * 8.0 * a[0], -6.0, 6.0))
        self.qd2 = float(np.clip(self.qd2 + dt * 8.0 * a[1], -6.0, 6.0))
        self.q1 += dt * self.qd1
        self.q2 += dt * self.qd2
        self.t += 1
        fx, fy = self.fingertip()
        dist = math.hypot(fx - self.tx, fy - self.ty)
        reward = float(1.0 - math.tanh(dist))
        self.done = self.t >= self.max_steps
        return self.obs(), reward, self.done, {"dist": dist}
