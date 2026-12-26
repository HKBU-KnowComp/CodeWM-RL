"""Programs that ignore most of the dynamics.

A result counts only when the learned model certifies and none of these do.
MiniGrid copies the v2 state and always returns reward 0 and done False, so a
clock field or a real reward is enough to reject them.
"""

from __future__ import annotations

import copy

import numpy as np

from codewm_rl.gate import evaluate

# MiniGrid: 0 right, 1 down, 2 left, 3 up.
_DIR = ((1, 0), (0, 1), (-1, 0), (0, -1))


class Identity:
    def step(self, state, action):
        return copy.deepcopy(state), 0.0, False


class TurnOnly:
    def step(self, state, action):
        s = copy.deepcopy(state)
        a = int(action)
        if a == 0:
            s["dir"] = (int(s["dir"]) - 1) % 4
        elif a == 1:
            s["dir"] = (int(s["dir"]) + 1) % 4
        return s, 0.0, False


class NaiveForward:
    def step(self, state, action):
        s = copy.deepcopy(state)
        a = int(action)
        if a == 0:
            s["dir"] = (int(s["dir"]) - 1) % 4
        elif a == 1:
            s["dir"] = (int(s["dir"]) + 1) % 4
        elif a == 2:
            dx, dy = _DIR[int(s["dir"]) % 4]
            s["x"] = int(s["x"]) + dx
            s["y"] = int(s["y"]) + dy
        return s, 0.0, False


def _vector_state(state) -> np.ndarray | None:
    if not isinstance(state, dict):
        return None
    vals = []
    for k in sorted(state):
        v = state[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        vals.append(float(v))
    return np.asarray(vals, dtype=np.float64)


def _action_vec(action, dim: int) -> np.ndarray:
    if isinstance(action, (int, float)) and not isinstance(action, bool):
        vals = [float(action)]
    else:
        vals = [float(x) for x in np.ravel(action)]
    if len(vals) < dim:
        vals += [0.0] * (dim - len(vals))
    return np.asarray(vals[:dim], dtype=np.float64)


class LinearLS:
    """s' = A s + B a + c fit on T_fit. Reward is the mean training reward."""

    def __init__(self, transitions):
        rows = []
        ys = []
        rewards = []
        dim_a = 1
        keys = None
        for t in transitions:
            s = _vector_state(t["s"])
            nxt = _vector_state(t["next"])
            if s is None or nxt is None or s.shape != nxt.shape:
                continue
            a = _action_vec(t["a"], max(dim_a, len(np.ravel(t["a"])) if not isinstance(t["a"], (int, float)) else 1))
            dim_a = max(dim_a, a.size)
            rows.append((s, a))
            ys.append(nxt)
            rewards.append(float(t.get("r", 0.0)))
            keys = sorted(t["s"])
        self.keys = keys or []
        self.mean_r = float(np.mean(rewards)) if rewards else 0.0
        self.ok = False
        if len(rows) < 2:
            return
        dim_a = max(a.size for _, a in rows)
        x = np.stack([np.concatenate([s, _action_vec(a, dim_a), [1.0]]) for s, a in rows])
        y = np.stack(ys)
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        self.coef = coef
        self.dim_s = y.shape[1]
        self.dim_a = dim_a
        self.ok = True

    def step(self, state, action):
        if not self.ok:
            return copy.deepcopy(state), self.mean_r, False
        s = _vector_state(state)
        if s is None or s.size != self.dim_s:
            return copy.deepcopy(state), self.mean_r, False
        x = np.concatenate([s, _action_vec(action, self.dim_a), [1.0]])
        pred = x @ self.coef
        out = {k: float(v) for k, v in zip(self.keys, pred)}
        return out, self.mean_r, False


def baselines_for(env_kind: str, t_fit):
    found = [Identity()]
    if env_kind == "minigrid":
        found.extend([TurnOnly(), NaiveForward()])
    if env_kind == "cont":
        found.append(LinearLS(t_fit))
    return found


def trivial_best(env_kind: str, t_fit, t_fresh, kind: str = "disc", scales: dict | None = None) -> dict:
    best = {"all_match": -1.0, "name": None, "cert": False}
    for wm in baselines_for(env_kind, t_fit):
        result = evaluate(wm, t_fresh, kind, scales=scales)
        result["name"] = type(wm).__name__
        if result["all_match"] > best["all_match"]:
            best = result
    return best
