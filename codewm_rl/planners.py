"""Library of verifiable planning tools that operate on a *code* world model.

Each tool has the signature `tool(wm, state, actions, rng) -> action | None`
(`actions` = int #discrete actions, or falsy for continuous in [-1, 1]). The
agent (LLM) may choose/compose these tools; every choice is checked by return
and can fall back to the best tool.
"""
from __future__ import annotations

from collections import deque

import numpy as np

CONT = (-1.0, -0.5, 0.0, 0.5, 1.0)


def _key(s):
    return tuple(sorted((k, round(float(v), 6)) for k, v in s.items()))


def _clamp(a, actions):
    if actions:
        return int(np.clip(round(float(a)), 0, actions - 1))
    return float(np.clip(float(a), -1.0, 1.0))


def roll(wm, state, seq):
    s, g = dict(state), 0.0
    for a in seq:
        try:
            ns, r, done = wm.step(dict(s), a)
        except Exception:
            return -1e9
        g += float(r)
        s = ns
        if done:
            break
    return g


def greedy(wm, state, actions, rng=None):
    if not actions:
        return 0.0
    best_a, best_g = 0, -1e9
    for a in range(actions):
        g = roll(wm, state, [a])
        if g > best_g:
            best_g, best_a = g, a
    return best_a


def random_shooting(wm, state, actions, rng, horizon=12, n=64):
    if rng is None:
        rng = np.random.default_rng(0)
    best_a, best_g = 0, -1e9
    for _ in range(n):
        seq = ([int(rng.integers(0, actions)) for _ in range(horizon)] if actions
               else [float(rng.choice(CONT)) for _ in range(horizon)])
        g = roll(wm, state, seq)
        if g > best_g:
            best_g, best_a = g, seq[0]
    return best_a


def bfs_goal(wm, state, actions, rng=None, horizon=40, max_nodes=40000):
    """Goal-directed shortest path to positive reward (discrete, sparse)."""
    if not actions:
        return None
    q = deque([(dict(state), None, 0)])
    seen = {_key(state)}
    nodes = 0
    while q and nodes < max_nodes:
        s, fa, d = q.popleft()
        nodes += 1
        if d >= horizon:
            continue
        for a in range(actions):
            try:
                ns, r, done = wm.step(dict(s), a)
            except Exception:
                continue
            if float(r) > 0:
                return a if fa is None else fa
            if done:
                continue
            k = _key(ns)
            if k in seen:
                continue
            seen.add(k)
            q.append((dict(ns), a if fa is None else fa, d + 1))
    return None


def cem_mpc(wm, state, actions, rng, horizon=15, n=64, iters=4, elite=0.1):
    if actions:
        return None
    if rng is None:
        rng = np.random.default_rng(0)
    mu = np.zeros(horizon); sig = np.ones(horizon); best = np.zeros(horizon)
    for _ in range(iters):
        S = np.clip(rng.normal(mu, sig, size=(n, horizon)), -1.0, 1.0)
        S[0] = np.clip(mu, -1.0, 1.0)
        R = np.array([roll(wm, state, [float(a) for a in S[i]]) for i in range(n)])
        k = max(1, int(elite * n))
        idx = np.argsort(R)[-k:]
        mu = S[idx].mean(0); sig = S[idx].std(0) + 1e-3; best = S[idx[-1]]
    return float(best[0])


TOOLS = {
    "greedy": greedy,
    "shooting": random_shooting,
    "bfs": bfs_goal,
    "cem": cem_mpc,
}

TOOL_DESC = {
    "greedy": "one-step best action by simulating one step (cheap, myopic)",
    "shooting": "random shooting with horizon, maximizes cumulative reward (dense reward)",
    "bfs": "goal-directed shortest path to a positive-reward state (DISCRETE actions, sparse/terminal reward)",
    "cem": "cross-entropy-method MPC (CONTINUOUS actions, dense reward)",
}

DISCRETE_TOOLS = ("greedy", "shooting", "bfs")
CONTINUOUS_TOOLS = ("greedy", "shooting", "cem")


def applicable(actions):
    return DISCRETE_TOOLS if actions else CONTINUOUS_TOOLS
