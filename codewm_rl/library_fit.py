"""Library regression baseline (SINDy-style) for transition data, with no LLM.

Fit on T_fit only. Every numeric state key is predicted as ``s + w @ phi(s, a)``,
where ``phi`` is a fixed library: all monomials of degree <= 3 over the numeric
state values and the action, ``sin x``, ``cos x``, ``x * |x|`` for each state
value, and ``sin x * v``, ``cos x * v`` for each state value ``x`` and each
variable ``v``. Reward is least squares on ``phi(s, a)`` or ``phi(next, a)``,
whichever matches more T_fit rewards. Done is a one-feature threshold on the
predicted next state, or always False when T_fit has no done. Keys whose T_fit
values are all integers are rounded. Non-numeric keys are copied.

A program's pass on a cell counts as induction only when this baseline fails
the same cell.

``extended=True`` (library version ``lib-v2``) adds, for each state value ``x``
and each variable ``v``, ``exp(-x^2)``, ``tanh x``, ``x/(1+x^2)`` and each of
those times ``v``. The default stays ``lib-v1`` so earlier judgements do not move.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from codewm_rl.gate import certified, evaluate

LIBRARY_VERSION = "lib-v1"
LIBRARY_VERSION_V2 = "lib-v2"


def _number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def numeric_keys(transitions: list) -> list[str]:
    first = transitions[0]
    return [key for key in sorted(first["next"]) if _number(first["next"][key]) and _number(first["s"].get(key))]


def _action_values(action) -> list[float]:
    if _number(action):
        return [float(action)]
    if isinstance(action, (list, tuple, np.ndarray)):
        return [float(x) for x in np.ravel(action) if _number(x)]
    return []


def features(state: dict, action, keys: list[str], extended: bool = False) -> np.ndarray:
    xs = [float(state[key]) for key in keys]
    vs = xs + _action_values(action)
    out = [1.0]
    for degree in (1, 2, 3):
        for combo in itertools.combinations_with_replacement(range(len(vs)), degree):
            prod = 1.0
            for i in combo:
                prod *= vs[i]
            out.append(prod)
    for x in xs:
        sx, cx = math.sin(x), math.cos(x)
        out.extend((sx, cx, x * abs(x)))
        for v in vs:
            out.extend((sx * v, cx * v))
    if extended:
        for x in xs:
            gauss = math.exp(-x * x)
            tanh = math.tanh(x)
            rat = x / (1.0 + x * x)
            out.extend((gauss, tanh, rat))
            for v in vs:
                out.extend((gauss * v, tanh * v, rat * v))
    return np.array(out, dtype=float)


def _integral(values) -> bool:
    return all(float(v).is_integer() for v in values)


def _lstsq(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coef


class LibraryModel:
    def __init__(self, keys, state_w, state_round, reward_w, reward_on_next, reward_round, done_rule,
                 extended: bool = False):
        self.keys = keys
        self.state_w = state_w
        self.state_round = state_round
        self.reward_w = reward_w
        self.reward_on_next = reward_on_next
        self.reward_round = reward_round
        self.done_rule = done_rule
        self.extended = extended

    def step(self, state, action):
        phi = features(state, action, self.keys, self.extended)
        nxt = dict(state)
        for key in self.keys:
            value = float(state[key]) + float(phi @ self.state_w[key])
            nxt[key] = float(round(value)) if self.state_round[key] else value
        source = features(nxt, action, self.keys, self.extended) if self.reward_on_next else phi
        reward = float(source @ self.reward_w)
        if self.reward_round:
            reward = float(round(reward))
        return nxt, reward, self._done(nxt)

    def _done(self, nxt: dict) -> bool:
        if self.done_rule is None:
            return False
        key, mode, cut = self.done_rule
        value = float(nxt[key])
        if mode == "abs":
            return abs(value) > cut
        if mode == "gt":
            return value > cut
        return value < cut


def _done_rule(transitions: list, keys: list[str]):
    labels = [bool(t.get("done", False)) for t in transitions]
    if not any(labels):
        return None
    best = None
    for key in keys:
        for mode in ("abs", "gt", "lt"):
            vals = []
            for t in transitions:
                v = float(t["next"][key])
                vals.append(abs(v) if mode == "abs" else v)
            pos = [v for v, y in zip(vals, labels) if y]
            neg = [v for v, y in zip(vals, labels) if not y]
            if mode == "lt":
                cut = (max(pos) + min(neg)) / 2 if neg else max(pos) + 1.0
                acc = sum((v < cut) == y for v, y in zip(vals, labels))
            else:
                cut = (min(pos) + max(neg)) / 2 if neg else min(pos) - 1.0
                acc = sum((v > cut) == y for v, y in zip(vals, labels))
            if best is None or acc > best[0]:
                best = (acc, (key, mode, cut))
    return best[1]


def fit_library(transitions: list, kind: str = "cont", extended: bool = False) -> LibraryModel:
    keys = numeric_keys(transitions)
    design = np.vstack([features(t["s"], t["a"], keys, extended) for t in transitions])
    state_w, state_round = {}, {}
    for key in keys:
        target = np.array([float(t["next"][key]) - float(t["s"][key]) for t in transitions])
        state_w[key] = _lstsq(design, target)
        state_round[key] = _integral(t["next"][key] for t in transitions)
    rewards = np.array([float(t.get("r", 0.0)) for t in transitions])
    reward_round = _integral(rewards)
    done_rule = _done_rule(transitions, keys)
    next_design = np.vstack([features(t["next"], t["a"], keys, extended) for t in transitions])
    best = None
    for on_next, mat in ((False, design), (True, next_design)):
        model = LibraryModel(
            keys, state_w, state_round, _lstsq(mat, rewards), on_next, reward_round, done_rule, extended,
        )
        score = evaluate(model, transitions, kind)["reward_match"]
        if best is None or score > best[0]:
            best = (score, model)
    return best[1]


def score_library(fit_rows: list, fresh_rows: list, kind: str = "cont", extended: bool = False) -> dict:
    """Whether the library baseline certifies on fresh. Coefficients use T_fit only."""
    if not fit_rows or not fresh_rows:
        return {"library": False, "library_fresh": None}
    try:
        result = evaluate(fit_library(fit_rows, kind, extended), fresh_rows, kind)
    except (np.linalg.LinAlgError, ValueError):
        return {"library": False, "library_fresh": None, "library_error": "fit"}
    return {
        "library": bool(certified(result, kind)),
        "library_fresh": float(result["all_match"]),
    }


def counts_as_induction(last_certified: bool, linear: bool, quadratic: bool, library: bool) -> bool:
    """A pass counts only when the linear, quadratic, and library baselines all fail."""
    return bool(last_certified and not linear and not quadratic and not library)
