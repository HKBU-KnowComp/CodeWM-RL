"""Fit placeholder constants in a WorldModel, using only the transitions given.

The program may declare ``PARAMS`` as a class attribute, a dict of floats.
``step`` reads them with ``self.PARAMS``. ``fit_params`` replaces those literals
with a least-squares solution and returns ordinary code for the gate. A program
without ``PARAMS`` is returned unchanged. This module never loads a fresh set.
"""

from __future__ import annotations

import ast
import signal

import numpy as np
from scipy.optimize import least_squares

from codewm_rl.sandbox import extract_python

PARAM_INSTRUCTION = (
    "Unknown constants belong in a class attribute PARAMS, a dict mapping each "
    "parameter name to a float initial value. Inside step, read them with "
    "self.PARAMS[\"name\"]. Do not guess the numeric values."
)

_SEED = 0
_N_STARTS = 8
_BIG = 1e3
_STEP_SECONDS = 0.2


class _Timeout(Exception):
    pass


def _limited(fn, *args, seconds: float):
    def _handler(signum, frame):
        raise _Timeout(f"exceeded {seconds:.1f}s")

    try:
        previous = signal.signal(signal.SIGALRM, _handler)
    except ValueError:
        return fn(*args)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _numeric_keys(transitions: list) -> list[str]:
    keys = []
    for key in sorted(transitions[0]["next"]):
        if _is_number(transitions[0]["next"][key]):
            keys.append(key)
    return keys


def _read_params(code: str) -> tuple[ast.Dict, list[str], list[float]] | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != "WorldModel":
            continue
        for stmt in node.body:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else []
            if not any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in targets):
                continue
            if not isinstance(stmt.value, ast.Dict):
                return None
            names, values = [], []
            for key, val in zip(stmt.value.keys, stmt.value.values):
                if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                    return None
                if not isinstance(val, ast.Constant) or not _is_number(val.value):
                    return None
                names.append(key.value)
                values.append(float(val.value))
            return stmt.value, names, values
    return None


def _load_class(code: str):
    from codewm_rl.sandbox import forbidden_reason
    reason = forbidden_reason(code)
    if reason:
        raise ValueError(f"forbidden: {reason}")
    ns: dict = {}
    _limited(exec, code, ns, seconds=2.0)
    return ns["WorldModel"]


def _residual_vector(cls, names: list[str], values: np.ndarray, transitions: list, keys: list[str]) -> np.ndarray:
    cls.PARAMS = {name: float(val) for name, val in zip(names, values)}
    wm = cls()
    out = np.empty(len(transitions) * (len(keys) + 1), dtype=float)
    slot = 0
    for trans in transitions:
        try:
            pred, reward, _done = _limited(wm.step, dict(trans["s"]), trans["a"], seconds=_STEP_SECONDS)
        except Exception:
            out[slot:slot + len(keys) + 1] = _BIG
            slot += len(keys) + 1
            continue
        if not isinstance(pred, dict):
            out[slot:slot + len(keys) + 1] = _BIG
            slot += len(keys) + 1
            continue
        for key in keys:
            true = float(trans["next"][key])
            try:
                got = float(pred[key])
            except (KeyError, TypeError, ValueError):
                out[slot] = _BIG
            else:
                out[slot] = (got - true) / max(abs(true), 1e-3)
            slot += 1
        try:
            got_r = float(reward)
            true_r = float(trans.get("r", 0.0))
            out[slot] = (got_r - true_r) / max(abs(true_r), 1e-3)
        except (TypeError, ValueError):
            out[slot] = _BIG
        slot += 1
    np.nan_to_num(out, copy=False, nan=_BIG, posinf=_BIG, neginf=-_BIG)
    np.clip(out, -_BIG, _BIG, out=out)
    return out


def _replace_params(code: str, node: ast.Dict, names: list[str], values: np.ndarray) -> str:
    lines = code.splitlines(keepends=True)
    start = sum(len(lines[i]) for i in range(node.lineno - 1)) + node.col_offset
    end = sum(len(lines[i]) for i in range(node.end_lineno - 1)) + node.end_col_offset
    body = ", ".join(f"{name!r}: {float(val)!r}" for name, val in zip(names, values))
    return code[:start] + "{" + body + "}" + code[end:]


def fit_params(code: str, transitions: list, kind: str) -> tuple[str, list[float]]:
    """Solve ``PARAMS`` on ``transitions`` only. ``kind`` is ``disc`` or ``cont``.

    Returns the code with the winning numbers written into the ``PARAMS`` literal,
    and the sum of squares at each starting point. No ``PARAMS`` means the text
    and an empty residual list come back unchanged.
    """
    if kind not in ("disc", "cont"):
        raise ValueError(f"kind must be disc or cont, got {kind!r}")
    extracted = extract_python(code or "")
    found = _read_params(extracted)
    if found is None or not found[1] or not transitions:
        return code, []
    node, names, init = found
    keys = _numeric_keys(transitions)
    if not keys:
        return code, []
    try:
        cls = _load_class(extracted)
    except Exception:
        return code, []
    width = len(transitions) * (len(keys) + 1)
    x0 = np.array(init, dtype=float)
    rng = np.random.default_rng(_SEED)
    starts = [x0]
    while len(starts) < _N_STARTS:
        starts.append(rng.uniform(-10.0, 10.0, size=len(names)))

    def residual(values: np.ndarray) -> np.ndarray:
        try:
            return _residual_vector(cls, names, values, transitions, keys)
        except Exception:
            return np.full(width, _BIG)

    costs: list[float] = []
    best_x = x0
    best_cost = float("inf")
    for start in starts:
        try:
            solved = least_squares(
                residual, np.array(start, dtype=float), method="trf",
                ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=40,
            )
            vec = residual(solved.x)
            cost = float(np.dot(vec, vec))
            chosen = np.array(solved.x, dtype=float)
        except Exception:
            cost = float(width * _BIG * _BIG)
            chosen = np.array(start, dtype=float)
        costs.append(cost)
        if cost < best_cost:
            best_cost = cost
            best_x = chosen
    return _replace_params(extracted, node, names, best_x), costs
