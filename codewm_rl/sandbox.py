"""Restricted exec helpers for teacher-generated world-model code."""

from __future__ import annotations

import math
import re
import traceback
from typing import Any, Iterable


FENCE_RE = re.compile(r"```(?:python)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_python(text: str) -> str:
    """Prefer fenced python blocks; else return stripped text."""
    blocks = FENCE_RE.findall(text or "")
    if blocks:
        return max((b.strip() for b in blocks), key=len)
    return (text or "").strip()


ALLOWED_IMPORTS = frozenset({"math"})
FORBIDDEN_NAMES = frozenset({
    "__import__", "__builtins__", "globals", "locals", "vars", "eval", "exec", "compile",
    "open", "breakpoint", "input", "memoryview",
})
FORBIDDEN_ATTRS = frozenset({
    "_getframe", "f_back", "f_locals", "f_globals", "f_builtins", "f_code", "gi_frame",
    "gi_code", "cr_frame", "ag_frame", "tb_frame", "tb_next", "__globals__", "__code__",
    "__closure__", "__subclasses__", "__bases__", "__base__", "__mro__", "__dict__",
    "__builtins__", "__import__", "__getattribute__", "__reduce__", "__reduce_ex__",
})


def forbidden_reason(code: str) -> str | None:
    """Why a world-model program may not run, or None.

    A program may import only `math` and may not reach interpreter state: no frame
    walking (sys._getframe(...).f_back.f_locals can read the gate's own transition and
    return the true next state), no globals/locals/eval/exec, no dunder escapes. String
    constants naming those attributes are rejected too, so getattr(x, "f_back") fails.
    """
    import ast

    try:
        tree = ast.parse(extract_python(code))
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import {alias.name} (only math is allowed)"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                return f"from {node.module} import (only math is allowed)"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"name {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            return f"attribute .{node.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in FORBIDDEN_ATTRS:
            return f"string {node.value!r}"
    return None


def load_world_model(code: str) -> tuple[Any | None, str | None]:
    """Exec code and instantiate WorldModel(). Returns (wm, error)."""
    safe_math = {
        "cos": math.cos,
        "sin": math.sin,
        "tan": math.tan,
        "sqrt": math.sqrt,
        "exp": math.exp,
        "log": math.log,
        "fabs": math.fabs,
        "pi": math.pi,
        "pow": math.pow,
        "isnan": math.isnan,
        "isinf": math.isinf,
    }
    safe_builtins = {
        "__build_class__": __build_class__,
        "__name__": "world_model",
        "__import__": __import__,  # models sometimes emit __import__('math')
        "abs": abs,
        "min": min,
        "max": max,
        "int": int,
        "float": float,
        "bool": bool,
        "dict": dict,
        "list": list,
        "tuple": tuple,
        "range": range,
        "len": len,
        "enumerate": enumerate,
        "zip": zip,
        "sum": sum,
        "round": round,
        "isinstance": isinstance,
        "print": print,
        "True": True,
        "False": False,
        "None": None,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        # Allow `import math` style via pre-injected module-like dict OR bare names.
        "math": type("math", (), safe_math)(),
        **safe_math,
    }
    globals_dict: dict[str, Any] = {"__builtins__": safe_builtins}
    locals_dict: dict[str, Any] = {}
    try:
        # Strip import / from-import lines; math helpers are injected.
        cleaned_lines = []
        for ln in code.splitlines():
            s = ln.strip()
            if s.startswith("import ") or s.startswith("from "):
                continue
            cleaned_lines.append(ln)
        cleaned = "\n".join(cleaned_lines)
        compiled = compile(cleaned, "<world_model>", "exec")
        exec(compiled, globals_dict, locals_dict)
        ns = {**globals_dict, **locals_dict}
        cls = ns.get("WorldModel")
        if cls is None:
            return None, "WorldModel class not found in generated code"
        wm = cls()
        if not hasattr(wm, "step"):
            return None, "WorldModel missing step()"
        return wm, None
    except Exception:
        return None, traceback.format_exc(limit=5)


def _infer_keys(transitions: list[dict], state_keys: Iterable[str] | None) -> list[str]:
    if state_keys is not None:
        return list(state_keys)
    if not transitions:
        return []
    obs = transitions[0]["next_obs"]
    skip = {"t", "width", "height"}
    return [k for k in obs.keys() if k not in skip]


def one_step_metrics(
    wm: Any,
    transitions: list[dict],
    *,
    state_keys: Iterable[str] | None = None,
    state_tol: float = 0.0,
    reward_tol: float = 1e-8,
) -> dict[str, Any]:
    """Compare wm.step(obs, action) to real next_obs / reward."""
    n = len(transitions)
    keys = _infer_keys(transitions, state_keys)
    state_ok_n = 0
    reward_ok_n = 0
    errors: list[str] = []
    mismatches: list[dict] = []
    for i, tr in enumerate(transitions):
        try:
            pred = wm.step(tr["obs"], tr["action"])
            if not isinstance(pred, (tuple, list)) or len(pred) < 2:
                errors.append(f"idx={i}: step() must return (next_state, reward, ...)")
                continue
            next_state, reward = pred[0], pred[1]
            if not isinstance(next_state, dict):
                errors.append(f"idx={i}: next_state is not dict")
                continue
            ok_state = True
            for k in keys:
                try:
                    pred_v = float(next_state.get(k))
                    true_v = float(tr["next_obs"][k])
                except Exception:
                    ok_state = False
                    break
                tol = state_tol if state_tol > 0 else 1e-9
                if abs(pred_v - true_v) > tol:
                    ok_state = False
                    break
            ok_reward = abs(float(reward) - float(tr["reward"])) <= reward_tol
            if ok_state:
                state_ok_n += 1
            if ok_reward:
                reward_ok_n += 1
            if not (ok_state and ok_reward) and len(mismatches) < 8:
                mismatches.append(
                    {
                        "obs": tr["obs"],
                        "action": tr["action"],
                        "true_next": {k: tr["next_obs"][k] for k in keys},
                        "true_reward": tr["reward"],
                        "pred_next": {k: next_state.get(k) for k in keys},
                        "pred_reward": reward,
                    }
                )
        except Exception:
            errors.append(f"idx={i}: {traceback.format_exc(limit=2)}")
            if len(errors) >= 5:
                break
    return {
        "n": n,
        "state_acc": state_ok_n / max(n, 1),
        "reward_acc": reward_ok_n / max(n, 1),
        "n_errors": len(errors),
        "errors": errors[:5],
        "mismatches": mismatches,
        "state_keys": keys,
        "state_tol": state_tol,
    }
