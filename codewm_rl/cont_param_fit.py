"""AST-level continuous constant auto-fitting for Factored Python `StateModel`s.

When `kind == "cont"`, a small LLM often writes the right symbolic ODE/integrator
structure (e.g. Euler cart-pole or cosine hill-car) with approximate numeric
constants or flipped action signs. This module automatically identifies float
literals and int-keyed action-map values inside `StateModel`, fits them on `T_fit`
ONLY using `scipy.optimize.least_squares` with Gate v3 relative scaling, and
rewrites the fitted floats directly back into standalone Python source.

The fitted code is accepted ONLY if it strictly improves `T_fit` exact match
(or matches it with strictly lower relative MSE), so it can never degrade a model.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import io
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from codewm_rl.factored_py import eval_state_phase, extract_clean_python
from codewm_rl.gate import _call_with_timeout, field_scales
from codewm_rl.sandbox import forbidden_reason

CONT_FIT_VERSION = "cont-param-fit-v1"
_BIG = 1e3


def _is_num_const(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return -float(node.operand.value)
    return None


def _is_int_keyed_dict(node: ast.Dict) -> bool:
    return bool(node.keys) and all(
        isinstance(k, ast.Constant) and isinstance(k.value, int) and not isinstance(k.value, bool)
        for k in node.keys
    )


class _ParamRewriter(ast.NodeTransformer):
    """Replace tunable float literals and action-map numeric values with `self._FIT_P[i]`."""

    def __init__(self, max_params: int = 16):
        self.max_params = max_params
        self.init_vals: list[float] = []
        self._in_skip_call = False
        self._in_if_test = False

    def _add(self, val: float) -> ast.AST:
        idx = len(self.init_vals)
        self.init_vals.append(float(val))
        return ast.Subscript(
            value=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr="_FIT_P", ctx=ast.Load()),
            slice=ast.Constant(value=idx),
            ctx=ast.Load(),
        )

    def visit_If(self, node: ast.If) -> ast.AST:
        # Keep guard tests untouched (e.g. `if math.isnan(...)`, `if x < -1.2`) unless explicitly tuned
        prev = self._in_if_test
        self._in_if_test = True
        node.test = self.visit(node.test)
        self._in_if_test = prev
        # Skip nan/inf fallback reset bodies so we don't waste params on `0.0`
        test_src = ast.unparse(node.test)
        if "isnan" in test_src or "isinf" in test_src:
            return node
        node.body = [self.visit(s) for s in node.body]
        node.orelse = [self.visit(s) for s in node.orelse]
        return node

    def visit_Dict(self, node: ast.Dict) -> ast.AST:
        if _is_int_keyed_dict(node):
            new_vals = []
            for v in node.values:
                num = _is_num_const(v)
                if num is not None and len(self.init_vals) < self.max_params:
                    new_vals.append(self._add(num))
                else:
                    new_vals.append(self.visit(v))
            node.values = new_vals
            return node
        node.values = [self.visit(v) for v in node.values]
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        if fn_name in ("range", "len", "int", "round"):
            return node
        if fn_name == "get":
            # Visit dict object (`{0: ...}.get(...)`), leave default fallback arg untouched
            node.func = self.visit(node.func)
            return node
        return self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        if not self._in_if_test and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            if isinstance(node.operand.value, float) and len(self.init_vals) < self.max_params:
                return self._add(-float(node.operand.value))
        return self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if not self._in_if_test and isinstance(node.value, float) and len(self.init_vals) < self.max_params:
            return self._add(float(node.value))
        return node


class _ParamWriter(ast.NodeTransformer):
    """Substitute `self._FIT_P[i]` back to clean rounded float literals."""

    def __init__(self, vals: list[float]):
        self.vals = vals

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if (
            isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "self"
            and node.value.attr == "_FIT_P"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            v = float(self.vals[node.slice.value])
            # Clean 8-sig-fig float literal
            v = float(f"{v:.8g}")
            if v < 0:
                return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-v))
            return ast.Constant(value=v)
        return self.generic_visit(node)


def _numeric_keys(transitions: list[dict]) -> list[str]:
    if not transitions:
        return []
    return [
        k
        for k in sorted(transitions[0]["next"])
        if isinstance(transitions[0]["next"][k], (int, float))
        and not isinstance(transitions[0]["next"][k], bool)
    ]


def _compile_state_cls(source: str):
    reason = forbidden_reason(source)
    if reason:
        return None
    ns: dict[str, Any] = {}
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            _call_with_timeout(exec, source, ns, seconds=2.0)
    except Exception:
        return None
    for name in ("StateModel", "WorldModel"):
        cls = ns.get(name)
        if isinstance(cls, type):
            return cls
    return None


def _eval_residuals(
    cls,
    params: np.ndarray,
    rows: list[dict],
    keys: list[str],
    scales: dict[str, float],
) -> np.ndarray:
    wm = cls()
    wm._FIT_P = [float(x) for x in params]
    pred_fn = getattr(wm, "predict_state", None)
    if not callable(pred_fn):
        step_fn = getattr(wm, "step", None)
        if not callable(step_fn):
            return np.full(len(rows) * len(keys), _BIG, dtype=float)
        pred_fn = lambda s, a: step_fn(s, a)[0]  # noqa: E731

    out = np.empty(len(rows) * len(keys), dtype=float)
    slot = 0
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        for r in rows:
            try:
                pred = _call_with_timeout(pred_fn, copy.deepcopy(r["s"]), r["a"], seconds=0.15)
            except Exception:
                out[slot : slot + len(keys)] = _BIG
                slot += len(keys)
                continue
            if not isinstance(pred, dict):
                out[slot : slot + len(keys)] = _BIG
                slot += len(keys)
                continue
            for k in keys:
                true = float(r["next"][k])
                denom = max(abs(true), float(scales.get(k, 0.0)), 1e-6)
                try:
                    got = float(pred[k])
                    out[slot] = (got - true) / denom
                except (KeyError, TypeError, ValueError):
                    out[slot] = _BIG
                slot += 1
    np.nan_to_num(out, copy=False, nan=_BIG, posinf=_BIG, neginf=-_BIG)
    np.clip(out, -_BIG, _BIG, out=out)
    return out


def fit_state_constants(
    code: str,
    transitions: list[dict],
    scales: dict[str, float] | None = None,
    *,
    max_rows: int = 80,
    max_params: int = 16,
    max_nfev: int = 60,
) -> tuple[str, dict[str, Any]]:
    """Auto-fit float constants in a continuous-state `StateModel` on `T_fit` only.

    Returns `(best_code, info)` where `best_code` is unchanged unless fitting
    strictly improves `next_match` (or preserves `next_match` with strictly lower MSE).
    """
    clean = extract_clean_python(code or "")
    info: dict[str, Any] = {"version": CONT_FIT_VERSION, "fitted": False, "n_params": 0}
    if not clean or not transitions:
        return clean, info

    scales = scales if scales is not None else field_scales(transitions)
    orig_eval = eval_state_phase(clean, transitions, kind="cont", scales=scales)
    if not orig_eval["compile_ok"]:
        return clean, info
    if orig_eval["next_match"] >= 1.0:
        info["orig_match"] = 1.0
        return clean, info

    try:
        tree = ast.parse(clean)
    except SyntaxError:
        return clean, info

    # Locate StateModel/WorldModel class and rewrite tunable constants inside predict_state/step
    rewriter = _ParamRewriter(max_params=max_params)
    found_cls = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("StateModel", "WorldModel"):
            found_cls = True
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in ("predict_state", "step"):
                    rewriter.visit(item)
            break
    if not found_cls or not rewriter.init_vals:
        return clean, info

    ast.fix_missing_locations(tree)
    param_src = ast.unparse(tree)
    cls = _compile_state_cls(param_src)
    if cls is None:
        return clean, info

    keys = _numeric_keys(transitions)
    if not keys:
        return clean, info

    # Evenly spaced subsample for fast nonlinear least-squares
    if len(transitions) > max_rows:
        idxs = np.linspace(0, len(transitions) - 1, max_rows, dtype=int)
        sub = [transitions[int(i)] for i in idxs]
    else:
        sub = transitions

    x0 = np.array(rewriter.init_vals, dtype=float)
    info["n_params"] = len(x0)
    info["orig_match"] = float(orig_eval["next_match"])

    def _res_fn(vals: np.ndarray) -> np.ndarray:
        return _eval_residuals(cls, vals, sub, keys, scales)

    orig_vec = _res_fn(x0)
    orig_mse = float(np.mean(orig_vec * orig_vec))
    best_x = x0.copy()
    best_mse = orig_mse

    rng = np.random.default_rng(0)
    starts = [
        x0,
        -x0,
        np.where(np.abs(x0) > 1e-6, x0 * rng.uniform(0.5, 2.0, size=len(x0)), rng.uniform(-0.5, 0.5, size=len(x0))),
        rng.uniform(-2.0, 2.0, size=len(x0)),
    ]
    for st in starts:
        try:
            sol = least_squares(
                _res_fn,
                np.array(st, dtype=float),
                method="trf",
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
                max_nfev=max_nfev,
            )
            vec = _res_fn(sol.x)
            mse = float(np.mean(vec * vec))
            if mse < best_mse:
                best_mse = mse
                best_x = np.array(sol.x, dtype=float)
        except Exception:
            continue

    writer = _ParamWriter([float(v) for v in best_x])
    new_tree = writer.visit(copy.deepcopy(tree))
    ast.fix_missing_locations(new_tree)
    fitted_code = ast.unparse(new_tree)

    fit_eval = eval_state_phase(fitted_code, transitions, kind="cont", scales=scales)
    info["orig_mse"] = round(orig_mse, 8)
    info["fitted_mse"] = round(best_mse, 8)
    info["fitted_match"] = float(fit_eval["next_match"])

    improved = fit_eval["compile_ok"] and (
        fit_eval["next_match"] > orig_eval["next_match"]
        or (fit_eval["next_match"] == orig_eval["next_match"] and best_mse < orig_mse * 0.85)
    )
    if improved:
        info["fitted"] = True
        return fitted_code, info
    return clean, info
