"""World-model DSL: the model writes structure, tools fill constants.

A program is JSON. Every expression is a whitelisted Python expression; there
are no statements, loops, attribute access, or imports, so a program that
parses always runs. The same format covers discrete rules (integer holes
``?`` filled by enumeration) and smooth dynamics (``fit`` cases whose
coefficients are least squares on T_fit).

Language (this text is also what a writer is shown)::

    {
      "let":    {"NAME": EXPR, ...},     # computed in order on the current state
      "next":   {"KEY": RULE, ...},      # state keys not listed are copied unchanged
      "reward": RULE,                    # default 0.0
      "done":   RULE                     # default False
    }

    RULE  := EXPR | {"fit": [TERM, ...]} | [CASE, ..., CASE]
    CASE  := {"if": COND, "then": EXPR} | {"if": COND, "fit": [TERM, ...]}
           | {"then": EXPR} | {"fit": [TERM, ...]}          # default, must be last

    Names in expressions: current state keys, ``a`` (the action), names from
    ``let``, and ``KEY_n`` (the next value of KEY; reward and done may read any
    of them, a next rule may read the others as long as there is no cycle).
    Operators: + - * / // % **, comparisons incl. ``in``, and/or/not,
    ``x if c else y``, indexing ``grid[y][x]``, list literals ``[1, 0, -1, 0][d]``,
    string literals. Functions: min max abs clamp(x, lo, hi) sign floor sqrt
    exp tanh sin cos.
    ``?`` is an integer hole in [-10, 10], filled by search on T_fit (at most 3
    per rule, none inside ``let``).
    ``fit`` cases: for a next key, ``next = KEY + sum_i c_i * TERM_i``; for the
    reward, ``r = sum_i c_i * TERM_i``. Write ``"1"`` as a term for a constant.
    Cases are tried in order; the first whose ``if`` holds is used. When no case
    matches, a next key keeps its value, the reward is 0.0 and done is False.

    dsl-v2 additions:
    ``let`` values may also be case lists ``[{"if": COND, "then": EXPR}, ..., {"then": EXPR}]``
    (no holes, no fit). ``"extends": "NAME"`` starts from a prelude program
    (configs/dsl_preludes_v2.json): its lets come first, a ``let`` or ``next`` entry
    with the same name replaces the prelude's, and reward / done replace the
    prelude's when given.
    Grid and object functions (grid is a list of row strings; an object is a dict
    with t, c, x, y and, for doors, state; o["t"] reads a field):
      setcell(grid, x, y, ch)        grid with one cell replaced
      at(objs, x, y)                 the object at (x, y) or None
      get(o, field, default)         o[field], or default when o is None
      find(objs, t, c)               objects of type t and colour c ("any" matches all)
      without(objs, x, y)            objs minus the object at (x, y)
      with_obj(objs, t, c, x, y)     objs plus a new object, sorted by (y, x, t, c)
      restate(objs, x, y, state)     objs with the door at (x, y) set to state
      mdist(objs, x, y)              smallest |dx| + |dy| to any of objs (99 if none)
      cdist(objs, x, y)              smallest max(|dx|, |dy|) to any of objs (99 if none)
    String functions: words(s) (lower-case words of s, as a list), part(s, sep, i)
    (the i-th piece of s split on sep, "" if missing), len(x).
    Memory: ``"mem": {"NAME": {"init": EXPR, "next": EXPR}, ...}`` (at most 4).
    ``init`` reads the first state of the episode (state keys only); ``next`` is
    computed after each step from everything a reward may read, and is the value
    the following step sees. Expressions read NAME as the current memory value.
    Without ``next`` the memory keeps its initial value.
"""

from __future__ import annotations

import ast
import copy
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np

from codewm_rl.gate import _close, _episode_start, _reward_ok

DSL_VERSION = "dsl-v2"
PRELUDES = Path(__file__).resolve().parents[1] / "configs" / "dsl_preludes_v2.json"
HOLE = "?"
HOLE_RANGE = tuple(sorted(range(-10, 11), key=lambda v: (abs(v), -v)))
MAX_HOLES = 3
MAX_NODES = 200
MAX_CASES = 8
MAX_TERMS = 12
MAX_CONST = 1e6
MAX_STR = 10_000
MAX_MEM = 4


def language_text() -> str:
    """The language section of this module's docstring, as shown to a writer."""
    import textwrap
    body = __doc__.split("Language (this text is also what a writer is shown)::", 1)[1]
    return textwrap.dedent(body).strip() + "\n"


def _clamp(x, lo, hi):
    return min(max(x, lo), hi)


def _sign(x):
    return (x > 0) - (x < 0)


def _objs(objs) -> list:
    return [o for o in (objs or []) if isinstance(o, dict)]


def _setcell(grid, x, y, ch):
    x, y, ch = int(x), int(y), str(ch)
    if len(ch) != 1 or not (0 <= y < len(grid) and 0 <= x < len(grid[y])):
        raise DSLError("setcell out of range")
    out = list(grid)
    out[y] = grid[y][:x] + ch + grid[y][x + 1:]
    return out


def _at(objs, x, y):
    return next((o for o in _objs(objs) if o.get("x") == x and o.get("y") == y), None)


def _get(o, field, default=None):
    return o.get(field, default) if isinstance(o, dict) else default


def _find(objs, t, c):
    return [o for o in _objs(objs) if t in ("any", o.get("t")) and c in ("any", o.get("c"))]


def _without(objs, x, y):
    return [dict(o) for o in _objs(objs) if (o.get("x"), o.get("y")) != (x, y)]


def _with_obj(objs, t, c, x, y):
    out = [dict(o) for o in _objs(objs)] + [{"t": str(t), "c": str(c), "x": int(x), "y": int(y)}]
    return sorted(out, key=lambda o: (o["y"], o["x"], o["t"], o["c"]))


def _restate(objs, x, y, state):
    out = [dict(o) for o in _objs(objs)]
    for o in out:
        if (o.get("x"), o.get("y")) == (x, y) and o.get("t") == "door":
            o["state"] = str(state)
    return out


def _mdist(objs, x, y):
    return min((abs(o["x"] - x) + abs(o["y"] - y) for o in _objs(objs)), default=99)


def _cdist(objs, x, y):
    return min((max(abs(o["x"] - x), abs(o["y"] - y)) for o in _objs(objs)), default=99)


def _words(s):
    return re.findall(r"[a-z]+", str(s).lower())[:64]


def _part(s, sep, i):
    pieces = str(s).split(str(sep))
    return pieces[int(i)] if -len(pieces) <= int(i) < len(pieces) else ""


FUNCS = {
    "min": min,
    "max": max,
    "abs": abs,
    "clamp": _clamp,
    "sign": _sign,
    "floor": math.floor,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "tanh": math.tanh,
    "sin": math.sin,
    "cos": math.cos,
    "setcell": _setcell,
    "at": _at,
    "get": _get,
    "find": _find,
    "without": _without,
    "with_obj": _with_obj,
    "restate": _restate,
    "mdist": _mdist,
    "cdist": _cdist,
    "words": _words,
    "part": _part,
    "len": len,
}
_ARITY = {"clamp": (3, 3), "min": (2, 4), "max": (2, 4), "setcell": (4, 4), "at": (3, 3), "get": (2, 3),
          "find": (3, 3), "without": (3, 3), "with_obj": (5, 5), "restate": (4, 4), "mdist": (3, 3),
          "cdist": (3, 3), "part": (3, 3)}

_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_CMPOPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)


class DSLError(ValueError):
    pass


def _hole_name(i: int) -> str:
    return f"__h{i}"


def _parse(text: str, n_holes: int = 0) -> tuple[ast.AST, int]:
    """Parse an expression, turning each ``?`` into a fresh hole name."""
    src = str(text).strip()
    if not src:
        raise DSLError("empty expression")
    parts = src.split(HOLE)
    out = parts[0]
    for part in parts[1:]:
        out += _hole_name(n_holes) + part
        n_holes += 1
    try:
        tree = ast.parse(out, mode="eval").body
    except SyntaxError as exc:
        raise DSLError(f"syntax: {exc.msg}") from None
    return tree, n_holes


def _check(node: ast.AST, names: set[str], count: list[int]) -> None:
    count[0] += 1
    if count[0] > MAX_NODES:
        raise DSLError(f"expression longer than {MAX_NODES} nodes")
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            if not math.isfinite(float(v)) or abs(float(v)) > MAX_CONST:
                raise DSLError(f"constant out of range: {v}")
            return
        if isinstance(v, str):
            if len(v) > 64:
                raise DSLError("string literal longer than 64")
            return
        raise DSLError(f"constant type {type(v).__name__}")
    if isinstance(node, ast.Name):
        if node.id not in names and not node.id.startswith("__h"):
            raise DSLError(f"unknown name {node.id}")
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
        _check(node.operand, names, count)
        return
    if isinstance(node, ast.BinOp) and isinstance(node.op, _BINOPS):
        if isinstance(node.op, ast.Pow):
            exp = node.right
            if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, ast.USub):
                exp = exp.operand
            if not (isinstance(exp, ast.Constant) and isinstance(exp.value, (int, float))
                    and abs(float(exp.value)) <= 4):
                raise DSLError("** needs a constant exponent with |e| <= 4")
        _check(node.left, names, count)
        _check(node.right, names, count)
        return
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            _check(value, names, count)
        return
    if isinstance(node, ast.Compare) and all(isinstance(op, _CMPOPS) for op in node.ops):
        _check(node.left, names, count)
        for value in node.comparators:
            _check(value, names, count)
        return
    if isinstance(node, ast.IfExp):
        for part in (node.test, node.body, node.orelse):
            _check(part, names, count)
        return
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Slice):
            raise DSLError("slices are not allowed")
        _check(node.value, names, count)
        _check(node.slice, names, count)
        return
    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) > 32:
            raise DSLError("list literal longer than 32")
        for elt in node.elts:
            _check(elt, names, count)
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS:
        if node.keywords:
            raise DSLError("keyword arguments are not allowed")
        lo, hi = _ARITY.get(node.func.id, (1, 1))
        if not lo <= len(node.args) <= hi:
            raise DSLError(f"{node.func.id} takes {lo}..{hi} arguments")
        for arg in node.args:
            _check(arg, names, count)
        return
    raise DSLError(f"not allowed: {type(node).__name__}")


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class Expr:
    def __init__(self, text: str, names: set[str], n_holes: int = 0):
        tree, end = _parse(text, n_holes)
        _check(tree, names, [0])
        self.text = str(text).strip()
        self.tree = tree
        self.holes = [_hole_name(i) for i in range(n_holes, end)]
        self.reads = _names_in(tree) - set(self.holes)
        self.code = compile(ast.Expression(tree), "<dsl>", "eval")

    def __call__(self, env: dict):
        value = eval(self.code, _GLOBALS, env)  # noqa: S307 - AST is whitelisted in _check
        if isinstance(value, str) and len(value) > MAX_STR:
            raise DSLError("string result too long")
        return value


_GLOBALS = {"__builtins__": {}, **FUNCS}


def _safe(expr: Expr, env: dict):
    try:
        return expr(env), True
    except Exception:  # noqa: BLE001 - any runtime error is a wrong prediction
        return None, False


class Case:
    def __init__(self, cond: Expr | None, then: Expr | None, terms: list[Expr] | None):
        self.cond = cond
        self.then = then
        self.terms = terms
        self.coef: np.ndarray | None = None


class Rule:
    """Ordered cases for one target. ``kind`` is ``state``, ``reward``, or ``done``."""

    def __init__(self, spec, names: set[str], kind: str):
        self.kind = kind
        self.cases: list[Case] = []
        n_holes = 0
        if isinstance(spec, (str, int, float, bool)):
            spec = [{"then": str(spec)}]
        elif isinstance(spec, dict):
            spec = [spec]
        if not isinstance(spec, list) or not spec:
            raise DSLError(f"{kind} rule must be an expression, a fit, or a list of cases")
        if len(spec) > MAX_CASES:
            raise DSLError(f"more than {MAX_CASES} cases")
        for i, item in enumerate(spec):
            if not isinstance(item, dict):
                raise DSLError("each case must be an object")
            unknown = set(item) - {"if", "then", "fit"}
            if unknown:
                raise DSLError(f"unknown case fields {sorted(unknown)}")
            if ("then" in item) == ("fit" in item):
                raise DSLError("each case needs exactly one of then / fit")
            cond = None
            if "if" in item:
                cond = Expr(item["if"], names, n_holes)
                n_holes += len(cond.holes)
            elif i != len(spec) - 1:
                raise DSLError("a case without if must be last")
            then = terms = None
            if "then" in item:
                then = Expr(item["then"], names, n_holes)
                n_holes += len(then.holes)
            else:
                if kind == "done":
                    raise DSLError("done cannot use fit")
                raw = item["fit"]
                if not isinstance(raw, list) or not raw or len(raw) > MAX_TERMS:
                    raise DSLError(f"fit needs 1..{MAX_TERMS} terms")
                terms = []
                for text in raw:
                    expr = Expr(text, names, n_holes)
                    if expr.holes:
                        raise DSLError("holes are not allowed inside fit terms")
                    terms.append(expr)
            self.cases.append(Case(cond, then, terms))
        self.holes = [_hole_name(i) for i in range(n_holes)]
        if len(self.holes) > MAX_HOLES:
            raise DSLError(f"more than {MAX_HOLES} holes in one rule")
        self.reads = set()
        for case in self.cases:
            for expr in [case.cond, case.then, *(case.terms or [])]:
                if expr is not None:
                    self.reads |= expr.reads
        self.fill = {h: 0 for h in self.holes}

    def pick(self, env: dict) -> int:
        for i, case in enumerate(self.cases):
            if case.cond is None:
                return i
            value, ok = _safe(case.cond, env)
            if ok and bool(value):
                return i
        return -1

    def value(self, env: dict, current):
        index = self.pick(env)
        if index < 0:
            return self._default(current)
        case = self.cases[index]
        if case.then is not None:
            value, ok = _safe(case.then, env)
            return value if ok else None
        if case.coef is None:
            return None
        cols = [_safe(t, env) for t in case.terms]
        if not all(ok for _v, ok in cols):
            return None
        total = float(np.dot(case.coef, [float(v) for v, _ok in cols]))
        return (float(current) + total) if self.kind == "state" else total

    def _default(self, current):
        if self.kind == "state":
            return current
        if self.kind == "reward":
            return 0.0
        return False


def _env_for(state: dict, action, lets: list, fill: dict, mem: dict | None = None) -> dict | None:
    env = dict(state)
    env["a"] = action
    env.update(mem or {})
    env.update(fill)
    for name, expr in lets:
        value, ok = _safe(expr, env)
        if not ok:
            return None
        env[name] = value
    return env


def _act(action):
    if isinstance(action, (list, tuple, np.ndarray)):
        flat = np.ravel(action)
        return float(flat[0]) if len(flat) == 1 else [float(x) for x in flat]
    return action


class LetCases:
    """A let value written as cases: the ``then`` of the first case whose ``if`` holds."""

    def __init__(self, spec: list, names: set[str]):
        if not spec or len(spec) > MAX_CASES:
            raise DSLError(f"let cases need 1..{MAX_CASES} cases")
        self.cases: list[tuple[Expr | None, Expr]] = []
        for i, item in enumerate(spec):
            if not isinstance(item, dict) or set(item) - {"if", "then"} or "then" not in item:
                raise DSLError("each let case is {\"if\": COND, \"then\": EXPR} or a last {\"then\": EXPR}")
            if "if" not in item and i != len(spec) - 1:
                raise DSLError("a case without if must be last")
            cond = Expr(item["if"], names) if "if" in item else None
            self.cases.append((cond, Expr(item["then"], names)))
        self.holes = [h for cond, then in self.cases for e in (cond, then) if e is not None for h in e.holes]
        self.reads = set().union(*[e.reads for cond, then in self.cases for e in (cond, then) if e is not None])

    def __call__(self, env: dict):
        for cond, then in self.cases:
            if cond is None or bool(cond(env)):
                return then(env)
        return None


def load_prelude(name: str) -> dict:
    preludes = json.loads(PRELUDES.read_text())
    if name.startswith("_") or name not in preludes:
        raise DSLError(f"unknown prelude {name}")
    return preludes[name]


def expand(spec: dict) -> dict:
    """The program with its prelude merged in (``extends`` resolved)."""
    if "extends" not in spec:
        return spec
    base = load_prelude(str(spec["extends"]))
    lets = dict(base.get("let") or {})
    lets.update(spec.get("let") or {})
    out = {"let": lets, "next": {**(base.get("next") or {}), **(spec.get("next") or {})},
           "mem": {**(base.get("mem") or {}), **(spec.get("mem") or {})}}
    for field in ("reward", "done"):
        if field in spec or field in base:
            out[field] = spec[field] if field in spec else base[field]
    return out


class Program:
    """A parsed program for one environment's key set. Call ``fit`` before ``step``."""

    def __init__(self, spec: dict, keys: list[str]):
        if not isinstance(spec, dict):
            raise DSLError("program must be a JSON object")
        unknown = set(spec) - {"let", "next", "reward", "done", "extends", "mem"}
        if unknown:
            raise DSLError(f"unknown program fields {sorted(unknown)}")
        self.spec = copy.deepcopy(spec)
        spec = expand(spec)
        self.keys = list(keys)
        mem = spec.get("mem") or {}
        if not isinstance(mem, dict) or len(mem) > MAX_MEM:
            raise DSLError(f"mem must be an object with at most {MAX_MEM} entries")
        for name, item in mem.items():
            if (not str(name).isidentifier() or name in keys or name == "a" or name.endswith("_n")
                    or name.startswith("__") or not isinstance(item, dict) or set(item) - {"init", "next"}
                    or "init" not in item):
                raise DSLError(f"bad mem entry {name}: needs {{\"init\": EXPR, \"next\": EXPR}}")
        self.mem_init = [(n, Expr(item["init"], set(keys))) for n, item in mem.items()]
        base = set(keys) | {"a"} | set(mem)
        self.lets: list[tuple[str, Expr | LetCases]] = []
        for name, text in (spec.get("let") or {}).items():
            if not str(name).isidentifier() or name in base or name.endswith("_n") or name.startswith("__"):
                raise DSLError(f"bad let name {name}")
            seen = {n for n, _ in self.lets}
            expr = LetCases(text, base | seen) if isinstance(text, list) else Expr(text, base | seen)
            if expr.holes:
                raise DSLError("holes are not allowed inside let")
            self.lets.append((name, expr))
        let_names = {n for n, _ in self.lets}
        next_names = {f"{k}_n" for k in keys}
        names = base | let_names | next_names
        self.rules: dict[str, Rule] = {}
        for key, rule in (spec.get("next") or {}).items():
            if key not in keys:
                raise DSLError(f"next has unknown key {key}")
            self.rules[key] = Rule(rule, names, "state")
        self.order = self._order()
        self.reward = Rule(spec.get("reward", "0.0"), names, "reward")
        self.done = Rule(spec.get("done", "False"), names, "done")
        self.mem_next = [(n, Expr(item["next"], names)) for n, item in mem.items() if "next" in item]
        for _n, expr in [*self.mem_init, *self.mem_next]:
            if expr.holes:
                raise DSLError("holes are not allowed inside mem")
        self.mem: dict | None = None
        self.fitted = False

    def reset(self, state) -> None:
        """Start an episode: memory takes its init values on the first state."""
        env = dict(state)
        self.mem = {n: _safe(expr, env)[0] for n, expr in self.mem_init}

    def _advance(self, env: dict) -> None:
        new = dict(self.mem or {})
        for name, expr in self.mem_next:
            new[name] = _safe(expr, env)[0]
        self.mem = new

    def _order(self) -> list[str]:
        deps = {k: {r[:-2] for r in rule.reads if r.endswith("_n") and r[:-2] in self.keys}
                for k, rule in self.rules.items()}
        order, state = [], {}

        def visit(k, stack):
            if state.get(k) == 2:
                return
            if state.get(k) == 1:
                raise DSLError("next rules read each other in a cycle: " + " -> ".join([*stack, k]))
            state[k] = 1
            for d in sorted(deps.get(k, ())):
                if d in self.rules:
                    visit(d, [*stack, k])
            state[k] = 2
            order.append(k)

        for k in sorted(self.rules):
            visit(k, [])
        return order

    def _teacher_env(self, row) -> dict | None:
        """Env with the observed next values, used to fit one rule at a time."""
        env = _env_for(row["s"], _act(row["a"]), self.lets, {}, self.mem)
        if env is None:
            return None
        for k in self.keys:
            env[f"{k}_n"] = row["next"][k]
        return env

    def fit(self, rows: list, kind: str) -> dict:
        """Fill holes and fit coefficients on ``rows`` (T_fit only). Returns per-target T_fit hits."""
        envs = []
        self.mem = None
        for i, row in enumerate(rows):
            if self.mem is None or _episode_start(rows, i):
                self.reset(row["s"])
            env = self._teacher_env(row)
            envs.append(env)
            if env is not None:
                self._advance(env)
        self.mem = None
        report = {}
        for key, rule in self.rules.items():
            targets = [row["next"][key] for row in rows]
            currents = [row["s"][key] for row in rows]
            report[key] = _fit_rule(rule, envs, targets, currents, kind)
        report["reward"] = _fit_rule(self.reward, envs, [row.get("r", 0.0) for row in rows], None, kind)
        report["done"] = _fit_rule(self.done, envs, [bool(row.get("done", False)) for row in rows], None, kind)
        self.fitted = True
        return report

    def step(self, state, action):
        act = _act(action)
        if self.mem is None:
            self.reset(state)
        env = _env_for(state, act, self.lets, {}, self.mem)
        nxt = copy.deepcopy(dict(state))
        if env is None:
            return nxt, 0.0, False
        for k in self.keys:
            env[f"{k}_n"] = state[k]
        for key in self.order:
            rule = self.rules[key]
            local = dict(env)
            local.update(rule.fill)
            value = rule.value(local, state[key])
            nxt[key] = value
            env[f"{key}_n"] = value
        local = dict(env)
        local.update(self.reward.fill)
        reward = self.reward.value(local, None)
        local = dict(env)
        local.update(self.done.fill)
        done = self.done.value(local, None)
        if self.mem_next:
            self._advance(env)
        return nxt, (0.0 if reward is None else reward), bool(done)

    def filled_spec(self) -> dict:
        """The program with holes replaced by their fitted values (coefficients are not inlined)."""
        out = copy.deepcopy(self.spec)
        out["_holes"] = {key: dict(rule.fill) for key, rule in
                         [*self.rules.items(), ("reward", self.reward), ("done", self.done)] if rule.fill}
        out["_coef"] = {}
        for key, rule in [*self.rules.items(), ("reward", self.reward)]:
            coefs = [None if c.coef is None else [float(x) for x in c.coef] for c in rule.cases if c.terms]
            if coefs:
                out["_coef"][key] = coefs
        return out


def _match(pred, real, target_kind: str, kind: str) -> bool:
    if pred is None:
        return False
    if target_kind == "done":
        return bool(pred) is bool(real)
    if target_kind == "reward":
        return _reward_ok(pred, real, kind)
    return _close(pred, real, kind)


def _fit_rule(rule: Rule, envs: list, targets: list, currents: list | None, kind: str) -> dict:
    n = len(targets)
    best = None
    combos = itertools.product(HOLE_RANGE, repeat=len(rule.holes)) if rule.holes else [()]
    for combo in combos:
        fill = dict(zip(rule.holes, combo))
        hits = _score_fill(rule, envs, targets, currents, kind, fill)
        if best is None or hits > best[0]:
            best = (hits, fill, [None if c.coef is None else c.coef.copy() for c in rule.cases])
        if hits == n:
            break
    hits, fill, coefs = best
    rule.fill = fill
    for case, coef in zip(rule.cases, coefs):
        case.coef = coef
    return {"hits": int(hits), "n": n, "holes": dict(fill)}


def _score_fill(rule: Rule, envs, targets, currents, kind, fill) -> int:
    locals_ = []
    assign = []
    for env in envs:
        if env is None:
            locals_.append(None)
            assign.append(-2)
            continue
        local = dict(env)
        local.update(fill)
        locals_.append(local)
        assign.append(rule.pick(local))
    assign = np.array(assign)
    for i, case in enumerate(rule.cases):
        case.coef = None
        if case.terms is None:
            continue
        idx = np.where(assign == i)[0]
        if len(idx) == 0:
            continue
        mat, tgt, keep = [], [], []
        for j in idx:
            cols = [_safe(t, locals_[j]) for t in case.terms]
            if not all(ok for _v, ok in cols):
                continue
            try:
                row = [float(v) for v, _ok in cols]
                y = float(targets[j]) - (float(currents[j]) if rule.kind == "state" else 0.0)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) for x in row) or not math.isfinite(y):
                continue
            mat.append(row)
            tgt.append(y)
        if mat:
            coef, *_ = np.linalg.lstsq(np.array(mat), np.array(tgt), rcond=None)
            case.coef = np.array(coef, dtype=float)
    hits = 0
    for j, local in enumerate(locals_):
        if local is None:
            continue
        pred = rule.value(local, None if currents is None else currents[j])
        hits += int(_match(pred, targets[j], rule.kind, kind))
    return hits


def compile_program(spec: dict, rows: list, kind: str) -> tuple[Program, dict]:
    """Parse ``spec`` for the keys in ``rows`` and fit it on ``rows``. Raises DSLError."""
    keys = sorted(rows[0]["next"])
    program = Program(spec, keys)
    report = program.fit(rows, kind)
    return program, report
