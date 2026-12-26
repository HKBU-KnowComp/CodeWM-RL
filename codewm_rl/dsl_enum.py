"""No-LLM baseline for dsl-v1: bottom-up enumeration with observational equivalence.

Phase 1 enumerates expressions without conditionals, smallest first, once per
pass for all targets of that pass; two expressions that give the same values
on the sampled T_fit rows are kept once. Phase 2 (EUSolver-style divide and
conquer) builds a dsl-v1 case list for each unsolved target from enumerated
terms, each right on some rows, guarded by the smallest enumerated predicates
that separate them. Every candidate that matches the sample is checked on all
T_fit rows through ``wm_dsl``. Fresh transitions are never read.

Passes: (1) next keys from the current state; (2) unsolved next keys, also
reading ``KEY_n`` of solved keys; (3) reward and done, reading ``KEY_n`` of
all solved keys.

Grammar (all expressions are valid dsl-v1 text):
  leaves   numeric state keys, ``a``, ``KEY_n`` (passes 2-3), integer
           constants -1 .. 10, 0.1 .. 0.9 only when a target is non-integer,
           single grid characters
  number   + - * / // % min max abs, ``[t0, ..][i]`` with t_k in {-1, 0, 1}
  bool     == != < <= on numbers, == on characters, ``c in 'XY'``,
           and or not
  char     ``grid[y][x]`` when the state has a ``grid`` of strings
Continuous keys are left to the regression baselines (``library_fit``).
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from codewm_rl.wm_dsl import DSLError, Program, _act

ENUM_VERSION = "enum-v2"
FLOAT_CONSTS = tuple(round(0.1 * k, 1) for k in range(1, 10))


def _num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


class _Bank:
    """Expressions by (type, size); OE on rounded values over the sample rows."""

    def __init__(self, limit: int):
        self.by: dict[tuple[str, int], list] = {}
        self.seen = {"num": set(), "bool": set(), "char": set()}
        self.count = 0
        self.limit = limit

    def full(self) -> bool:
        return self.count >= self.limit

    def add(self, typ: str, size: int, text: str, vals: np.ndarray) -> bool:
        if self.count >= self.limit or np.all(np.isnan(vals)):
            return False
        key = hash(np.round(np.nan_to_num(vals, nan=1.5e308, posinf=1e308, neginf=-1e308), 9).tobytes()
                   + np.isnan(vals).tobytes())
        if key in self.seen[typ]:
            return False
        self.seen[typ].add(key)
        self.by.setdefault((typ, size), []).append((text, vals))
        self.count += 1
        return True

    def get(self, typ: str, size: int):
        return self.by.get((typ, size), [])

    def items(self, typ: str):
        for (t, size), entries in sorted(self.by.items(), key=lambda kv: kv[0][1]):
            if t == typ:
                for text, vals in entries:
                    yield text, size, vals


def _cmp(fn, x, y):
    out = np.full_like(x, np.nan)
    ok = ~(np.isnan(x) | np.isnan(y))
    out[ok] = fn(x[ok], y[ok]).astype(float)
    return out


def _safe_div(fn, x, y):
    out = np.full_like(x, np.nan)
    ok = ~(np.isnan(x) | np.isnan(y)) & (y != 0)
    with np.errstate(all="ignore"):
        out[ok] = fn(x[ok], y[ok])
    out[~np.isfinite(out)] = np.nan
    return out


def _finite(vals):
    vals = np.asarray(vals, dtype=float)
    vals[~np.isfinite(vals)] = np.nan
    return vals


class Target:
    def __init__(self, name: str, want: str, values: np.ndarray, verify):
        self.name = name
        self.want = want
        self.values = values
        self.verify = verify
        self.found = None
        self.size = None
        self.checked = 0

    def hit(self, vals: np.ndarray) -> bool:
        if self.want == "bool":
            return bool(np.all(~np.isnan(vals)) and np.array_equal(vals.astype(bool), self.values.astype(bool)))
        return bool(np.all(np.abs(vals - self.values) <= 1e-6))


class Search:
    def __init__(self, rows: list, keys: list[str], next_keys: set[str], floats: bool,
                 sample: int = 128, seed: int = 0, bank_limit: int = 1_500_000):
        rng = np.random.default_rng(seed)
        idx = np.arange(len(rows))
        if len(rows) > sample:
            idx = np.sort(rng.choice(len(rows), sample, replace=False))
        self.idx = idx
        self.sample = [rows[i] for i in idx]
        self.keys = keys
        self.next_keys = set(next_keys)
        self.floats = floats
        self.bank_limit = bank_limit
        self.size_done = 0
        self.bank_count = 0
        self._leaves()

    def _leaves(self):
        m = len(self.sample)
        first = self.sample[0]["s"]
        self.num_leaves = []
        for key in self.keys:
            if _num(first.get(key)):
                self.num_leaves.append((key, np.array([float(r["s"][key]) for r in self.sample])))
        acts = [_act(r["a"]) for r in self.sample]
        if all(_num(x) for x in acts):
            self.num_leaves.append(("a", np.array([float(x) for x in acts])))
        for key in sorted(self.next_keys):
            if _num(first.get(key)):
                self.num_leaves.append((f"{key}_n", np.array([float(r["next"][key]) for r in self.sample])))
        self.consts = [float(c) for c in range(-1, 11)] + (list(FLOAT_CONSTS) if self.floats else [])
        self.grid = None
        chars = set()
        if isinstance(first.get("grid"), list) and all(isinstance(row, str) for row in first["grid"]):
            h = max(len(r["s"]["grid"]) for r in self.sample)
            w = max(len(row) for r in self.sample for row in r["s"]["grid"])
            grid = np.full((m, h, w), np.nan)
            for i, r in enumerate(self.sample):
                for y, row in enumerate(r["s"]["grid"]):
                    for x, ch in enumerate(row):
                        grid[i, y, x] = ord(ch)
                        chars.add(ch)
            self.grid = grid
        self.chars = sorted(chars)
        self.index_tables = []
        for name, vals in self.num_leaves:
            if np.all(vals == np.round(vals)) and vals.min() >= 0 and 2 <= vals.max() + 1 <= 4:
                self.index_tables.append((name, int(vals.max()) + 1, vals.astype(int)))

    def _cell(self, yv, xv):
        m, h, w = self.grid.shape
        out = np.full(m, np.nan)
        ok = ~(np.isnan(yv) | np.isnan(xv))
        ok &= (yv == np.round(yv)) & (xv == np.round(xv)) & (yv >= 0) & (yv < h) & (xv >= 0) & (xv < w)
        rows = np.where(ok)[0]
        out[rows] = self.grid[rows, yv[rows].astype(int), xv[rows].astype(int)]
        return out

    def run(self, targets: list[Target], max_size: int, deadline: float, dl_share: float = 0.3) -> None:
        """Fill ``found`` on each target that is solved."""
        bank = _Bank(self.bank_limit)
        start = time.time()
        split = start + (1.0 - dl_share) * max(0.0, deadline - start)
        open_targets = [t for t in targets if t.found is None]

        def offer(typ, size, text, vals) -> bool:
            if not bank.add(typ, size, text, vals):
                return False
            for t in open_targets:
                if t.found is None and t.want == typ and t.hit(vals):
                    t.checked += 1
                    if t.verify(text):
                        t.found, t.size = text, size
            return all(t.found is not None for t in open_targets)

        m = len(self.sample)
        leaves = [("num", name, vals) for name, vals in self.num_leaves]
        leaves += [("num", repr(int(c)) if float(c).is_integer() else repr(c), np.full(m, c)) for c in self.consts]
        leaves += [("char", repr(ch), np.full(m, float(ord(ch)))) for ch in self.chars]
        leaves += [("bool", "True", np.ones(m)), ("bool", "False", np.zeros(m))]
        for typ, text, vals in leaves:
            if offer(typ, 1, text, vals):
                self.size_done, self.bank_count = 1, bank.count
                return
        for name, length, ivals in self.index_tables:
            for table in itertools.product((-1, 0, 1), repeat=length):
                if offer("num", 3, f"[{', '.join(map(str, table))}][{name}]", np.array(table, dtype=float)[ivals]):
                    self.bank_count = bank.count
                    return
        charsets = [("".join(c), np.array([float(ord(x)) for x in c]))
                    for k in (2, 3) for c in itertools.combinations(self.chars, k)]
        self.size_done = 1
        done = False
        for size in range(2, max_size + 1):
            if done or time.time() > split or bank.full():
                break
            done = self._grow(bank, offer, size, charsets, split)
            if not bank.full() and time.time() <= split:
                self.size_done = size
        self.bank_count = bank.count
        for t in open_targets:
            if t.found is None and time.time() < deadline:
                rule = self._decision_list(bank, t, deadline)
                if rule is not None:
                    t.found = rule

    def _grow(self, bank, offer, size, charsets, split) -> bool:
        for text, vals in bank.get("num", size - 1):
            if offer("num", size, f"abs({text})", np.abs(vals)):
                return True
        for text, vals in bank.get("bool", size - 1):
            if offer("bool", size, f"(not {text})", np.where(np.isnan(vals), np.nan, 1.0 - vals)):
                return True
        for text, vals in bank.get("char", size - 1):
            for chars, codes in charsets:
                out = np.where(np.isnan(vals), np.nan, np.isin(vals, codes).astype(float))
                if offer("bool", size, f"({text} in {chars!r})", out):
                    return True
        for ls in range(1, size - 1):
            rs = size - 1 - ls
            if time.time() > split or bank.full():
                return False
            if self._binary(bank, offer, size, ls, rs, split):
                return True
        return False

    def _binary(self, bank, offer, size, ls, rs, split) -> bool:
        nums_r = bank.get("num", rs)
        for i, (lt, lv) in enumerate(bank.get("num", ls)):
            if time.time() > split or bank.full():
                return False
            l_const = rs >= 1 and lt.lstrip("-").replace(".", "", 1).isdigit()
            for j, (rt, rv) in enumerate(nums_r):
                r_const = rt.lstrip("-").replace(".", "", 1).isdigit()
                if l_const and r_const:
                    continue
                sym = ls < rs or (ls == rs and i <= j)
                cands = []
                if sym:
                    cands += [("num", f"({lt} + {rt})", lv + rv), ("num", f"({lt} * {rt})", _finite(lv * rv)),
                              ("num", f"min({lt}, {rt})", np.minimum(lv, rv)),
                              ("num", f"max({lt}, {rt})", np.maximum(lv, rv)),
                              ("bool", f"({lt} == {rt})", _cmp(np.equal, lv, rv)),
                              ("bool", f"({lt} != {rt})", _cmp(np.not_equal, lv, rv))]
                cands += [("num", f"({lt} - {rt})", lv - rv),
                          ("num", f"({lt} // {rt})", _safe_div(np.floor_divide, lv, rv)),
                          ("num", f"({lt} % {rt})", _safe_div(np.mod, lv, rv)),
                          ("num", f"({lt} / {rt})", _safe_div(np.divide, lv, rv)),
                          ("bool", f"({lt} < {rt})", _cmp(np.less, lv, rv)),
                          ("bool", f"({lt} <= {rt})", _cmp(np.less_equal, lv, rv))]
                if self.grid is not None:
                    cands.append(("char", f"grid[{lt}][{rt}]", self._cell(lv, rv)))
                for typ, text, vals in cands:
                    if offer(typ, size, text, vals):
                        return True
        for i, (lt, lv) in enumerate(bank.get("bool", ls)):
            for j, (rt, rv) in enumerate(bank.get("bool", rs)):
                if ls > rs or (ls == rs and i > j):
                    continue
                nan = np.isnan(lv) | np.isnan(rv)
                lb, rb = lv.astype(bool), rv.astype(bool)
                if offer("bool", size, f"({lt} and {rt})", np.where(nan, np.nan, (lb & rb).astype(float))):
                    return True
                if offer("bool", size, f"({lt} or {rt})", np.where(nan, np.nan, (lb | rb).astype(float))):
                    return True
        for i, (lt, lv) in enumerate(bank.get("char", ls)):
            for j, (rt, rv) in enumerate(bank.get("char", rs)):
                if ls > rs or (ls == rs and i > j):
                    continue
                if offer("bool", size, f"({lt} == {rt})", _cmp(np.equal, lv, rv)):
                    return True
        return False

    def _decision_list(self, bank, target: Target, deadline, max_cases=4, top_terms=64):
        """Terms right on some rows, each guarded by the smallest predicate that keeps it right."""
        m = len(target.values)
        if target.want == "bool":
            tb = target.values.astype(bool)
            terms = [("True", 1, tb.copy()), ("False", 1, ~tb)]
        else:
            terms = []
            for text, size, vals in bank.items("num"):
                ok = ~np.isnan(vals) & (np.abs(np.nan_to_num(vals) - target.values) <= 1e-6)
                if ok.any():
                    terms.append((text, size, ok))
            terms.sort(key=lambda item: (-int(item[2].sum()), item[1]))
            terms = terms[:top_terms]
        preds = [(text, size, vals == 1.0) for text, size, vals in bank.items("bool")]
        if not terms or not preds:
            return None
        pmat = np.array([p for _t, _s, p in preds])
        psize = np.array([s for _t, s, _p in preds])
        remaining = np.ones(m, dtype=bool)
        cases = []
        for _ in range(max_cases):
            if time.time() > deadline:
                return None
            for text, _size, ok in terms:
                if ok[remaining].all():
                    rule = [*cases, {"then": text}] if cases else text
                    target.checked += 1
                    return rule if target.verify(rule) else None
            sub = pmat[:, remaining]
            best = None
            for text, tsize, ok in terms:
                okr = ok[remaining]
                cover = (sub & okr).sum(axis=1)
                cover[(sub & ~okr).any(axis=1)] = 0
                top = int(cover.max())
                if top == 0:
                    continue
                good = np.where(cover * 2 >= top)[0]
                j = int(good[np.lexsort((-cover[good], psize[good]))[0]])
                key = (int(cover[j]) * 2 >= top, -(int(psize[j]) + tsize), int(cover[j]))
                if best is None or key > best[0]:
                    best = (key, j, text)
            if best is None:
                return None
            _key, j, text = best
            cases.append({"if": preds[j][0], "then": text})
            remaining &= ~pmat[j]
            if not remaining.any():
                target.checked += 1
                return cases if target.verify(cases) else None
        return None


def _verify(rows, keys, target: str, rule, kind: str) -> bool:
    spec = {target: rule} if target in ("reward", "done") else {"next": {target: rule}}
    try:
        program = Program(spec, keys)
    except DSLError:
        return False
    entry = program.fit(rows, kind)[target]
    return entry["hits"] == entry["n"]


def enumerate_program(rows: list, kind: str, max_size: int = 13, seconds: float = 600.0,
                      sample: int = 128, bank_limit: int = 1_500_000) -> dict:
    """Three passes; ``seconds`` is the budget of each pass. Returns the program and a per-pass log."""
    keys = sorted(rows[0]["next"])
    changing = [k for k in keys if any(r["next"][k] != r["s"][k] for r in rows)]
    numeric = [k for k in changing if all(_num(r["next"][k]) for r in rows)]
    log: dict = {"skipped": [k for k in changing if k not in numeric], "passes": []}
    found: dict = {}
    solved = {k for k in keys if k not in changing}

    def integral(values) -> bool:
        return all(float(v).is_integer() for v in values)

    def make_targets(names, search):
        out = []
        for name in names:
            if name == "reward":
                vals = np.array([float(search.sample[i].get("r", 0.0)) for i in range(len(search.sample))])
                out.append(Target(name, "num", vals, lambda t, n=name: _verify(rows, keys, n, t, kind)))
            elif name == "done":
                vals = np.array([float(bool(r.get("done", False))) for r in search.sample])
                out.append(Target(name, "bool", vals, lambda t, n=name: _verify(rows, keys, n, t, kind)))
            else:
                vals = np.array([float(r["next"][name]) for r in search.sample])
                out.append(Target(name, "num", vals, lambda t, n=name: _verify(rows, keys, n, t, kind)))
        return out

    plan = [("current state", numeric, False), ("with KEY_n", None, True), ("reward and done", ["reward", "done"], True)]
    for label, names, use_next in plan:
        if names is None:
            names = [k for k in numeric if k not in found]
        todo = []
        for name in names:
            if name in ("reward", "done"):
                values = [r.get("r", 0.0) if name == "reward" else bool(r.get("done", False)) for r in rows]
                if len(set(values)) == 1:
                    found[name] = repr(float(values[0])) if name == "reward" else repr(bool(values[0]))
                    continue
            todo.append(name)
        if not todo:
            continue
        floats = "reward" in todo and not integral(r.get("r", 0.0) for r in rows)
        floats = floats or any(not integral(r["next"][k] for r in rows) for k in todo if k not in ("reward", "done"))
        search = Search(rows, keys, solved if use_next else set(), floats, sample, bank_limit=bank_limit)
        targets = make_targets(todo, search)
        start = time.time()
        search.run(targets, max_size, start + seconds)
        entry = {"pass": label, "seconds": round(time.time() - start, 1), "complete_size": search.size_done,
                 "bank": search.bank_count, "targets": {}}
        for t in targets:
            entry["targets"][t.name] = {"found": t.found, "size": t.size, "candidates_checked": t.checked}
            if t.found is not None:
                found[t.name] = t.found
                if t.name not in ("reward", "done"):
                    solved.add(t.name)
        log["passes"].append(entry)
    spec = {"next": {k: v for k, v in found.items() if k in keys}}
    for name in ("reward", "done"):
        if name in found:
            spec[name] = found[name]
    return {"program": spec, "log": log, "version": ENUM_VERSION,
            "settings": {"max_size": max_size, "seconds_per_pass": seconds, "sample": sample,
                         "bank_limit": bank_limit}}
