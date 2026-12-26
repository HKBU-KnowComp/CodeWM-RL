"""Rule regression baseline (lib-v3, rule-v1): hand feature library + candidate cover + CART.

The strongest classical baseline we can build for discrete environments without
an LLM, in the spirit of action-model learning and feature-based decision trees.
A person writes a per-domain feature library once; the rest is automatic:

1. Features of (s, a): numeric state keys, action and its one-hot, pairwise
   differences, absolute differences and equalities, string keys as categories. Grid states (MiniGrid) add the cell in
   front of the agent (fx, fy, fc), the current cell, the time-discounted success
   reward and a last-step flag.
2. For each state key, candidate outputs (unchanged, k + c, (k + c) % m, a
   feature value + c, a constant). A greedy set cover picks the few candidates that
   explain T_fit, and each row is labelled with the first chosen candidate that fits.
3. A CART tree maps features to that label. The depth is the shallowest one that
   reaches the best T_fit accuracy.

A key may also read the next value (k_n) of keys with simpler rules, and keeps
that version when it is more accurate or smaller on T_fit. Reward and done may
read every k_n. Only T_fit is used for fitting.

rule-v1t adds a mission library: a parser for the objects the mission names,
the agent's distance and adjacency to them, whether the front cell is or is
next to one, whether the agent carries one, and the same for objects that share
type and colour with another object. Reward and done also read these features
of the next state.
"""

from __future__ import annotations

import copy
import json
import math
import re

import numpy as np
from sklearn.tree import DecisionTreeClassifier

RULE_VERSION = "rule-v1"
RULE_VERSION_M = "rule-v1m"
RULE_VERSION_T = "rule-v1t"
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
ADD_RANGE = range(-3, 4)
MOD_ADD = range(1, 10)
MOD_M = range(3, 13)
MAX_DEPTH = 12


def _is_num(v) -> bool:
    return isinstance(v, (bool, int, float, np.integer, np.floating))


def _same(pred, want) -> bool:
    if _is_num(pred) and _is_num(want):
        return abs(float(pred) - float(want)) <= 1e-6
    return pred == want


def base_features(s: dict, a, n_actions: int, library: str = "nav") -> tuple[dict, dict]:
    """Numeric features and categorical features of (s, a)."""
    num: dict = {}
    cat: dict = {}
    keys = [k for k, v in s.items() if _is_num(v)]
    for k in keys:
        num[k] = float(s[k])
    act = int(a) if _is_num(a) else 0
    num["a"] = float(act)
    for i in range(n_actions):
        num[f"a=={i}"] = float(act == i)
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1:]:
            _pair(num, k1, k2, float(s[k1]), float(s[k2]))
    for k, v in s.items():
        if isinstance(v, str) and k != "mission":
            cat[k] = v
    if isinstance(s.get("grid"), list) and {"x", "y", "dir"} <= set(s):
        grid = s["grid"]
        dx, dy = DIRS[int(s["dir"]) % 4]
        fx, fy = int(s["x"]) + dx, int(s["y"]) + dy
        num["fx"], num["fy"] = float(fx), float(fy)
        inside = 0 <= fy < len(grid) and 0 <= fx < len(grid[fy])
        cat["fc"] = grid[fy][fx] if inside else "#"
        cat["cc"] = grid[int(s["y"])][int(s["x"])]
        if "step" in s and s.get("max_steps"):
            num["rew_time"] = 1.0 - 0.9 * (float(s["step"]) + 1.0) / float(s["max_steps"])
            num["last_step"] = float(float(s["step"]) + 1.0 >= float(s["max_steps"]))
        if library in ("mutation", "mission"):
            _mutation_features(s, fx, fy, num, cat)
        if library == "mission":
            _mission_features(s, fx, fy, num)
    return num, cat


# MiniGrid object library (rule-v1m). Everything below up to the next section is
# the extra hand-written code a person needs for grid and object changes.
_CARRY_CHAR = {"key": "K", "ball": "B", "box": "O"}


def _front_object(s: dict, fx: int, fy: int):
    for obj in s.get("objects") or []:
        if obj.get("x") == fx and obj.get("y") == fy:
            return obj
    return None


def _split_carrying(s: dict) -> tuple[str, str]:
    car = str(s.get("carrying", "none"))
    return tuple(car.split("_", 1)) if "_" in car else (car, "none")


def _mutation_features(s: dict, fx: int, fy: int, num: dict, cat: dict) -> None:
    obj = _front_object(s, fx, fy) or {}
    cat["fo_t"], cat["fo_c"], cat["fo_s"] = obj.get("t", "none"), obj.get("c", "none"), obj.get("state", "none")
    car_t, car_c = _split_carrying(s)
    cat["car_t"], cat["car_c"] = car_t, car_c
    num["carry_none"] = float(car_t == "none")
    num["key_fits_front"] = float(car_t == "key" and car_c == obj.get("c"))
    num["same_color_front"] = float(car_c == obj.get("c"))


def _front(s: dict) -> tuple[int, int]:
    dx, dy = DIRS[int(s["dir"]) % 4]
    return int(s["x"]) + dx, int(s["y"]) + dy


def _set_cell(grid: list, x: int, y: int, ch: str):
    if not (0 <= y < len(grid) and 0 <= x < len(grid[y])):
        return None
    out = list(grid)
    out[y] = grid[y][:x] + ch + grid[y][x + 1:]
    return out


def _mutation_output(key: str, name: str, s: dict):
    if not isinstance(s.get("grid"), list) or not {"x", "y", "dir"} <= set(s):
        return None
    fx, fy = _front(s)
    obj = _front_object(s, fx, fy)
    car_t, car_c = _split_carrying(s)
    if key == "grid":
        if name == "drop":
            return _set_cell(s["grid"], fx, fy, _CARRY_CHAR[car_t]) if car_t in _CARRY_CHAR else None
        return _set_cell(s["grid"], fx, fy, name)
    if key == "carrying":
        return f"{obj['t']}_{obj['c']}" if name == "pick" and obj else None
    if key == "objects":
        objs = [dict(o) for o in s.get("objects") or []]
        if name == "remove":
            return [o for o in objs if (o["x"], o["y"]) != (fx, fy)] if obj else None
        if name == "add":
            if car_t not in _CARRY_CHAR:
                return None
            objs.append({"t": car_t, "c": car_c, "x": fx, "y": fy})
            return sorted(objs, key=lambda o: (o["y"], o["x"], o["t"], o["c"]))
        if obj is None or obj.get("t") != "door":
            return None
        for o in objs:
            if (o["x"], o["y"]) == (fx, fy):
                o["state"] = name
        return objs
    return None


_MUTATION_NAMES = {"grid": [".", "d", "D", "X", "drop"], "carrying": ["pick"],
                   "objects": ["remove", "add", "open", "closed", "locked"]}

# End of the MiniGrid object library.


# MiniGrid mission library (rule-v1t), used on top of the object library.
# Everything below up to the next section is the extra hand-written code for
# rules that depend on the mission text or on a relation between objects.
_COLORS = ("red", "green", "blue", "purple", "yellow", "grey")
_TYPES = ("key", "ball", "box", "door")


def parse_mission(text: str) -> list[tuple[str, str]]:
    """(colour or "any", type) of each object the mission names, in order."""
    words = re.findall(r"[a-z]+", str(text).lower())
    return [(words[i - 1] if i and words[i - 1] in _COLORS else "any", w)
            for i, w in enumerate(words) if w in _TYPES]


def _matches(obj: dict, desc: tuple[str, str]) -> bool:
    return obj.get("t") == desc[1] and desc[0] in ("any", obj.get("c"))


def _mission_features(s: dict, fx: int, fy: int, num: dict, prefix: str = "") -> None:
    x, y = int(s["x"]), int(s["y"])
    objs = s.get("objects") or []
    descs = parse_mission(s.get("mission", ""))
    car_t, car_c = _split_carrying(s)
    for i in range(2):
        p = f"{prefix}m{i}"
        hits = [o for o in objs if _matches(o, descs[i])] if i < len(descs) else []
        dist = min((abs(o["x"] - x) + abs(o["y"] - y) for o in hits), default=99)
        num[p + "_dist"] = float(dist)
        num[p + "_adj"] = float(dist == 1)
        num[p + "_front"] = float(any((o["x"], o["y"]) == (fx, fy) for o in hits))
        num[p + "_near_front"] = float(any(max(abs(o["x"] - fx), abs(o["y"] - fy)) <= 1 for o in hits))
        num[p + "_carry"] = float(i < len(descs) and _matches({"t": car_t, "c": car_c}, descs[i]))
    twins = [o for o in objs if sum(q["t"] == o["t"] and q["c"] == o["c"] for q in objs) > 1]
    tdist = min((abs(o["x"] - x) + abs(o["y"] - y) for o in twins), default=99)
    num[prefix + "twin_dist"] = float(tdist)
    num[prefix + "twin_adj"] = float(tdist == 1)


def _next_mission(num: dict, nxt: dict) -> None:
    if isinstance(nxt.get("grid"), list) and {"x", "y", "dir"} <= set(nxt):
        _mission_features(nxt, *_front(nxt), num, prefix="n_")

# End of the MiniGrid mission library.


def _pair(num: dict, n1: str, n2: str, v1: float, v2: float) -> None:
    num[f"{n1}-{n2}"] = v1 - v2
    num[f"|{n1}-{n2}|"] = abs(v1 - v2)
    num[f"{n1}=={n2}"] = float(v1 == v2)


def _next_features(num: dict, s: dict, nxt: dict, keys: list[str]) -> None:
    cur = [k for k, v in s.items() if _is_num(v)]
    for k in keys:
        if not _is_num(nxt.get(k)):
            continue
        num[f"{k}_n"] = float(nxt[k])
        for j in cur:
            _pair(num, f"{k}_n", j, float(nxt[k]), float(s[j]))
    done = [k for k in keys if _is_num(nxt.get(k))]
    for i, k1 in enumerate(done):
        for k2 in done[i + 1:]:
            _pair(num, f"{k1}_n", f"{k2}_n", float(nxt[k1]), float(nxt[k2]))


class _Vectorizer:
    def __init__(self, feats: list[tuple[dict, dict]]):
        self.num = sorted({k for n, _ in feats for k in n})
        self.cat = sorted({(k, v) for _, c in feats for k, v in c.items()})

    def __call__(self, feat: tuple[dict, dict]) -> np.ndarray:
        num, cat = feat
        row = [num.get(k, 0.0) for k in self.num]
        row += [1.0 if cat.get(k) == v else 0.0 for k, v in self.cat]
        return np.asarray(row, dtype=float)


def _candidates(key: str | None, targets: list, feats: list[tuple[dict, dict]], states: list[dict],
                library: str = "nav") -> list[tuple]:
    cands: list[tuple] = []
    if library in ("mutation", "mission") and key in _MUTATION_NAMES:
        cands += [("mg", key, name) for name in _MUTATION_NAMES[key]]
    numeric = all(_is_num(t) for t in targets)
    if key is not None and all(key in s for s in states):
        cands.append(("add", key, 0))
    if numeric:
        if key is not None and all(_is_num(s.get(key)) for s in states):
            cands += [("add", key, c) for c in ADD_RANGE if c != 0]
            cands += [("mod", key, c, m) for m in MOD_M for c in MOD_ADD if c < m]
        names = sorted({k for n, _ in feats for k in n})
        for name in names:
            cands += [("feat", name, c) for c in (0, -1, 1)]
    values = []
    for t in targets:
        if not any(_same(t, v) for v in values):
            values.append(t)
    cands += [("const", json.dumps(v)) for v in values[:32]]
    return cands


def _apply(cand: tuple, s: dict, feat: tuple[dict, dict]):
    kind = cand[0]
    if kind == "add":
        v = s.get(cand[1])
        return v if cand[2] == 0 else (None if not _is_num(v) else v + cand[2])
    if kind == "mod":
        v = s.get(cand[1])
        return None if not _is_num(v) else (int(v) + cand[2]) % cand[3]
    if kind == "mg":
        return _mutation_output(cand[1], cand[2], s)
    if kind == "feat":
        v = feat[0].get(cand[1])
        return None if v is None else v + cand[2]
    return json.loads(cand[1])


class _Rule:
    """One target: chosen candidates and a tree that picks among them."""

    def __init__(self, key, targets, feats, states, library="nav"):
        self.key = key
        self.ints = all(isinstance(t, (int, np.integer)) and not isinstance(t, bool) for t in targets)
        self.bools = all(isinstance(t, bool) for t in targets)
        cands = _candidates(key, targets, feats, states, library)
        match = np.zeros((len(targets), len(cands)), dtype=bool)
        for j, cand in enumerate(cands):
            for i, (s, feat, t) in enumerate(zip(states, feats, targets)):
                pred = _apply(cand, s, feat)
                match[i, j] = pred is not None and _same(pred, t)
        chosen: list[int] = []
        covered = np.zeros(len(targets), dtype=bool)
        while not covered.all():
            gain = (match & ~covered[:, None]).sum(axis=0)
            best = int(np.argmax(gain))
            if gain[best] == 0:
                break
            chosen.append(best)
            covered |= match[:, best]
        self.cands = [cands[j] for j in chosen] or [("add", key, 0) if key else ("const", "0.0")]
        sub = match[:, chosen] if chosen else np.zeros((len(targets), 1), dtype=bool)
        labels = np.array([int(np.argmax(r)) if r.any() else 0 for r in sub])
        self.vec = _Vectorizer(feats)
        self.tree = None
        self.depth = 0
        self.uses: list[str] = []
        if len(self.cands) > 1:
            x = np.stack([self.vec(f) for f in feats])
            best_acc, best_tree = -1.0, None
            for depth in range(1, MAX_DEPTH + 1):
                tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(x, labels)
                pred = tree.predict(x)
                acc = float(sub[np.arange(len(pred)), pred].mean())
                if acc > best_acc + 1e-12:
                    best_acc, best_tree, self.depth = acc, tree, depth
                if acc >= 1.0:
                    break
            self.tree = best_tree
            self.fit_acc = best_acc
        else:
            self.fit_acc = float(sub[:, 0].mean()) if len(targets) else 1.0

    def value(self, s: dict, feat: tuple[dict, dict]):
        idx = 0 if self.tree is None else int(self.tree.predict(self.vec(feat)[None, :])[0])
        out = _apply(self.cands[idx], s, feat)
        if out is None:
            return copy.deepcopy(s.get(self.key)) if self.key else 0.0
        if self.bools:
            return bool(out)
        if self.ints and _is_num(out) and float(out).is_integer():
            return int(out)
        return out

    @property
    def leaves(self) -> int:
        return int(self.tree.get_n_leaves()) if self.tree is not None else 1

    def describe(self) -> dict:
        return {"cands": [list(c) for c in self.cands], "depth": self.depth, "fit_acc": round(self.fit_acc, 4),
                "leaves": self.leaves, "uses": list(self.uses)}


def _with_next(rows: list[dict], feats: list[tuple[dict, dict]], keys: list[str]) -> list[tuple[dict, dict]]:
    out = []
    for r, (num, cat) in zip(rows, feats):
        num2 = dict(num)
        _next_features(num2, r["s"], r["next"], keys)
        out.append((num2, cat))
    return out


class RuleWM:
    """World model with step(s, a) -> (s', r, done), fit on T_fit rows.

    Keys are ordered by how simple their rule is from (s, a) alone (T_fit
    accuracy, then tree leaves). A key may instead read the next values of the
    keys before it in that order; the version with the higher accuracy, then
    fewer leaves, wins. The order makes this a DAG, so step needs no fixpoint.
    """

    def __init__(self, rows: list[dict], library: str = "nav"):
        self.library = library
        self.n_actions = int(max(int(r["a"]) for r in rows)) + 1
        self.keys = sorted(rows[0]["next"])
        states = [r["s"] for r in rows]
        feats = [base_features(r["s"], r["a"], self.n_actions, library) for r in rows]
        first = {k: _Rule(k, [r["next"][k] for r in rows], feats, states, library) for k in self.keys}
        self.order = sorted(self.keys, key=lambda k: (-first[k].fit_acc, first[k].leaves, k))
        self.rules: dict[str, _Rule] = {}
        for i, k in enumerate(self.order):
            rule = first[k]
            before = [j for j in self.order[:i] if _is_num(rows[0]["next"].get(j))]
            if before and (rule.fit_acc < 1.0 or rule.leaves > 1):
                alt = _Rule(k, [r["next"][k] for r in rows], _with_next(rows, feats, before), states, library)
                if (alt.fit_acc, -alt.leaves) > (rule.fit_acc, -rule.leaves):
                    alt.uses = before
                    rule = alt
            self.rules[k] = rule
        self.round2 = [k for k in self.order if self.rules[k].uses]
        feats3 = []
        for r, (num, cat) in zip(rows, feats):
            num3 = dict(num)
            _next_features(num3, r["s"], r["next"], self.keys)
            if library == "mission":
                _next_mission(num3, r["next"])
            feats3.append((num3, cat))
        self.reward = _Rule(None, [float(r.get("r", 0.0)) for r in rows], feats3, states, library)
        self.done = _Rule(None, [bool(r.get("done", False)) for r in rows], feats3, states, library)

    def step(self, state, action):
        s = dict(state)
        num, cat = base_features(s, action, self.n_actions, self.library)
        nxt = copy.deepcopy(s)
        for k in self.order:
            rule = self.rules[k]
            if rule.uses:
                num2 = dict(num)
                _next_features(num2, s, nxt, rule.uses)
                nxt[k] = rule.value(s, (num2, cat))
            else:
                nxt[k] = rule.value(s, (num, cat))
        num3 = dict(num)
        _next_features(num3, s, nxt, self.keys)
        if self.library == "mission":
            _next_mission(num3, nxt)
        r = self.reward.value(s, (num3, cat))
        done = self.done.value(s, (num3, cat))
        r = float(r) if _is_num(r) and not math.isnan(float(r)) else 0.0
        return nxt, r, bool(done)

    def describe(self) -> dict:
        out = {k: self.rules[k].describe() for k in self.keys}
        out["reward"] = self.reward.describe()
        out["done"] = self.done.describe()
        out["round2"] = list(self.round2)
        return out


def fit_rules(rows: list[dict], library: str = "nav") -> RuleWM:
    """library: nav (rule-v1), mutation (rule-v1m, adds the MiniGrid object library) or
    mission (rule-v1t, adds the mission library on top of the object library)."""
    return RuleWM(rows, library)
