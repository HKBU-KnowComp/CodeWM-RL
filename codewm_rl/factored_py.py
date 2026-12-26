"""Factored (two-stage) and monolithic Python world-model loading & verification.

In factored mode, a world model is split into two independent, domain-agnostic classes:
  - Phase A (`StateModel`): `predict_state(self, state, action) -> dict` (plus optional `reset(self, state)`)
  - Phase B (`OutcomeModel`): `predict_outcome(self, state, action, next_state) -> (reward, done)` (plus optional `reset`)

Keeping Phase A and Phase B as separate classes lets the verifier lock the best
dynamics model from Phase A and evaluate/repair Phase B without risking regressions
to state transitions or attribute/helper collisions. Combined code exposes a standard
`WorldModel` (`reset` + `step`) compatible with `codewm_rl.gate.evaluate` and `regate`.
"""

from __future__ import annotations

import contextlib
import copy
import io
from typing import Any

from codewm_rl.diff_summary import MAX_ALL_OBJS, _coord_pair, _is_grid, _local_grid_patch, _short_obj
from codewm_rl.gate import (
    GATE_VERSION,
    _brief_state,
    _call_with_timeout,
    _close,
    _counterexample,
    _episode_start,
    _field_diffs,
    _reward_ok,
    _short,
    certified,
    evaluate,
)
from codewm_rl.sandbox import extract_python, forbidden_reason

FACTORED_VERSION = "factored-py-v2"


def _rich_brief_state(s: Any, all_objs: bool = False) -> str:
    """Brief state plus local 3x3 grid patch and nearby objects when coordinates exist, and with
    `all_objs` every object as well (outcomes often hinge on an object far from the agent)."""
    if not isinstance(s, dict):
        return _brief_state(s)
    base = _brief_state(s)
    extras: list[str] = []
    xy = _coord_pair(s)
    if xy is not None:
        cx, cy = xy
        for k, v in sorted(s.items()):
            if _is_grid(v) and 0 <= cy < len(v) and 0 <= cx < len(v[0]):
                extras.append(f"{k}_3x3={_local_grid_patch(v, cx, cy)}")
            elif isinstance(v, list) and v and isinstance(v[0], dict) and "x" in v[0] and "y" in v[0]:
                near = [
                    _short_obj(o)
                    for o in v
                    if isinstance(o, dict)
                    and isinstance(o.get("x"), int)
                    and isinstance(o.get("y"), int)
                    and abs(o["x"] - cx) + abs(o["y"] - cy) <= 1
                ]
                if near:
                    extras.append(f"near_{k}=[{','.join(near)}]")
                if all_objs and len(v) <= MAX_ALL_OBJS:
                    extras.append(f"all_{k}=[{','.join(_short_obj(o) for o in v if isinstance(o, dict))}]")
    return f"{base} ({' '.join(extras)})" if extras else base


def strip_thinking(text: str) -> str:
    """Drop any `<think>...</think>` reasoning prefix before extracting Python code."""
    s = text or ""
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    return s.strip()


def extract_clean_python(text: str) -> str:
    return extract_python(strip_thinking(text))


def _load_class(code: str, preferred_names: tuple[str, ...]) -> tuple[Any | None, str | None]:
    clean = extract_clean_python(code)
    reason = forbidden_reason(clean)
    if reason:
        return None, f"forbidden: {reason}"
    sink = io.StringIO()
    try:
        ns: dict[str, Any] = {}
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            _call_with_timeout(exec, clean, ns, seconds=2.0)
        for name in preferred_names:
            cls = ns.get(name)
            if isinstance(cls, type):
                return cls(), None
        return None, f"class {preferred_names[0]} not found"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:240]}"


def clock_fields(transitions: list[dict]) -> frozenset[str]:
    """Integer fields that increase by exactly one on every transition (step counters)."""
    if not transitions or not isinstance(transitions[0].get("s"), dict):
        return frozenset()
    keys = [k for k, v in transitions[0]["s"].items() if isinstance(v, int) and not isinstance(v, bool)]
    return frozenset(
        k
        for k in keys
        if all(
            isinstance(t["s"], dict)
            and isinstance(t["next"], dict)
            and isinstance(t["s"].get(k), int)
            and isinstance(t["next"].get(k), int)
            and t["next"][k] == t["s"][k] + 1
            for t in transitions
        )
    )


def transition_changes_state(t: dict, clocks: frozenset[str] = frozenset()) -> bool:
    """Whether `next` differs from `s` on any field other than step counters."""
    s, nxt = t["s"], t["next"]
    if not isinstance(s, dict) or not isinstance(nxt, dict):
        return s != nxt
    keys = (set(s) | set(nxt)) - set(clocks)
    return any(s.get(k) != nxt.get(k) for k in keys)


def modal_reward(transitions: list[dict]) -> float:
    """Most frequent reward value in `transitions` (the 'quiet' outcome)."""
    counts: dict[float, int] = {}
    for t in transitions:
        try:
            r = round(float(t.get("r", 0.0)), 6)
        except (TypeError, ValueError):
            continue
        counts[r] = counts.get(r, 0) + 1
    return max(counts, key=lambda k: counts[k]) if counts else 0.0


def outcome_group(t: dict, r_mode: float, kind: str = "disc") -> str:
    """Outcome stratum: whether the reward departs from the modal reward, and whether the episode ends."""
    salient = not _reward_ok(r_mode, t.get("r", 0.0), kind)
    return f"{'event' if salient else 'quiet'}|{'done' if bool(t.get('done', False)) else 'live'}"


def has_salient_outcome(transitions: list[dict], kind: str = "disc", count_done: bool = False) -> bool:
    """True iff `transitions` contains a reward departing from the modal reward (or, with
    `count_done`, any terminal transition, which is the only signal under a constant step reward)."""
    if not transitions:
        return False
    r_mode = modal_reward(transitions)
    return any(
        not _reward_ok(r_mode, t.get("r", 0.0), kind) or (count_done and bool(t.get("done", False)))
        for t in transitions
    )


def eval_state_phase(code: str, transitions: list[dict], kind: str = "disc", scales: dict | None = None) -> dict[str, Any]:
    """Evaluate Phase A (`predict_state`) on transitions without touching reward/done.

    Besides per-action accuracy, reports accuracy per (action, changes-state) group so
    that rewards can weight effective transitions of an action separately from no-ops.
    """
    wm, err = _load_class(code, ("StateModel", "WorldModel"))
    empty = {
        "compile_ok": False,
        "next_match": 0.0,
        "macro_action_match": 0.0,
        "effect_macro_match": 0.0,
        "per_action_match": {},
        "per_group_match": {},
        "field_match": {},
        "counterexamples": [f"compile error: {err}"] if err else [],
        "error": err or "",
        "feedback": f"compile error: {err}" if err else "compile error",
    }
    if wm is None:
        return empty
    pred_fn = getattr(wm, "predict_state", None)
    if not callable(pred_fn):
        # Allow a monolithic fallback if model wrote step() instead of predict_state()
        step_fn = getattr(wm, "step", None)
        if callable(step_fn):
            pred_fn = lambda s, a: step_fn(s, a)[0]  # noqa: E731
        else:
            empty["error"] = "missing predict_state(self, state, action)"
            empty["counterexamples"] = [empty["error"]]
            empty["feedback"] = empty["error"]
            return empty

    sink = io.StringIO()
    reset = getattr(wm, "reset", None)
    n_next = 0
    field_hits: dict[str, int] = {}
    act_hits: dict[str, int] = {}
    act_tot: dict[str, int] = {}
    grp_hits: dict[str, int] = {}
    grp_tot: dict[str, int] = {}
    clocks = clock_fields(transitions) if kind == "disc" else frozenset()
    for t in transitions:
        ak = str(t["a"])
        act_tot[ak] = act_tot.get(ak, 0) + 1
        gk = f"{ak}|{'eff' if transition_changes_state(t, clocks) else 'noop'}"
        grp_tot[gk] = grp_tot.get(gk, 0) + 1
    cex: list[str] = []
    n_timeouts = 0
    for i, t in enumerate(transitions):
        ak = str(t["a"])
        gk = f"{ak}|{'eff' if transition_changes_state(t, clocks) else 'noop'}"
        s_in = copy.deepcopy(t["s"])
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                if callable(reset) and _episode_start(transitions, i):
                    _call_with_timeout(reset, copy.deepcopy(t["s"]), seconds=1.0)
                pred = _call_with_timeout(pred_fn, s_in, t["a"], seconds=1.0)
        except Exception as exc:
            if len(cex) < 6:
                cex.append(f"step {i}: s={_brief_state(t['s'])} a={t['a']!r} | raised {type(exc).__name__}: {str(exc)[:140]}")
            if type(exc).__name__ == "_StepTimeout":
                n_timeouts += 1
                if n_timeouts >= 3:
                    break
            continue
        ok = _close(pred, t["next"], kind, scales or {})
        n_next += int(ok)
        act_hits[ak] = act_hits.get(ak, 0) + int(ok)
        grp_hits[gk] = grp_hits.get(gk, 0) + int(ok)
        if isinstance(pred, dict) and isinstance(t["next"], dict):
            for k, v in t["next"].items():
                hit = k in pred and _close(pred[k], v, kind, (scales or {}).get(k, 0.0))
                field_hits[k] = field_hits.get(k, 0) + int(hit)
        if not ok and len(cex) < 6:
            diffs = _field_diffs(pred, t["next"], kind, scales)
            extra = len(diffs) - 6
            body = "; ".join(diffs[:6]) + (f"; ... {extra} more" if extra > 0 else "")
            s_ctx = _rich_brief_state(t["s"])[:260]
            line = f"step {i}: a={t['a']!r} | {body[:260]} | s={s_ctx}"
            cex.append(line[:560])

    n = max(1, len(transitions))
    fmatch = {k: field_hits.get(k, 0) / n for k in sorted(transitions[0]["next"])} if transitions else {}
    per_act = {ak: act_hits.get(ak, 0) / tot for ak, tot in sorted(act_tot.items())}
    macro_act = (sum(per_act.values()) / len(per_act)) if per_act else 0.0
    per_grp = {gk: grp_hits.get(gk, 0) / tot for gk, tot in sorted(grp_tot.items())}
    effect_macro = (sum(per_grp.values()) / len(per_grp)) if per_grp else 0.0
    nm = n_next / n
    fb_fields = "; ".join(f"{k}: {field_hits.get(k, 0)}/{n}" for k in sorted(fmatch))
    fb = f"next_state exact on {nm:.3f} ({n_next}/{n}) of T_fit rows. Per field: {fb_fields}."
    bad_acts = [f"a={ak}:{act_hits.get(ak, 0)}/{act_tot[ak]}" for ak in sorted(act_tot) if act_hits.get(ak, 0) < act_tot[ak]]
    if bad_acts:
        fb += " Imperfect actions: " + ", ".join(bad_acts[:8]) + "."
    if cex:
        fb += " Counterexamples: " + " | ".join(cex[:5])
    return {
        "compile_ok": True,
        "next_match": nm,
        "macro_action_match": macro_act,
        "effect_macro_match": effect_macro,
        "per_action_match": per_act,
        "per_group_match": per_grp,
        "field_match": fmatch,
        "counterexamples": cex,
        "error": "",
        "feedback": fb,
    }


def _indent(code: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join((pad + ln) if ln.strip() else "" for ln in code.splitlines())


def _find_class_name(code: str, preferred: tuple[str, ...]) -> str:
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return preferred[0]
    names = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    for pref in preferred:
        if pref in names:
            return pref
    return names[-1] if names else preferred[0]


def combine_factored_code(state_code: str, outcome_code: str) -> str:
    """Wrap Phase A and Phase B code into a single standalone `WorldModel` source string.

    Each phase executes in its own nested factory function so helper functions,
    constants, or class names (`WorldModel` vs `StateModel`/`OutcomeModel`) never collide.
    """
    sc = extract_clean_python(state_code)
    oc = extract_clean_python(outcome_code)
    s_cls = _find_class_name(sc, ("StateModel", "WorldModel"))
    o_cls = _find_class_name(oc, ("OutcomeModel", "WorldModel"))
    return (
        "def _make_state_model():\n"
        + _indent(sc, 4)
        + f"\n    return {s_cls}()\n\n"
        + "def _make_outcome_model():\n"
        + _indent(oc, 4)
        + f"\n    return {o_cls}()\n\n"
        + "class WorldModel:\n"
        + "    def __init__(self):\n"
        + "        self._s = _make_state_model()\n"
        + "        self._o = _make_outcome_model()\n"
        + "        self._s_reset = getattr(self._s, 'reset', None)\n"
        + "        self._o_reset = getattr(self._o, 'reset', None)\n"
        + "        self._s_pred = getattr(self._s, 'predict_state', None)\n"
        + "        self._o_pred = getattr(self._o, 'predict_outcome', None)\n"
        + "    def _copy_state(self, s):\n"
        + "        out = {}\n"
        + "        for k, v in s.items():\n"
        + "            if isinstance(v, list):\n"
        + "                out[k] = [dict(x) if isinstance(x, dict) else (list(x) if isinstance(x, list) else x) for x in v]\n"
        + "            elif isinstance(v, dict):\n"
        + "                out[k] = dict(v)\n"
        + "            else:\n"
        + "                out[k] = v\n"
        + "        return out\n"
        + "    def reset(self, state):\n"
        + "        if callable(self._s_reset):\n"
        + "            self._s_reset(self._copy_state(state))\n"
        + "        if callable(self._o_reset):\n"
        + "            self._o_reset(self._copy_state(state))\n"
        + "    def step(self, state, action):\n"
        + "        s1 = self._copy_state(state)\n"
        + "        if callable(self._s_pred):\n"
        + "            nxt = self._s_pred(s1, action)\n"
        + "        else:\n"
        + "            nxt = self._s.step(s1, action)[0]\n"
        + "        s2 = self._copy_state(state)\n"
        + "        n2 = self._copy_state(nxt) if isinstance(nxt, dict) else nxt\n"
        + "        if callable(self._o_pred):\n"
        + "            r, d = self._o_pred(s2, action, n2)\n"
        + "        else:\n"
        + "            _, r, d = self._o.step(s2, action)\n"
        + "        return nxt, float(r), bool(d)\n"
    )


def eval_outcome_phase(
    state_code: str | None,
    outcome_code: str,
    transitions: list[dict],
    kind: str = "disc",
    scales: dict | None = None,
) -> dict[str, Any]:
    """Evaluate Phase B (`OutcomeModel`) on true next_state, plus end-to-end when `state_code` is given."""
    om, err = _load_class(outcome_code, ("OutcomeModel", "WorldModel"))
    if om is None:
        return {
            "compile_ok": False,
            "oracle_reward_match": 0.0,
            "oracle_done_match": 0.0,
            "oracle_outcome_match": 0.0,
            "effect_outcome_match": 0.0,
            "per_outcome_group_match": {},
            "e2e_all_match": 0.0,
            "e2e_reward_match": 0.0,
            "e2e_done_match": 0.0,
            "combined_code": None,
            "error": err or "compile error",
            "feedback": f"compile error: {err}",
        }
    pred_fn = getattr(om, "predict_outcome", None)
    if not callable(pred_fn):
        msg = "missing predict_outcome(self, state, action, next_state)"
        return {
            "compile_ok": False,
            "oracle_reward_match": 0.0,
            "oracle_done_match": 0.0,
            "oracle_outcome_match": 0.0,
            "effect_outcome_match": 0.0,
            "per_outcome_group_match": {},
            "e2e_all_match": 0.0,
            "e2e_reward_match": 0.0,
            "e2e_done_match": 0.0,
            "combined_code": None,
            "error": msg,
            "feedback": msg,
        }

    # 1. Pure outcome accuracy given ground-truth next_state
    sink = io.StringIO()
    reset = getattr(om, "reset", None)
    n_r = n_d = n_both = 0
    r_mode = modal_reward(transitions)
    ogrp_tot: dict[str, int] = {}
    for t in transitions:
        gk = outcome_group(t, r_mode, kind)
        ogrp_tot[gk] = ogrp_tot.get(gk, 0) + 1
    ogrp_hits: dict[str, int] = {}
    cex_oracle: list[str] = []
    n_timeouts = 0
    for i, t in enumerate(transitions):
        gk = outcome_group(t, r_mode, kind)
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                if callable(reset) and _episode_start(transitions, i):
                    _call_with_timeout(reset, copy.deepcopy(t["s"]), seconds=1.0)
                r, d = _call_with_timeout(
                    pred_fn, copy.deepcopy(t["s"]), t["a"], copy.deepcopy(t["next"]), seconds=1.0
                )
        except Exception as exc:
            if len(cex_oracle) < 6:
                cex_oracle.append(
                    f"step {i}: s={_brief_state(t['s'])} a={t['a']!r} | raised {type(exc).__name__}: {str(exc)[:140]}"
                )
            if type(exc).__name__ == "_StepTimeout":
                n_timeouts += 1
                if n_timeouts >= 3:
                    break
            continue
        rok = _reward_ok(r, t.get("r", 0.0), kind)
        dok = bool(d) is bool(t.get("done", False))
        n_r += int(rok)
        n_d += int(dok)
        n_both += int(rok and dok)
        ogrp_hits[gk] = ogrp_hits.get(gk, 0) + int(rok and dok)
        if not (rok and dok) and len(cex_oracle) < 6:
            parts = []
            if not rok:
                parts.append(f"reward: want {_short(t.get('r', 0.0))!r} got {_short(r)!r}")
            if not dok:
                parts.append(f"done: want {bool(t.get('done', False))} got {bool(d)}")
            s_ctx = _rich_brief_state(t["s"], all_objs=True)[:480]
            n_ctx = _rich_brief_state(t["next"])[:220]
            line = f"step {i}: {'; '.join(parts)} | a={t['a']!r} s={s_ctx} next={n_ctx}"
            cex_oracle.append(line[:820])

    n = max(1, len(transitions))
    per_ogrp = {gk: ogrp_hits.get(gk, 0) / tot for gk, tot in sorted(ogrp_tot.items())}
    effect_outcome = (sum(per_ogrp.values()) / len(per_ogrp)) if per_ogrp else 0.0
    # 2. End-to-end evaluation combining locked state_code + outcome_code (optional)
    if state_code is None:
        fb = (
            f"OutcomeModel on true next_state: both={n_both}/{n} ({n_both/n:.3f}), "
            f"reward={n_r}/{n}, done={n_d}/{n}."
        )
        if cex_oracle:
            fb += " Outcome counterexamples: " + " | ".join(cex_oracle[:5])
        return {
            "compile_ok": True,
            "oracle_reward_match": n_r / n,
            "oracle_done_match": n_d / n,
            "oracle_outcome_match": n_both / n,
            "effect_outcome_match": effect_outcome,
            "per_outcome_group_match": per_ogrp,
            "e2e_all_match": n_both / n,
            "e2e_next_match": 1.0,
            "e2e_reward_match": n_r / n,
            "e2e_done_match": n_d / n,
            "e2e_field_match": {},
            "combined_code": None,
            "error": "",
            "feedback": fb,
        }

    combined = combine_factored_code(state_code, outcome_code)
    e2e = evaluate(combined, transitions, kind, scales=scales)

    fb = (
        f"OutcomeModel on true next_state: both={n_both}/{n} ({n_both/n:.3f}), "
        f"reward={n_r}/{n}, done={n_d}/{n}. "
        f"End-to-end with locked StateModel: all_match={e2e['all_match']:.3f} "
        f"(state={e2e['next_match']:.3f}, reward={e2e['reward_match']:.3f}, done={e2e['done_match']:.3f})."
    )
    if cex_oracle:
        fb += " Outcome counterexamples: " + " | ".join(cex_oracle[:5])
    elif not e2e["cert"] and e2e.get("counterexamples"):
        fb += " End-to-end counterexamples: " + " | ".join(e2e["counterexamples"][:3])

    return {
        "compile_ok": bool(e2e["compile_ok"]),
        "oracle_reward_match": n_r / n,
        "oracle_done_match": n_d / n,
        "oracle_outcome_match": n_both / n,
        "effect_outcome_match": effect_outcome,
        "per_outcome_group_match": per_ogrp,
        "e2e_all_match": float(e2e["all_match"]),
        "e2e_next_match": float(e2e["next_match"]),
        "e2e_reward_match": float(e2e["reward_match"]),
        "e2e_done_match": float(e2e["done_match"]),
        "e2e_field_match": e2e.get("field_match", {}),
        "combined_code": combined,
        "error": e2e.get("error", ""),
        "feedback": fb,
    }


def eval_monolithic(code: str, transitions: list[dict], kind: str = "disc", scales: dict | None = None) -> dict[str, Any]:
    """Evaluate a monolithic `WorldModel` (`step`) on transitions and format concise feedback."""
    clean = extract_clean_python(code)
    res = evaluate(clean, transitions, kind, scales=scales)
    if not res["compile_ok"]:
        fb = "compile error: " + (res.get("error") or "; ".join(res.get("counterexamples", [])))
    else:
        fmatch = res.get("field_match", {})
        n = max(1, len(transitions))
        fb_fields = "; ".join(f"{k}: {round(v * n)}/{n}" for k, v in sorted(fmatch.items()))
        fb = (
            f"all_match={res['all_match']:.3f} (state={res['next_match']:.3f}, "
            f"reward={res['reward_match']:.3f}, done={res['done_match']:.3f}). "
            f"Per field: {fb_fields}."
        )
        if res.get("counterexamples"):
            fb += " Counterexamples: " + " | ".join(res["counterexamples"][:5])
    res["clean_code"] = clean
    res["feedback"] = fb
    return res
