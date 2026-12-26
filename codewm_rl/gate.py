"""One certify rule for the teacher and the student.

Discrete environments must match state, reward, and done on every transition.
Continuous environments use a per-dimension relative tolerance and a slightly
looser fraction. The smooth `score` is only a shaping reward for RL.
"""

from __future__ import annotations

import contextlib
import io
import math
import signal

import numpy as np

from codewm_rl.sandbox import extract_python, forbidden_reason

GATE_VERSION = "v2"
TAU_DISCRETE = 1.0
TAU_CONT = 0.95
REL_TOL_CONT = 1e-3
ABS_TOL_DISC = 1e-6
# "fields": each counterexample names the state, action, and mismatching fields.
CEX_FORMAT = "fields"


class _StepTimeout(Exception):
    pass


def _call_with_timeout(fn, *args, seconds: float = 1.0):
    def _handler(signum, frame):
        raise _StepTimeout(f"step exceeded {seconds:.1f}s")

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


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def field_scales(transitions) -> dict[str, float]:
    """Range (max - min) of each numeric top-level state field over s and next.

    Gate v3 measures continuous error against max(|real|, range of the field), so a
    field that crosses zero (a velocity) is not held to an absolute 1e-9.
    Compute it on T_fit only and reuse it for T_fresh.
    """
    lo: dict[str, float] = {}
    hi: dict[str, float] = {}
    for t in transitions:
        for state in (t.get("s"), t.get("next")):
            if not isinstance(state, dict):
                continue
            for k, v in state.items():
                if _is_number(v) and math.isfinite(float(v)):
                    v = float(v)
                    lo[k] = min(lo.get(k, v), v)
                    hi[k] = max(hi.get(k, v), v)
    return {k: hi[k] - lo[k] for k in lo}


def _close(pred, real, kind: str, scale: float = 0.0) -> bool:
    if isinstance(pred, dict) and isinstance(real, dict):
        if set(pred) != set(real):
            return False
        scales = scale if isinstance(scale, dict) else {}
        return all(_close(pred[k], real[k], kind, scales.get(k, 0.0)) for k in pred)
    if isinstance(pred, (list, tuple)) and isinstance(real, (list, tuple)):
        if len(pred) != len(real):
            return False
        return all(_close(a, b, kind, scale) for a, b in zip(pred, real))
    if isinstance(pred, bool) or isinstance(real, bool):
        return bool(pred) is bool(real)
    if _is_number(pred) and _is_number(real):
        if kind == "cont":
            denom = max(abs(float(real)), float(scale or 0.0), 1e-6)
            return abs(float(pred) - float(real)) / denom <= REL_TOL_CONT
        return abs(float(pred) - float(real)) <= ABS_TOL_DISC
    return pred == real


def _reward_ok(pred, real, kind: str) -> bool:
    try:
        err = abs(float(pred) - float(real))
    except (TypeError, ValueError):
        return False
    if kind == "cont":
        denom = max(abs(float(real)), 1e-6)
        return err / denom <= REL_TOL_CONT or err <= REL_TOL_CONT
    return err <= ABS_TOL_DISC


_CEX_MAX_CHARS = 400
_CEX_MAX_FIELDS = 6


def _short(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, (list, tuple)) and v and all(_is_number(x) for x in v):
        return [round(float(x), 4) if isinstance(x, float) else x for x in v]
    return v


def _brief_state(s) -> str:
    """The state without the bulky grid and object list."""
    if not isinstance(s, dict):
        return repr(_short(s))
    keep = {k: _short(v) for k, v in s.items() if k not in ("grid", "objects")}
    return repr(keep)


def _field_diffs(pred, real, kind: str, scales: dict | None = None) -> list[str]:
    """Human-readable `field: want X got Y` lines for one mismatching next state."""
    if not isinstance(pred, dict) or not isinstance(real, dict):
        return [f"next: want {_short(real)!r} got {_short(pred)!r}"]
    out = []
    for k in sorted(set(real) - set(pred)):
        out.append(f"{k}: missing (want {_short(real[k])!r})")
    for k in sorted(set(pred) - set(real)):
        out.append(f"{k}: unexpected key")
    for k in sorted(set(pred) & set(real)):
        if _close(pred[k], real[k], kind, (scales or {}).get(k, 0.0)):
            continue
        p, r = pred[k], real[k]
        if k == "grid" and isinstance(p, (list, tuple)) and isinstance(r, (list, tuple)):
            cells = []
            for y, (prow, rrow) in enumerate(zip(p, r)):
                for x, (pc, rc) in enumerate(zip(str(prow), str(rrow))):
                    if pc != rc:
                        cells.append(f"grid@{x},{y}: want {rc!r} got {pc!r}")
            if len(p) != len(r):
                cells.append(f"grid: want {len(r)} rows got {len(p)}")
            out.extend(cells or ["grid: row lengths differ"])
        else:
            out.append(f"{k}: want {_short(r)!r} got {_short(p)!r}")
    return out


def _counterexample(i, t, pred, r, done, state_ok, rew_ok, done_ok, kind, scales=None) -> str:
    parts = []
    if not state_ok:
        diffs = _field_diffs(pred, t["next"], kind, scales)
        extra = len(diffs) - _CEX_MAX_FIELDS
        parts.extend(diffs[:_CEX_MAX_FIELDS])
        if extra > 0:
            parts.append(f"... {extra} more fields")
    if not rew_ok:
        parts.append(f"reward: want {_short(t.get('r', 0.0))!r} got {_short(r)!r}")
    if not done_ok:
        parts.append(f"done: want {bool(t.get('done', False))} got {bool(done)}")
    text = f"step {i}: s={_brief_state(t['s'])} a={t['a']!r} | " + "; ".join(parts)
    return text if len(text) <= _CEX_MAX_CHARS else text[: _CEX_MAX_CHARS - 3] + "..."


def _numeric_err(pred, real) -> float | None:
    """Mean relative error over numeric leaves, or None if the shapes differ."""
    if isinstance(pred, dict) and isinstance(real, dict):
        if set(pred) != set(real):
            return None
        parts = [_numeric_err(pred[k], real[k]) for k in pred]
        if any(p is None for p in parts):
            return None
        flat = [p for p in parts if p is not None]
        return float(np.mean(flat)) if flat else 0.0
    if isinstance(pred, (list, tuple)) and isinstance(real, (list, tuple)):
        if len(pred) != len(real):
            return None
        parts = [_numeric_err(a, b) for a, b in zip(pred, real)]
        if any(p is None for p in parts):
            return None
        flat = [p for p in parts if p is not None]
        return float(np.mean(flat)) if flat else 0.0
    if _is_number(pred) and _is_number(real):
        denom = max(abs(float(real)), 1e-6)
        return abs(float(pred) - float(real)) / denom
    if pred == real:
        return 0.0
    return None


def certified(result: dict, kind: str) -> bool:
    if not result.get("compile_ok"):
        return False
    frac = float(result.get("all_match") or 0.0)
    if kind == "cont":
        return frac >= TAU_CONT
    return frac == TAU_DISCRETE


def _load_wm(code_or_wm):
    if not isinstance(code_or_wm, str):
        return code_or_wm, True, ""
    reason = forbidden_reason(code_or_wm)
    if reason:
        return None, False, f"forbidden: {reason}"
    sink = io.StringIO()
    try:
        ns: dict = {}
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            _call_with_timeout(exec, extract_python(code_or_wm), ns, seconds=2.0)
        return ns["WorldModel"](), True, ""
    except Exception as exc:
        return None, False, str(exc)[:200]


def _episode_start(transitions, i: int) -> bool:
    if i == 0:
        return True
    prev, cur = transitions[i - 1], transitions[i]
    return bool(prev.get("done")) or prev.get("seed") != cur.get("seed") or prev.get("next") != cur.get("s")


def evaluate(code_or_wm, transitions, kind: str, tau: float = 0.1, scales: dict | None = None) -> dict:
    """Replay `step` over transitions.

    A model with a `reset(state)` method may keep memory across steps: reset is
    called with the first state of each episode (the first row, after a done
    row, or when the seed or the state sequence breaks). Rows are replayed in
    order. Models without reset are evaluated exactly as before.

    `kind` is `disc` or `cont`. `all_match` is the fraction of steps whose
    state, reward, and done are all correct under that kind's tolerance.
    `scales` (from `field_scales` on T_fit) switches continuous fields to gate v3;
    without it the result is gate v2. `field_match` is the per-field match rate.
    """
    if kind not in ("disc", "cont"):
        raise ValueError(f"kind must be disc or cont, got {kind!r}")
    version = GATE_VERSION if scales is None else "v3"
    wm, ok, err = _load_wm(code_or_wm)
    empty = {
        "compile_ok": ok, "next_match": 0.0, "reward_match": 0.0, "done_match": 0.0,
        "all_match": 0.0, "score": 0.0, "counterexamples": [], "gate_version": version,
        "cex_format": CEX_FORMAT, "field_match": {},
    }
    if not ok:
        empty["counterexamples"] = [f"compile error: {err}"]
        empty["error"] = err
        empty["cert"] = False
        return empty
    if not transitions:
        empty["cert"] = False
        return empty

    sink = io.StringIO()
    n_next = n_rew = n_done = n_all = 0
    next_scores, rew_scores = [], []
    mism: list[str] = []
    field_hits: dict[str, int] = {}
    reset = getattr(wm, "reset", None)
    for i, t in enumerate(transitions):
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                if callable(reset) and _episode_start(transitions, i):
                    _call_with_timeout(reset, dict(t["s"]), seconds=1.0)
                pred, r, done = _call_with_timeout(wm.step, dict(t["s"]), t["a"], seconds=1.0)
        except Exception as exc:
            next_scores.append(0.0)
            rew_scores.append(0.0)
            if len(mism) < 8:
                mism.append(f"step {i}: s={_brief_state(t['s'])} a={t['a']!r} | "
                            f"raised {type(exc).__name__}: {str(exc)[:120]}")
            continue
        state_ok = _close(pred, t["next"], kind, scales or {})
        if isinstance(pred, dict) and isinstance(t["next"], dict):
            for k, v in t["next"].items():
                hit = k in pred and _close(pred[k], v, kind, (scales or {}).get(k, 0.0))
                field_hits[k] = field_hits.get(k, 0) + int(hit)
        rew_ok = _reward_ok(r, t.get("r", 0.0), kind)
        done_ok = bool(done) is bool(t.get("done", False))
        n_next += int(state_ok)
        n_rew += int(rew_ok)
        n_done += int(done_ok)
        n_all += int(state_ok and rew_ok and done_ok)
        rel = _numeric_err(pred, t["next"])
        next_scores.append(0.0 if rel is None else math.exp(-rel / tau))
        try:
            rew_scores.append(math.exp(-abs(float(r) - float(t.get("r", 0.0))) / tau))
        except (TypeError, ValueError):
            rew_scores.append(0.0)
        if not (state_ok and rew_ok and done_ok) and len(mism) < 8:
            mism.append(_counterexample(i, t, pred, r, done, state_ok, rew_ok, done_ok, kind, scales))
    n = max(1, len(transitions))
    result = {
        "compile_ok": True,
        "next_match": n_next / n,
        "reward_match": n_rew / n,
        "done_match": n_done / n,
        "all_match": n_all / n,
        "score": 0.7 * float(np.mean(next_scores)) + 0.3 * float(np.mean(rew_scores)),
        "counterexamples": mism,
        "gate_version": version,
        "cex_format": CEX_FORMAT,
        "field_match": {k: v / n for k, v in field_hits.items()},
    }
    result["cert"] = certified(result, kind)
    return result
