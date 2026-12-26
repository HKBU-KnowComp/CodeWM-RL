"""Shared rollout + grade engine for the CodeWM-RL constructor (M_E).

One engine for every self-learning arm (ranked-SFT, GRPO) so the RL-vs-SFT
comparison is not confounded by different prompts, sampling or scoring:

  - `all_envs()`            env registry (16 games + hard_envs)
  - `rollout(env, rng)`     random-interaction traces
  - `build_prompt(env, tr, spec=...)`  constructor messages; `spec=False` = spec-ablated
  - `grade(code, held)`     replay gate -> graded score in [0,1] (compile+next+reward)

The graded score is used BOTH as the RL reward and as the ranked-SFT ranking
signal. It is evaluated on FRESH transitions (never the ones shown in the
prompt), so a lookup-table overfit to the prompt gets no credit.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import signal
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import build_game_corpus as gc  # noqa: E402
import hard_envs  # noqa: E402,F401  (registers hard envs into gc.GAMES)

from codewm_rl.sandbox import extract_python  # noqa: E402

CONSTRUCTOR_SYS = (
    "You are CodeWM-RL-Constructor. Given a spec and observed transitions of an "
    "environment, write an executable Python class `WorldModel` with "
    "`step(self, state, action)` returning `(next_state, reward, done)`. Use only "
    "`math`. Reproduce the dynamics exactly, including the reward and whether the "
    "episode is done. Output one fenced Python block and nothing else. Do not write "
    "comments or discuss the transitions."
)

HARD = ["double_pend", "acrobot", "pend_swing", "cartpole_balance"]


def _kind(g):
    if "kind" in g:
        return g["kind"]
    return "disc" if g["actions"] else "cont"


def all_envs():
    return {n: g for n, g in gc.GAMES.items()}


def rollout(env, rng, n=12, max_retry=20):
    """Random-action trace for the 16-game API (`init(rng)`, `step(state, action)`).

    `rng` must be built from a seed inside one half of `split_seeds.seed_halves`.
    Fit and fresh traces use different halves. Board families (MiniGrid and the
    rest of the 281) use `adapter_rollout` instead, because their `reset(seed)`
    is what actually places the episode.
    """
    s = env["init"](rng)
    out = []
    tries = 0
    while len(out) < n and tries < n * max_retry:
        tries += 1
        a = int(rng.integers(0, env["actions"])) if env["actions"] else float(rng.uniform(-1, 1))
        ns, r, done = env["step"](s, a)
        out.append({"s": dict(s), "a": a, "next": dict(ns), "r": float(r), "done": bool(done)})
        s = ns if not done else env["init"](rng)
    return out


def adapter_rollout(env, seeds, n, action_seed, max_retry=20):
    """Random-action trace for env_adapter envs.

    Every episode starts at `reset(seed=)` with a seed from `seeds`. `seeds`
    must be one half from `split_seeds.seed_halves` (fit or fresh), not a mix.
    """
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("seeds is empty")
    rng = np.random.default_rng(int(action_seed))
    idx = 0
    s = env["reset"](seed=seeds[0])
    out = []
    tries = 0
    while len(out) < n and tries < n * max_retry:
        tries += 1
        if env["actions"]:
            a = int(rng.integers(0, env["actions"]))
        else:
            a = [float(x) for x in np.clip(rng.uniform(-1, 1, size=env["dim"]), -1, 1)]
        ns, r, done = env["step"](a)
        out.append({"s": dict(s), "a": a, "next": dict(ns), "r": float(r),
                     "done": bool(done), "seed": seeds[idx]})
        if done:
            idx = (idx + 1) % len(seeds)
            s = env["reset"](seed=seeds[idx])
        else:
            s = ns
    return out


def _num_close(a, b, tol):
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return a == b


def _grid_edits(prev, nxt):
    """Per-cell grid edits. None if either side has no grid."""
    g0, g1 = prev.get("grid"), nxt.get("grid")
    if not isinstance(g0, list) or not isinstance(g1, list):
        return None
    edits = {}
    if len(g0) != len(g1) or any(len(a) != len(b) for a, b in zip(g0, g1)):
        edits["grid"] = g1
        return edits
    for y, (row0, row1) in enumerate(zip(g0, g1)):
        for x, (c0, c1) in enumerate(zip(row0, row1)):
            if c0 != c1:
                edits[f"grid@{x},{y}"] = f"{c0}->{c1}"
    return edits


def changed_fields(prev, nxt, tol=1e-6):
    """Fields of `nxt` that differ from `prev` (new keys count as changes).

    A v2 MiniGrid `grid` is not copied wholesale: only the cells that changed
    are written, as `grid@x,y` = `old->new`.
    """
    out = {}
    grid_edits = _grid_edits(prev, nxt)
    for k, v in nxt.items():
        if k == "grid" and grid_edits is not None:
            continue
        if k not in prev or not _num_close(prev[k], v, tol):
            out[k] = v
    if grid_edits:
        out.update(grid_edits)
    return out


def event_type(t, tol=1e-6):
    """Bucket for stratified sampling.

    MiniGrid v2 splits movement and interactions. Other environments keep
    reward, done, unchanged, and move.
    """
    if t.get("done"):
        return "done"
    try:
        if abs(float(t.get("r", 0.0))) > tol:
            return "reward"
    except (TypeError, ValueError):
        pass
    s, nxt = t.get("s") or {}, t.get("next") or {}
    if isinstance(s, dict) and "grid" in s and "dir" in s:
        try:
            a = int(t["a"])
        except (TypeError, ValueError):
            a = None
        moved = (s.get("x"), s.get("y")) != (nxt.get("x"), nxt.get("y"))
        if a in (0, 1):
            return "turn"
        if a == 2:
            return "forward_ok" if moved else "forward_blocked"
        if a in (3, 4, 5):
            changed = s.get("carrying") != nxt.get("carrying") or s.get("grid") != nxt.get("grid")
            return "interact_ok" if changed else "interact_invalid"
    if not changed_fields(s, nxt, tol):
        return "unchanged"
    return "move"


def serialize(transitions, mode="full", include_reward=False, tol=1e-6):
    """Serialize transitions for a constructor prompt.

    `full` keeps every next-state field. `diff` keeps `s` intact and writes only
    the next-state fields that changed. Reward and done are omitted unless
    `include_reward` (the teacher loop needs them; the RL prompt does not).
    """
    if mode not in ("full", "diff", "chain"):
        raise ValueError(f"unknown serialize mode {mode!r}")
    out = []
    episode_start = True
    for t in transitions:
        if mode == "chain" and not episode_start:
            row = {"a": t["a"], "next": changed_fields(t["s"], t["next"], tol)}
        else:
            nxt = t["next"] if mode == "full" or mode == "chain" else changed_fields(t["s"], t["next"], tol)
            row = {"s": t["s"], "a": t["a"], "next": nxt}
        if include_reward:
            row["r"] = t.get("r", 0.0)
            row["done"] = bool(t.get("done", False))
        out.append(row)
        episode_start = bool(t.get("done", False))
    return out


def _action_key(a):
    if isinstance(a, (list, tuple)):
        return tuple(round(float(x), 3) for x in a)
    if isinstance(a, float):
        return round(float(a), 3)
    return a


def select(transitions, n, strategy="uniform", rng=None):
    """Pick `n` transitions.

    `uniform` draws without replacement. `stratified` round-robins buckets of
    (action × event type), with event type in {reward, done, unchanged, move}.
    `all` returns every transition. Fewer than `n` available returns all of them.
    Selected rows keep their original time order.
    """
    if strategy not in ("uniform", "stratified", "all"):
        raise ValueError(f"unknown select strategy {strategy!r}")
    items = list(transitions)
    if strategy == "all" or n is None or n >= len(items):
        return items
    rng = rng if rng is not None else np.random.default_rng(0)
    if strategy == "uniform":
        idx = sorted(int(i) for i in rng.choice(len(items), size=n, replace=False))
        return [items[i] for i in idx]
    buckets: dict = {}
    for i, t in enumerate(items):
        buckets.setdefault((_action_key(t["a"]), event_type(t)), []).append(i)
    keys = list(buckets)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(buckets[k])
    picked: list[int] = []
    cursors = {k: 0 for k in keys}
    while len(picked) < n:
        progress = False
        for k in keys:
            c = cursors[k]
            if c < len(buckets[k]):
                picked.append(buckets[k][c])
                cursors[k] = c + 1
                progress = True
                if len(picked) >= n:
                    break
        if not progress:
            break
    return [items[i] for i in sorted(picked)]


def build_prompt(env, transitions, spec=True, mode="full", n=None, strategy="all",
                 rng=None, code=None, counterexamples=None, include_reward=True):
    """Markov constructor prompt: spec + selected transitions + optional latest code
    and counterexamples. History is not accumulated."""
    chosen = select(transitions, len(transitions) if n is None else n, strategy, rng)
    if not chosen:
        raise ValueError("build_prompt requires at least one transition")
    payload = serialize(chosen, mode=mode, include_reward=include_reward)
    lines = []
    if spec:
        lines.append(f"SPEC: {env['spec']}")
    lines.append(f"ACTIONS: {env['actions']}")
    lines.append(f"STATE KEYS: {sorted(chosen[0]['s'].keys())}")
    lines.append(f"TRANSITIONS: {json.dumps(payload)}")
    if code:
        lines.append(f"CURRENT CODE:\n```python\n{code}\n```")
    if counterexamples:
        text = counterexamples if isinstance(counterexamples, str) else "\n".join(counterexamples)
        lines.append(f"COUNTEREXAMPLES:\n{text}")
    if code or counterexamples:
        lines.append("Fix the model so it reproduces the transitions. Output one code block.")
    return [{"role": "system", "content": CONSTRUCTOR_SYS},
            {"role": "user", "content": "\n".join(lines)}]


def _state_scale(trans, keys):
    scale = {}
    for k in keys:
        vals = [float(t["next"][k]) for t in trans] + [float(t["s"][k]) for t in trans]
        s = float(np.std(vals)) if len(vals) else 0.0
        scale[k] = s if s > 1e-6 else 1.0
    return scale


class _StepTimeout(Exception):
    pass


def _call_with_timeout(fn, *args, seconds: float = 1.0):
    """Bound one student ``step`` call so a runaway program cannot stall RL."""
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


def grade(code, held, tol=1e-6, tau=0.1, kind="disc"):
    """Replay through the v2 gate. `score` stays the smooth shaping reward.

    `tol` is accepted so older callers keep working. Certification uses
    `gate.certified`, not this tolerance and not a 0.9 cutoff.
    """
    del tol
    from codewm_rl.gate import evaluate
    return evaluate(code, held, kind, tau=tau)
