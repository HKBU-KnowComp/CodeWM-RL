"""Domain-general closed-loop online planning over synthesized Python WorldModels.

Uses ONLY a synthesized `WorldModel` (`reset(s)`, `step(s, a) -> (ns, r, done)`)
with zero domain-specific heuristics or reward shaping:
  - Discrete envs (`kind == "disc"`): graph BFS / best-first lookahead with
    automatically detected monotonic clock keys (`step`, `t`) collapsed in the
    visited-state key while preserving `WorldModel` internal memory attributes.
  - Continuous-state envs (`kind == "cont"`): receding-horizon reward-only MPC
    mixing fine-step shooting (balancing) and macro-action-repeat shooting
    (momentum/swing-up).

Supports strictly leakage-free candidate selection from probe runs (ranking
solely by `T_fit` metrics, never touching `fresh`/`hard` scores).
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from codewm_rl.factored_py import (
    combine_factored_code,
    eval_monolithic,
    eval_outcome_phase,
    eval_state_phase,
    extract_clean_python,
    modal_reward,
)
from codewm_rl.gate import _call_with_timeout, _close
from codewm_rl.sandbox import forbidden_reason

PLANNER_VERSION = "wm-planner-v1"
# v3 = v1 + receding-horizon execution of non-goal BFS plans + step-cost termination preference.
PLANNER_VERSIONS = ("wm-planner-v1", "wm-planner-v3")


def compile_world_model(code: str) -> Any | None:
    """Compile standalone `WorldModel` source in sandboxed namespace; return instance or None."""
    clean = extract_clean_python(code or "")
    if not clean or forbidden_reason(clean):
        return None
    ns: dict[str, Any] = {}
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            _call_with_timeout(exec, clean, ns, seconds=2.0)
        cls = ns.get("WorldModel")
        if isinstance(cls, type):
            return cls()
    except Exception:
        return None
    return None


def detect_clock_keys(transitions: list[dict]) -> frozenset[str]:
    """Identify keys that strictly increment by +1 on every transition in `T_fit`."""
    if not transitions:
        return frozenset()
    cands = [
        k
        for k, v in transitions[0]["s"].items()
        if isinstance(v, int) and not isinstance(v, bool)
    ]
    clocks: list[str] = []
    for k in cands:
        if all(
            isinstance(r["s"].get(k), int)
            and isinstance(r["next"].get(k), int)
            and r["next"][k] == r["s"][k] + 1
            for r in transitions
        ):
            clocks.append(k)
    return frozenset(clocks)


def _key_order(item: tuple[Any, Any]) -> tuple[int, Any]:
    # Model-written states can mix int and str keys; str keys keep their usual order.
    k = item[0]
    return (0, k) if isinstance(k, str) else (1, repr(k))


def _freeze(obj: Any, _seen: set[int] | None = None, _depth: int = 0) -> Any:
    if _depth > 16:
        return "<depth>"
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, (bool, int, str, type(None))):
        return obj
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return "<cycle>"
    _seen.add(oid)
    try:
        if isinstance(obj, dict):
            return tuple((k, _freeze(v, _seen, _depth + 1)) for k, v in sorted(obj.items(), key=_key_order))
        if isinstance(obj, list):
            return tuple(_freeze(x, _seen, _depth + 1) for x in obj)
        if isinstance(obj, tuple):
            return tuple(_freeze(x, _seen, _depth + 1) for x in obj)
        if isinstance(obj, set):
            return tuple(sorted((_freeze(x, _seen, _depth + 1) for x in obj), key=repr))
        return repr(obj)[:120]
    finally:
        _seen.discard(oid)


def _wm_mem_sig(wm: Any) -> Any:
    """Extract lightweight hashable signature of a WorldModel's mutable memory attributes."""
    parts: list[Any] = []
    targets = [wm]
    for sub_attr in ("_s", "_o"):
        sub = getattr(wm, sub_attr, None)
        if sub is not None:
            targets.append(sub)
    for obj in targets:
        d = getattr(obj, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for k, v in sorted(d.items()):
            if k.startswith("_") or callable(v):
                continue
            if isinstance(v, (bool, int, float, str, type(None), list, dict, set, tuple)):
                parts.append((k, _freeze(v)))
    return tuple(parts)


def _state_sig(state: dict, clock_keys: frozenset[str], wm: Any) -> Any:
    st = tuple((k, _freeze(v)) for k, v in sorted(state.items(), key=_key_order) if k not in clock_keys)
    return (st, _wm_mem_sig(wm))


def _safe_step(wm: Any, state: dict, action: Any) -> tuple[dict, float, bool] | None:
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            nxt, r, d = _call_with_timeout(
                wm.step, copy.deepcopy(state), action, seconds=getattr(wm, "_step_timeout", 0.25)
            )
        if not isinstance(nxt, dict):
            return None
        return nxt, float(r), bool(d)
    except Exception:
        return None


def _safe_reset(wm: Any, state: dict) -> None:
    reset_fn = getattr(wm, "reset", None)
    if not callable(reset_fn):
        return
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            _call_with_timeout(reset_fn, copy.deepcopy(state), seconds=0.5)
    except Exception:
        pass


def plan_discrete_bfs(
    wm: Any,
    state: dict,
    n_actions: int,
    clock_keys: frozenset[str],
    *,
    max_nodes: int = 900,
    max_depth: int = 35,
    gamma: float = 0.99,
    rng: np.random.Generator | None = None,
    step_cost_terminal: bool = False,
    info: dict[str, Any] | None = None,
) -> list[int]:
    """Graph-BFS lookahead in synthesized discrete `WorldModel`; returns planned action sequence.

    `info["goal"]` reports whether the plan reaches a positive reward or win. With
    `step_cost_terminal`, a terminal path also wins over a surviving one when it beats surviving
    while paying the mildest observed step cost over the whole search depth."""
    info = info if info is not None else {}
    info["goal"] = False
    if n_actions <= 0:
        return [0]
    root_wm = copy.deepcopy(wm)
    root_sig = _state_sig(state, clock_keys, root_wm)

    # Queue entries: (state, wm_copy, path, cum_r, depth)
    q: deque[tuple[dict, Any, list[int], float, int]] = deque([(copy.deepcopy(state), root_wm, [], 0.0, 0)])
    visited: set[Any] = {root_sig}

    best_goal_path: list[int] | None = None
    best_goal_score = -1e18
    best_term_path: list[int] | None = None
    best_term_score = -1e18
    best_any_path: list[int] | None = None
    best_any_score = -1e18
    saw_neg_step = False
    mild_step_cost = -1e18
    expanded = 0

    act_order = list(range(n_actions))
    if rng is not None:
        rng.shuffle(act_order)

    while q and expanded < max_nodes:
        cur_s, cur_wm, path, cum_r, depth = q.popleft()
        expanded += 1
        if depth >= max_depth:
            continue

        for a in act_order:
            child_wm = copy.deepcopy(cur_wm)
            stepped = _safe_step(child_wm, cur_s, a)
            if stepped is None:
                continue
            ns, r, done = stepped
            new_r = cum_r + (gamma ** depth) * r
            new_path = path + [a]
            if not done and r < 0.0:
                saw_neg_step = True
                mild_step_cost = max(mild_step_cost, r)

            # Record best positive-reward path (or terminal winning path)
            if r > 0.0 and new_r > best_goal_score:
                best_goal_score = new_r
                best_goal_path = new_path
                if done:
                    info["goal"] = True
                    return best_goal_path
            elif done and new_r > best_term_score:
                best_term_score = new_r
                best_term_path = new_path

            # Score non-goal fallback: prefer higher return, surviving (not dying with r<=0), and novel state
            survive_bonus = 0.0 if (done and r <= 0.0) else 0.01 * (depth + 1)
            score = new_r + survive_bonus
            if score > best_any_score:
                best_any_score = score
                best_any_path = new_path

            if done:
                continue

            sig = _state_sig(ns, clock_keys, child_wm)
            if sig not in visited:
                visited.add(sig)
                q.append((ns, child_wm, new_path, new_r, depth + 1))

    if best_goal_path is not None:
        info["goal"] = True
        return best_goal_path
    # Shortest-path negative-step-cost tasks (e.g. CliffWalking): terminating early maximizes return
    if saw_neg_step and best_term_path is not None:
        bar = best_any_score + (mild_step_cost * max_depth if step_cost_terminal else 0.0)
        if best_term_score > bar:
            info["goal"] = step_cost_terminal
            return best_term_path
    if best_any_path is not None:
        return best_any_path
    return [int(rng.integers(0, n_actions)) if rng is not None else 0]


def plan_continuous_mpc(
    wm: Any,
    state: dict,
    n_actions: int,
    *,
    horizon: int = 35,
    n_samples: int = 64,
    macro_repeat: int = 8,
    macro_segments: int = 16,
    gamma: float = 0.995,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Reward-only receding-horizon MPC mixing fine shooting and macro-action shooting."""
    rng = rng if rng is not None else np.random.default_rng(0)
    if n_actions <= 0:
        return [0]

    best_ret = -1e18
    best_plan: list[int] = [0]

    # Half fine-grained sequences (balancing: CartPole), half macro-repeat sequences (momentum: MountainCar/Acrobot)
    n_fine = max(8, n_samples // 2)
    n_macro = max(8, n_samples - n_fine)

    for idx in range(n_fine + n_macro):
        if idx < n_fine:
            seq = [int(x) for x in rng.integers(0, n_actions, size=horizon)]
            exec_len = 1
        else:
            segs = [int(x) for x in rng.integers(0, n_actions, size=macro_segments)]
            seq = [a for a in segs for _ in range(macro_repeat)]
            exec_len = min(macro_repeat, 4)

        sim_wm = copy.deepcopy(wm)
        cur_s = copy.deepcopy(state)
        tot_r = 0.0
        for t, a in enumerate(seq):
            stepped = _safe_step(sim_wm, cur_s, a)
            if stepped is None:
                tot_r -= 100.0
                break
            ns, r, done = stepped
            tot_r += (gamma ** t) * r
            cur_s = ns
            if done:
                break
        if tot_r > best_ret:
            best_ret = tot_r
            best_plan = seq[:exec_len]

    return best_plan


def make_oracle_world_model(env_factory: Callable[[], dict[str, Any]], seed: int) -> Any:
    """The real simulator behind the WorldModel interface, for planner upper bounds.

    The simulator cannot be snapshotted, so every `step` resets a private copy to `seed` and
    replays the action prefix; the prefix lives in an underscore attribute so planner state
    signatures stay keyed on the observed state alone.
    """
    sim = env_factory()

    class OracleWorldModel:
        _step_timeout = 30.0

        def __init__(self) -> None:
            self._hist: list[Any] = []

        def reset(self, state: dict) -> None:
            self._hist = []

        def step(self, state: dict, action: Any) -> tuple[dict, float, bool]:
            sim["reset"](seed=seed)
            for a in self._hist:
                sim["step"](a)
            ns, r, d = sim["step"](action)
            self._hist.append(action)
            return ns, float(r), bool(d)

    return OracleWorldModel()


def run_closed_loop_episode(
    env: dict[str, Any],
    seed: int,
    kind: str,
    *,
    policy: str = "wm",
    wm_code: str | None = None,
    clock_keys: frozenset[str] = frozenset(),
    scales: dict[str, float] | None = None,
    max_steps: int = 100,
    max_nodes: int = 900,
    max_depth: int = 35,
    mpc_samples: int = 64,
    mpc_horizon: int = 35,
    rng_seed: int = 0,
    env_factory: Callable[[], dict[str, Any]] | None = None,
    planner: str = PLANNER_VERSION,
    fallback_exec: int = 1,
    record: list[dict] | None = None,
    explore_eps: float = 0.0,
    on_mismatch: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Execute one closed-loop episode in the REAL environment using random, synthesized-WM or
    oracle (`env_factory` replay) planning. Under wm-planner-v3 only the first `fallback_exec`
    actions of a non-goal discrete plan run before replanning.

    With `record`, every real transition is appended in `T_fit` row format; with `explore_eps`,
    each planned action is replaced by a uniform random one with that probability. With
    `on_mismatch` (requires `record`), any step whose predicted next state, reward or done
    disagrees with reality calls it after recording; a returned code string replaces the model."""
    if planner not in PLANNER_VERSIONS:
        raise ValueError(f"unknown planner {planner!r}")
    v3 = planner == "wm-planner-v3"
    rng = np.random.default_rng(rng_seed)
    n_actions = int(env["actions"]) if env.get("actions") else 0
    s = env["reset"](seed=seed)

    wm = None
    if policy == "oracle":
        wm = make_oracle_world_model(env_factory, seed)
        policy = "wm"
    elif policy == "wm":
        wm = compile_world_model(wm_code or "")
    if wm is not None:
        _safe_reset(wm, s)

    total_return = 0.0
    steps_taken = 0
    divergences = 0
    replans = 0
    swaps = 0
    plan: list[int] = []
    done = False

    for _ in range(max_steps):
        if policy == "random" or wm is None or n_actions <= 0:
            a = int(rng.integers(0, n_actions)) if n_actions > 0 else float(rng.uniform(-1.0, 1.0))
        else:
            if not plan:
                replans += 1
                if kind == "cont":
                    plan = plan_continuous_mpc(
                        wm,
                        s,
                        n_actions,
                        horizon=mpc_horizon,
                        n_samples=mpc_samples,
                        rng=rng,
                    )
                else:
                    info: dict[str, Any] = {}
                    plan = plan_discrete_bfs(
                        wm,
                        s,
                        n_actions,
                        clock_keys,
                        max_nodes=max_nodes,
                        max_depth=max_depth,
                        rng=rng,
                        step_cost_terminal=v3,
                        info=info,
                    )
                    if v3 and not info["goal"]:
                        plan = plan[: max(1, fallback_exec)]
            a = plan.pop(0)
            if explore_eps > 0.0 and n_actions > 0 and rng.random() < explore_eps:
                a = int(rng.integers(0, n_actions))
                plan = []

        ns_real, r_real, done = env["step"](a)
        total_return += float(r_real)
        steps_taken += 1
        if record is not None:
            record.append(
                {
                    "s": copy.deepcopy(s),
                    "a": a,
                    "next": copy.deepcopy(ns_real),
                    "r": float(r_real),
                    "done": bool(done),
                    "seed": int(seed),
                }
            )

        if wm is not None and policy == "wm":
            pred = _safe_step(wm, s, a)
            state_ok = pred is not None and _close(pred[0], ns_real, kind, scales or {})
            if not state_ok:
                divergences += 1
                plan = []  # force immediate replan on model-reality divergence
            outcome_ok = (
                pred is not None and abs(float(pred[1]) - float(r_real)) <= 1e-6 and bool(pred[2]) == bool(done)
            )
            if on_mismatch is not None and not (state_ok and outcome_ok) and not done:
                new_code = on_mismatch()
                if new_code is not None:
                    new_wm = compile_world_model(new_code)
                    if new_wm is not None:
                        wm = new_wm
                        _safe_reset(wm, ns_real)
                        swaps += 1
                        plan = []

        s = ns_real
        if done:
            break

    return {
        "seed": int(seed),
        "return": round(float(total_return), 6),
        "steps": int(steps_taken),
        "done": bool(done),
        "divergences": int(divergences),
        "div_rate": round(divergences / max(1, steps_taken), 4),
        "replans": int(replans),
        "swaps": int(swaps),
        "wm_compiled": bool(wm is not None) if policy == "wm" else True,
    }


def _code_length(code: str) -> int:
    """Characters of non-blank, non-comment source lines (description length for MDL tie-breaks)."""
    return sum(
        len(ln.strip()) for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")
    )


def _bfs_reaches_above_modal(
    wm: Any,
    init_states: list[dict],
    n_actions: int,
    clock_keys: frozenset[str],
    r_mode: float,
    max_nodes: int = 350,
    max_depth: int = 25,
) -> int:
    """Count how many `T_fit` initial states can reach `reward > r_mode` under BFS in `wm`."""
    hits = 0
    for s0 in init_states:
        root_wm = copy.deepcopy(wm)
        _safe_reset(root_wm, copy.deepcopy(s0))
        q: deque[tuple[dict, Any, int]] = deque([(copy.deepcopy(s0), root_wm, 0)])
        visited = {_state_sig(s0, clock_keys, root_wm)}
        found = False
        expanded = 0
        while q and expanded < max_nodes and not found:
            cur_s, cur_wm, depth = q.popleft()
            expanded += 1
            if depth >= max_depth:
                continue
            for a in range(n_actions):
                cwm = copy.deepcopy(cur_wm)
                stepped = _safe_step(cwm, cur_s, a)
                if stepped is None:
                    continue
                ns, r, done = stepped
                if float(r) > float(r_mode) + 1e-9:
                    found = True
                    break
                if done:
                    continue
                sig = _state_sig(ns, clock_keys, cwm)
                if sig not in visited:
                    visited.add(sig)
                    q.append((ns, cwm, depth + 1))
        if found:
            hits += 1
    return hits


def _probe_files(probe_dir: Path | list[Path], slug: str, max_samples: int | None = None) -> list[Path]:
    """Probe sample files per dir; `max_samples` keeps samples s0..s{max_samples-1} of each dir."""
    dirs = probe_dir if isinstance(probe_dir, list) else [probe_dir]
    out = []
    for d in dirs:
        for p in sorted((d / "envs").glob(f"{slug}__s*.json")):
            if max_samples is None or int(p.stem.rsplit("__s", 1)[1]) < max_samples:
                out.append(p)
    return out


def _select_monolithic(
    spec: str,
    fit: list[dict],
    kind: str,
    cands: dict[str, tuple[tuple[float, ...], str, str]],
    optimism: bool,
) -> dict[str, Any]:
    """Pick one whole `WorldModel.step` program; a monolithic model cannot mix state and outcome
    code across samples, so the optimism filter searches over whole programs only."""
    ranked = sorted(cands.values(), key=lambda x: x[0], reverse=True)
    best = ranked[0]
    if optimism and kind == "disc" and fit:
        init_states = [fit[i]["s"] for i in range(len(fit)) if i == 0 or fit[i - 1].get("done")][:4]
        try:
            n_actions = max(int(r["a"]) for r in fit) + 1
        except (TypeError, ValueError):
            n_actions = 0
        if init_states and n_actions > 0:
            ck = detect_clock_keys(fit)
            r_mode = modal_reward(fit)
            floor = max(0.80, best[0][0] - 0.10)
            for cand in ranked[:24]:
                if cand[0][0] < floor:
                    break
                wm = compile_world_model(cand[1])
                if wm is not None and _bfs_reaches_above_modal(wm, init_states, n_actions, ck, r_mode) > 0:
                    best = cand
                    break
    return {
        "spec": spec,
        "source_file": best[2],
        "fit_rows": len(fit),
        "fit_all_match": best[0][0],
        "fit_state_match": best[0][2],
        "fit_outcome_match": best[0][0],
        "code": best[1],
    }


def select_effect_fit_code(
    probe_dir: Path | list[Path],
    spec: str,
    fit: list[dict],
    kind: str = "disc",
    scales: dict | None = None,
    mdl: bool = False,
    optimism: bool = False,
    outcome_precision: bool = False,
    max_samples: int | None = None,
) -> dict[str, Any] | None:
    """Select StateModel and OutcomeModel independently by effect-stratified `T_fit` accuracy.

    Pools every compiling turn of every sample (across all dirs when given a list), ranks StateModels by macro accuracy over
    (action, changes-state) groups and OutcomeModels by macro accuracy over
    (salient-reward, done) groups, breaking ties by transition-averaged accuracy. With `mdl`,
    remaining ties go to the shortest program instead of the first one found. With `optimism`,
    discrete selection also filters out dead zero-reward shells by preferring high-fit candidates
    where short BFS from `T_fit` initial states can reach a reward above the modal reward.
    """
    slug = spec.replace(":", "__").replace("/", "_")
    state_cands: dict[str, tuple[tuple[float, ...], str, str]] = {}
    outcome_cands: dict[str, tuple[tuple[float, ...], str, str]] = {}
    best_s: tuple[tuple[float, ...], str, str] | None = None
    best_o: tuple[tuple[float, ...], str, str] | None = None
    mono_cands: dict[str, tuple[tuple[float, ...], str, str]] = {}
    for pth in _probe_files(probe_dir, slug, max_samples):
        rec = json.loads(pth.read_text())
        if rec.get("spec") != spec:
            continue
        if rec.get("mode") == "monolithic":
            for t in rec.get("turns") or []:
                if not t.get("compile_ok") or not t.get("code") or t["code"] in mono_cands:
                    continue
                res = eval_monolithic(t["code"], fit, kind=kind, scales=scales)
                if not res["compile_ok"]:
                    continue
                st = eval_state_phase(t["code"], fit, kind=kind, scales=scales)
                key = (
                    float(res["all_match"]),
                    float(st.get("effect_macro_match", 0.0)) if st["compile_ok"] else 0.0,
                    float(res["next_match"]),
                    -_code_length(t["code"]) if mdl else 0,
                )
                mono_cands[t["code"]] = (key, t["code"], str(pth))
            continue
        if rec.get("mode", "factored") != "factored":
            continue
        for t in rec.get("state_turns") or []:
            if not t.get("compile_ok") or not t.get("code"):
                continue
            res = eval_state_phase(t["code"], fit, kind=kind, scales=scales)
            if not res["compile_ok"]:
                continue
            key = (
                0.5 * float(res["effect_macro_match"]) + 0.5 * float(res["next_match"]),
                float(res["effect_macro_match"]),
                float(res["next_match"]),
                -_code_length(t["code"]) if mdl else 0,
            )
            if t["code"] not in state_cands or key > state_cands[t["code"]][0]:
                state_cands[t["code"]] = (key, t["code"], str(pth))
            if best_s is None or key > best_s[0]:
                best_s = (key, t["code"], str(pth))
        for t in rec.get("outcome_turns") or []:
            if not t.get("compile_ok") or not t.get("code"):
                continue
            res = eval_outcome_phase(None, t["code"], fit, kind=kind, scales=scales)
            if not res["compile_ok"]:
                continue
            if outcome_precision:
                key = (
                    float(res["oracle_outcome_match"]),
                    float(res["effect_outcome_match"]),
                    float(res["oracle_outcome_match"]),
                    -_code_length(t["code"]) if mdl else 0,
                )
            else:
                key = (
                    0.5 * float(res["effect_outcome_match"]) + 0.5 * float(res["oracle_outcome_match"]),
                    float(res["effect_outcome_match"]),
                    float(res["oracle_outcome_match"]),
                    -_code_length(t["code"]) if mdl else 0,
                )
            if t["code"] not in outcome_cands or key > outcome_cands[t["code"]][0]:
                outcome_cands[t["code"]] = (key, t["code"], str(pth))
            if best_o is None or key > best_o[0]:
                best_o = (key, t["code"], str(pth))
    if best_s is None or best_o is None:
        if mono_cands:
            return _select_monolithic(spec, fit, kind, mono_cands, optimism)
        return None

    if optimism and kind == "disc" and fit:
        init_states = [
            fit[i]["s"] for i in range(len(fit)) if i == 0 or fit[i - 1].get("done")
        ][:4]
        try:
            n_actions = max(int(r["a"]) for r in fit) + 1
        except (TypeError, ValueError):
            n_actions = 0
        if init_states and n_actions > 0:
            ck = detect_clock_keys(fit)
            r_mode = modal_reward(fit)
            best_ora = best_o[0][2]
            ora_floor = max(0.80, best_ora - 0.10)
            s_floor = best_s[0][0] - 0.05
            ranked_o = sorted(outcome_cands.values(), key=lambda x: x[0], reverse=True)
            ranked_s = sorted(state_cands.values(), key=lambda x: x[0], reverse=True)

            def _hits(s_code: str, o_code: str) -> int:
                wm = compile_world_model(combine_factored_code(s_code, o_code))
                if wm is None:
                    return 0
                return _bfs_reaches_above_modal(wm, init_states, n_actions, ck, r_mode)

            def _search_outcomes(s_cand) -> tuple[Any, int]:
                checked = 0
                for cand_o in ranked_o:
                    if cand_o[0][2] < ora_floor:
                        continue
                    if checked >= 24:
                        break
                    checked += 1
                    h = _hits(s_cand[1], cand_o[1])
                    if h > 0:
                        return cand_o, h
                return best_o, 0

            def _search_states(o_cand) -> tuple[Any, int]:
                for cand_s in ranked_s[1:16]:
                    if cand_s[0][0] < s_floor:
                        break
                    h = _hits(cand_s[1], o_cand[1])
                    if h > 0:
                        return cand_s, h
                return best_s, 0

            # If (best_s, best_o) is already reachable, keep it unchanged.
            chosen_hits = _hits(best_s[1], best_o[1])
            if chosen_hits == 0:
                # Diagnose which phase causes unreachability from T_fit alone:
                # high effect_outcome_match means best_o already fits rare reward events
                # (not a dead constant-reward shell), so search StateModels first instead
                # of downgrading a high-accuracy OutcomeModel to a false-positive one.
                if best_o[0][1] >= 0.90:
                    best_s, chosen_hits = _search_states(best_o)
                    if chosen_hits == 0:
                        best_o, chosen_hits = _search_outcomes(best_s)
                else:
                    best_o, chosen_hits = _search_outcomes(best_s)
                    if chosen_hits == 0:
                        best_s, chosen_hits = _search_states(best_o)

    return {
        "spec": spec,
        "source_file": f"{best_s[2]} + {best_o[2]}",
        "fit_rows": len(fit),
        "fit_all_match": best_o[0][1],
        "fit_state_match": best_s[0][1],
        "fit_outcome_match": best_o[0][2],
        "code": combine_factored_code(best_s[1], best_o[1]),
    }


def select_best_fit_code(probe_dir: Path | list[Path], spec: str) -> dict[str, Any] | None:
    """Select the best synthesized WorldModel for `spec` strictly by `T_fit` metrics (zero test leakage).

    A list of probe dirs is pooled into one candidate set."""
    slug = spec.replace(":", "__").replace("/", "_")
    cands = _probe_files(probe_dir, slug)
    best: tuple[tuple[float, float, float], dict[str, Any]] | None = None

    for pth in cands:
        rec = json.loads(pth.read_text())
        if rec.get("spec") != spec:
            continue
        mode = rec.get("mode", "factored")
        if mode == "factored":
            st_turns = [t for t in (rec.get("state_turns") or []) if t.get("compile_ok")]
            ot_turns = [t for t in (rec.get("outcome_turns") or []) if t.get("compile_ok")]
            if not st_turns or not ot_turns:
                continue
            best_s = max(st_turns, key=lambda x: float(x.get("next_match", 0.0)))
            best_o = max(
                ot_turns,
                key=lambda x: (float(x.get("e2e_all_match", 0.0)), float(x.get("oracle_outcome_match", 0.0))),
            )
            code = combine_factored_code(best_s["code"], best_o["code"])
            key = (
                float(best_o.get("e2e_all_match", 0.0)),
                float(best_s.get("next_match", 0.0)),
                float(best_o.get("oracle_outcome_match", 0.0)),
            )
        else:
            m_turns = [t for t in (rec.get("turns") or []) if t.get("compile_ok")]
            if not m_turns:
                continue
            bm = max(m_turns, key=lambda x: float(x.get("all_match", 0.0)))
            code = extract_clean_python(bm["code"])
            key = (float(bm.get("all_match", 0.0)), float(bm.get("next_match", 0.0)), float(bm.get("all_match", 0.0)))

        if best is None or key > best[0]:
            best = (
                key,
                {
                    "spec": spec,
                    "source_file": str(pth),
                    "fit_rows": int(rec.get("fit_rows", 0)),
                    "fit_all_match": key[0],
                    "fit_state_match": key[1],
                    "fit_outcome_match": key[2],
                    "code": code,
                },
            )
    return best[1] if best is not None else None
