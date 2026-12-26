#!/usr/bin/env python3
"""Schema-style code world model on the 281 board (MiniGrid / Atari first).

This ports Schema's inner loop onto our env adapter (`deepseek_code_wm_real.make_env`):

  explore -> write `WorldModel.step(state, action)` -> CERTIFY (replay the code over the
  FULL recorded timeline, exact next-state + reward) -> REPAIR from the mismatch -> PLAN
  inside the code -> EXECUTE with per-step verification -> VOID the plan on any mismatch ->
  record the real transition -> repeat.

Where Schema uses ARC grids + BFS to a `is_win_condition`, here the model is
`step(state, action) -> (next_state, reward, done)` over textified state, planning is BFS
(sparse reward, e.g. MiniGrid) or random shooting (dense reward, e.g. Atari).

  python3.11 scripts/schema_code_wm_281.py --env minigrid:MiniGrid-Empty-5x5-v0
  python3.11 scripts/schema_code_wm_281.py --env atari:Pong --max-rounds 2 --episodes 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import deepseek_code_wm_real as cw  # noqa: E402
from codewm_rl.config import load_teacher_settings  # noqa: E402
from codewm_rl.constructor_task import build_prompt as ctor_prompt, select  # noqa: E402
from codewm_rl.gate import certified as gate_certified  # noqa: E402
from codewm_rl.trivial_wm import trivial_best  # noqa: E402
from codewm_rl.llm import chat  # noqa: E402
from codewm_rl.param_fit import PARAM_INSTRUCTION, fit_params  # noqa: E402
from codewm_rl.sandbox import extract_python, forbidden_reason  # noqa: E402

# deepseek-flash off-peak USD per token (configs/teacher.yaml).
_PRICE_HIT = 0.003 / 1e6
_PRICE_MISS = 0.15 / 1e6
_PRICE_OUT = 0.60 / 1e6
SPLIT_SEEDS = {"coldstart": (0, 79), "rl": (80, 159), "test": (160, 255)}
# N=8 full prompts exceed 3500 tokens on these four. P0-2 records them as chain-only.
CHAIN_ONLY = {
    "MiniGrid-KeyCorridorS3R3-v0",
    "MiniGrid-MemoryS13-v0",
    "MiniGrid-ObstructedMaze-2Dl-v0",
    "MiniGrid-ObstructedMaze-2Dlhb-v0",
}
ENV_COST_CAP = 0.50
TOTAL_COST_CAP = 50.0
LEDGER = REPO / "runs" / "v2" / "schema_281" / "cost_ledger.json"

def compile_wm(code: str):
    reason = forbidden_reason(code)
    if reason:
        raise ValueError(f"forbidden: {reason}")
    ns: dict = {}
    exec(extract_python(code), ns)
    return ns["WorldModel"]()


def _usage(resp) -> dict:
    u = getattr(resp, "usage", None)
    if u is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "cache_hit_tokens": 0,
                "cache_miss_tokens": 0, "cost_usd": 0.0}
    prompt = int(getattr(u, "prompt_tokens", 0) or 0)
    comp = int(getattr(u, "completion_tokens", 0) or 0)
    hit = int(getattr(u, "prompt_cache_hit_tokens", 0) or 0)
    miss = int(getattr(u, "prompt_cache_miss_tokens", 0) or 0)
    if hit + miss == 0:
        miss = prompt
    est = getattr(u, "estimated_cost", None)
    if est is None and isinstance(getattr(u, "model_extra", None), dict):
        est = u.model_extra.get("estimated_cost")
    # DeepInfra reports the provider's own price; the constants above are DeepSeek rates.
    cost = float(est) if est is not None else hit * _PRICE_HIT + miss * _PRICE_MISS + comp * _PRICE_OUT
    return {"prompt_tokens": prompt, "completion_tokens": comp, "cache_hit_tokens": hit,
            "cache_miss_tokens": miss, "cost_usd": cost}


def env_split(spec: str) -> str:
    fam, name = spec.split(":", 1)
    data = yaml.safe_load((REPO / "configs" / "split.yaml").read_text())
    for split in ("coldstart", "rl", "test"):
        names = data.get("splits", {}).get(split, {}).get(fam, []) or []
        if name in names:
            return split
    return "coldstart"


def fit_fresh_seeds(spec: str):
    """Disjoint fit/fresh seeds inside the split's seed range (configs/split.yaml)."""
    lo, hi = SPLIT_SEEDS[env_split(spec)]
    seeds = list(range(lo, hi + 1))
    mid = len(seeds) // 2
    return seeds[:mid], seeds[mid:]


def build_prompt(env, buffer, code, error, cap=60, mode="full", strategy="stratified", rng=None):
    """Markov prompt: spec + selected fit transitions + latest code + latest counterexamples."""
    return ctor_prompt(
        env, buffer, spec=True, mode=mode, n=cap, strategy=strategy, rng=rng,
        code=code, counterexamples=error or None, include_reward=True,
    )


def _add_usage(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if k == "cost_usd" or k.endswith("_tokens"):
            out[k] = float(out.get(k) or 0) + float(v or 0)
    return out


TEACHER_V3_INSTRUCTION = (
    "Return only the Python program. Do not reason in comments: at most one short comment "
    "line per block, and at most 200 lines in total. Every path of step must return "
    "(next_state, reward, done)."
)


def _write_model_v3(msgs, settings, max_tokens, temperature, effort):
    """Teacher v3: moderate thinking; if the reply has no code or was cut off, ask again
    with thinking off, the earlier reasoning as notes, and a no-comment instruction."""
    msgs = [dict(m) for m in msgs]
    msgs[1]["content"] = msgs[1]["content"] + "\n" + TEACHER_V3_INSTRUCTION
    resp = chat(msgs, settings=settings, temperature=temperature, max_tokens=max_tokens,
                thinking={"type": "enabled"}, reasoning_effort=effort)
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or ""
    usage = _usage(resp)
    code_out = cw.unwrap_code(msg.content or "")
    cut = getattr(resp.choices[0], "finish_reason", None) == "length"
    if code_out.strip() and not cut:
        return code_out, reasoning, usage
    notes = reasoning[-12000:]
    retry = msgs + [{"role": "user", "content":
                     ("Your earlier reasoning (it may be cut off):\n" + notes + "\n\n" if notes else "")
                     + "Now write the complete program. " + TEACHER_V3_INSTRUCTION}]
    resp2 = chat(retry, settings=settings, temperature=temperature, max_tokens=8192,
                 thinking={"type": "disabled"}, reasoning_effort="disabled")
    code_out = cw.unwrap_code(resp2.choices[0].message.content or "")
    usage = _add_usage(usage, _usage(resp2))
    usage["retry"] = 1.0
    usage["retry_cut"] = float(getattr(resp2.choices[0], "finish_reason", None) == "length")
    return code_out, reasoning, usage


def write_model(env, buffer, code, error, settings, max_tokens, cap=60, mode="full",
                strategy="stratified", rng=None, temperature=0.7, extra_instruction="",
                teacher="v2", effort="low"):
    msgs = build_prompt(env, buffer, code, error, cap=cap, mode=mode, strategy=strategy, rng=rng)
    if extra_instruction:
        msgs[1]["content"] = msgs[1]["content"] + "\n" + extra_instruction
    if teacher == "v3":
        code_out, reasoning, usage = _write_model_v3(msgs, settings, max_tokens, temperature, effort)
        return code_out, reasoning, usage, msgs
    resp = chat(
        msgs, settings=settings, temperature=temperature, max_tokens=max_tokens,
        thinking={"type": "enabled"}, reasoning_effort="high",
    )
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or ""
    usage = _usage(resp)
    code_out = cw.unwrap_code(msg.content or "")
    # High reasoning effort spends max_tokens before any program is emitted.
    # Ask once more with thinking off so the turn still has code to certify.
    if not code_out.strip():
        resp2 = chat(
            msgs, settings=settings, temperature=temperature, max_tokens=min(4096, max_tokens),
            thinking={"type": "disabled"}, reasoning_effort="disabled",
        )
        msg2 = resp2.choices[0].message
        code_out = cw.unwrap_code(msg2.content or "")
        usage = _add_usage(usage, _usage(resp2))
    return code_out, reasoning, usage, msgs


def _state_map(state):
    """Numeric state as a string-keyed map. A list prediction is not a dict state."""
    if isinstance(state, dict):
        out = {}
        for k, v in state.items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                return None
        return out
    try:
        vals = [float(x) for x in np.ravel(state)]
    except (TypeError, ValueError):
        return None
    return {str(i): v for i, v in enumerate(vals)}


def _states_close(pred, real, tol, kind="disc") -> tuple[bool, str]:
    """Structural compare. Grids and strings go through the v2 gate, not float()."""
    from codewm_rl.gate import _close
    ok = _close(pred, real, kind, tol if isinstance(tol, dict) else {})
    return ok, "" if ok else "state mismatch"


def certify(wm, buffer, tol, kind="disc"):
    """Replay through codewm_rl.gate. A float `tol` is ignored (gate v2 owns the cutoff);
    a dict `tol` is the gate v3 field scales from T_fit."""
    from codewm_rl.gate import evaluate
    result = evaluate(wm, buffer, kind, scales=tol if isinstance(tol, dict) else None)
    return result["all_match"], result["counterexamples"], result


def _roll(wm, s, seq):
    st, g = dict(s), 0.0
    for a in seq:
        try:
            st, r, done = wm.step(dict(st), a)
            g += float(r)
        except Exception:  # noqa: BLE001
            return -1e9
        if done:
            break
    return g


def bfs_path(wm, s, actions, horizon=40, max_nodes=20000):
    """Shortest action path to a positive-reward step (discrete, sparse reward)."""
    def _key_val(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return repr(v)
        return round(float(v), 6)

    key = lambda d: tuple(sorted((k, _key_val(v)) for k, v in d.items()))
    q = deque([(dict(s), [])])
    seen = {key(s)}
    nodes = 0
    while q and nodes < max_nodes:
        st, path = q.popleft()
        nodes += 1
        if len(path) >= horizon:
            continue
        for a in range(actions):
            try:
                ns, r, done = wm.step(dict(st), a)
                r = float(r)
            except Exception:  # noqa: BLE001
                continue
            if r > 0:
                return path + [a]
            if done:
                continue
            k = key(ns)
            if k not in seen:
                seen.add(k)
                q.append((dict(ns), path + [a]))
    return None


def _cont_action(a, dim: int) -> list[float]:
    """Continuous action as a length-`dim` list in [-1, 1]."""
    dim = max(1, int(dim or 1))
    if isinstance(a, (int, float)):
        vals = [float(a)] * dim
    else:
        vals = [float(x) for x in np.ravel(a)]
        if len(vals) < dim:
            vals = vals + [0.0] * (dim - len(vals))
        vals = vals[:dim]
    return [float(np.clip(v, -1.0, 1.0)) for v in vals]


def plan_sequence(wm, s, actions, rng, kind, horizon, dim=1, scalar_action=False):
    if kind == "bfs" and actions:
        p = bfs_path(wm, s, actions, horizon=horizon)
        if p:
            return p
        kind = "shoot"  # fall back
    if actions:
        best, bestg = None, -1e9
        for _ in range(96):
            seq = [int(rng.integers(0, actions)) for _ in range(horizon)]
            g = _roll(wm, s, seq)
            if g > bestg:
                bestg, best = g, seq
        return best
    # continuous: CEM over a dim-vector at each step
    dim = max(1, int(dim or 1))

    def _pack(mat):
        if scalar_action:
            return [float(row[0]) for row in mat]
        return [row.tolist() for row in mat]

    mu = np.zeros((horizon, dim)); sig = np.ones((horizon, dim)); best = np.zeros((horizon, dim))
    for _ in range(4):
        P = np.clip(rng.normal(mu, sig, size=(48, horizon, dim)), -1, 1)
        R = np.array([_roll(wm, s, _pack(p)) for p in P])
        idx = np.argsort(R)[-5:]
        mu = P[idx].mean(0); sig = P[idx].std(0) + 1e-3; best = P[idx[-1]]
    return _pack(best)


def execute(env, wm, s, seq, tol, kind="disc"):
    """Run the committed plan in the real env; stop (void) at the first mismatch."""
    traj, G, surprise = [], 0.0, ""
    dim = int(env.get("dim") or 1)
    scalar = bool(env.get("scalar_action"))
    for a in seq:
        if env["actions"]:
            a = cw._clamp(a, env["actions"])
            aa = int(a)
        elif scalar:
            aa = float(_cont_action(a, 1)[0])
            a = aa
        else:
            aa = _cont_action(a, dim)
            a = aa
        pred = pred_r = None
        try:
            pred, pred_r, _ = wm.step(dict(s), a)
        except Exception:  # noqa: BLE001
            pass
        ns, r, done = env["step"](a)
        traj.append({"s": dict(s), "a": aa, "next": dict(ns), "r": float(r), "done": bool(done)})
        if pred is not None:
            from codewm_rl.gate import _reward_ok
            try:
                pred_rf = float(pred_r)
            except (TypeError, ValueError):
                surprise = f"VED: model reward is not a number (a={a}); pred_rew={pred_r!r}"
                return traj, G, surprise, ns, done
            state_ok, _diff = _states_close(pred, ns, tol, kind)
            rew_ok = _reward_ok(pred_r, r, kind)
            mismatch = not (rew_ok and state_ok)
            if mismatch:
                surprise = (f"VED: model mispredicted this step (a={a}); "
                            f"pred_rew={pred_rf:.3f} real_rew={float(r):.3f}")
                return traj, G, surprise, ns, done
        G += float(r)
        s = ns
        if done:
            break
    return traj, G, surprise, s, done


def collect_seeded(env, rng, seeds, max_steps):
    """One episode per seed. Each transition is tagged with that seed.

    `reset` must accept `seed`. A missing parameter is a protocol error, not a
    cue to fall back on the global RNG.
    """
    traj = []
    for seed in seeds:
        s = env["reset"](seed=int(seed))
        scalar = bool(env.get("scalar_action"))
        for _ in range(max_steps):
            if env["actions"]:
                a = int(rng.integers(0, env["actions"]))
                aa = int(a)
            elif scalar:
                a = float(np.clip(rng.uniform(-1.0, 1.0), -1.0, 1.0))
                aa = a
            else:
                a = np.clip(rng.uniform(-1, 1, size=env["dim"]).astype(np.float32), -1, 1)
                aa = [float(x) for x in a]
            ns, r, done = env["step"](a)
            traj.append({"s": dict(s), "a": aa,
                         "next": dict(ns), "r": float(r), "done": bool(done), "seed": int(seed)})
            s = ns
            if done:
                break
    return traj


def collect_random(env, rng, episodes, max_steps):
    traj = []
    for _ in range(episodes):
        s = env["reset"]()
        for _ in range(max_steps):
            a = (int(rng.integers(0, env["actions"])) if env["actions"]
                 else np.clip(rng.uniform(-1, 1, size=env["dim"]).astype(np.float32), -1, 1))
            ns, r, done = env["step"](a)
            traj.append({"s": dict(s), "a": int(a) if env["actions"] else [float(x) for x in a],
                         "next": dict(ns), "r": float(r), "done": bool(done)})
            s = ns
            if done:
                break
    return traj


def _ledger_read(path: Path) -> float:
    if not path.is_file():
        return 0.0
    try:
        return float(json.loads(path.read_text()).get("usd", 0.0))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def _ledger_spent() -> float:
    return _ledger_read(LEDGER)


def _cap_spent(ledger_path: Path | None) -> float:
    """Default ledger: the schema ledger only. A custom ledger also counts prior spend."""
    if ledger_path is None:
        return _ledger_spent()
    paths = [
        LEDGER,
        REPO / "runs" / "v2" / "e2" / "p3g_teacher_patch" / "cost_ledger.json",
        REPO / "runs" / "v2" / "e3" / "fit_teacher" / "cost_ledger.json",
        Path(ledger_path),
    ]
    total = 0.0
    seen = set()
    for path in paths:
        key = str(path.expanduser().resolve())
        if key in seen:
            continue
        seen.add(key)
        total += _ledger_read(path)
    return total


def _ledger_add(usd: float, env: str, path: Path | None = None) -> None:
    path = LEDGER if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.is_file() else {"usd": 0.0, "events": []}
    data["usd"] = round(float(data.get("usd", 0.0)) + float(usd), 6)
    data.setdefault("events", []).append({"env": env, "usd": round(float(usd), 6), "ts": time.time()})
    path.write_text(json.dumps(data, indent=2) + "\n")


def _fit_note(costs: list) -> str:
    if not costs:
        return "FIT RESIDUAL: none"
    return f"FIT RESIDUAL sum of squares: {min(costs):.6g}"


def _turn_row(spec, rnd, attempt, prompt_msgs, reasoning, code, cert_fit, cert_strat, cert_uni,
              mism, usage, tb, state_version, nontrivial, code_before_fit=None,
              fit_residual=None):
    prompt = ""
    if prompt_msgs and len(prompt_msgs) > 1:
        prompt = prompt_msgs[1].get("content", "")
    row = {
        "env": spec, "round": rnd, "attempt": attempt,
        "prompt": prompt, "reasoning": reasoning, "code": code,
        "cert_fit": cert_fit,
        "cert_fresh": cert_strat,
        "cert_fresh_strat": cert_strat,
        "cert_fresh_uniform": cert_uni,
        "counterexamples": mism,
        "trivial_best": {
            "name": tb.get("name"),
            "all_match": tb.get("all_match"),
            "cert": bool(tb.get("cert")),
        },
        "trivial_best_all_match": tb.get("all_match"),
        "nontrivial": bool(nontrivial),
        "state_version": state_version,
        "gate_version": "v2",
        "usage": usage,
    }
    if code_before_fit is not None:
        row["code_before_fit"] = code_before_fit
        row["fit_residual"] = fit_residual
    return row


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(spec: str, args) -> dict:
    if getattr(args, "grounded_dir", None) and spec.startswith("minigrid:"):
        from codewm_rl.envs.grounded_minigrid import make_grounded_minigrid
        env = make_grounded_minigrid(spec.split(":", 1)[1], args.grounded_dir,
                                     getattr(args, "grounded_mode", "pixel"))
    else:
        env = cw.make_env(spec, state=getattr(args, "state", "v2"))
    rng = np.random.default_rng(args.seed)
    writer = getattr(args, "writer", None)
    settings = None if writer is not None else load_teacher_settings("value")
    kind = "bfs" if spec.startswith("minigrid") else "shoot"
    gate_kind = "disc" if env.get("actions") else "cont"
    tol = 1e-6 if gate_kind == "disc" else 1e-3
    mode = getattr(args, "serialize", "full")
    strategy = getattr(args, "select", "stratified")
    cap = getattr(args, "prompt_n", 32)
    temperature = float(getattr(args, "temperature", 0.7))
    # "fresh" is the teacher behaviour. "fit" is the student eval protocol: the
    # stop rule and exploration resets see only the fit seed range.
    stop_on = getattr(args, "stop_on", "fresh")
    fit_only = stop_on == "fit"
    state_version = env.get("state_version", getattr(args, "state", "v1"))
    env_name = spec.split(":", 1)[-1]
    if state_version == "v2" and env_name in CHAIN_ONLY:
        mode = "chain"

    fit_seeds, fresh_seeds = fit_fresh_seeds(spec)
    shift = int(getattr(args, "run_index", 0)) % max(1, len(fit_seeds))
    fit_seeds = fit_seeds[shift:] + fit_seeds[:shift]
    t_fit = collect_seeded(env, rng, fit_seeds[: args.init_episodes], args.max_steps)
    pool_n = int(getattr(args, "fresh_pool", 300))
    fresh_k = int(getattr(args, "fresh_k", 60))
    fresh_pool = []
    for seed in fresh_seeds:
        if len(fresh_pool) >= pool_n:
            break
        fresh_pool.extend(collect_seeded(env, rng, [int(seed)], args.max_steps))
    fresh_pool = fresh_pool[:pool_n]
    if fresh_pool:
        take = min(fresh_k, len(fresh_pool))
        t_fresh_uniform = select(fresh_pool, take, "uniform", rng)
        t_fresh = select(fresh_pool, take, "stratified", rng)
    else:
        t_fresh_uniform, t_fresh = [], []
    if getattr(args, "gate", "v2") == "v3" and gate_kind == "cont":
        from codewm_rl.gate import field_scales
        tol = field_scales(t_fit)
    scales = tol if isinstance(tol, dict) else None
    env_kind = "minigrid" if spec.startswith("minigrid") else ("cont" if gate_kind == "cont" else "disc")
    tb = trivial_best(env_kind, t_fit, t_fresh, gate_kind, scales) if t_fresh else {
        "name": None, "all_match": 0.0, "cert": False,
    }
    if args.oracle_seed and args.grounded_dir and spec.startswith("minigrid:"):
        from codewm_rl.envs.grounded_minigrid import oracle_transitions
        seeded = oracle_transitions(spec.split(":", 1)[1], args.grounded_dir,
                                    getattr(args, "grounded_mode", "pixel"),
                                    args.oracle_seed, args.max_steps)
        for row in seeded:
            row["seed"] = int(args.oracle_seed)
        t_fit += seeded
        print(f"[{spec}] oracle-seeded {len(seeded)} transitions into T_fit "
              f"({sum(1 for t in seeded if t['r'] > 0)} with reward>0)", flush=True)
    rounds, code, n_llm = [], None, 0
    cost_usd = 0.0
    param_fit_on = bool(getattr(args, "param_fit", False))
    ledger_path = getattr(args, "ledger", None)
    if ledger_path:
        ledger_path = Path(ledger_path)
    extra_instruction = PARAM_INSTRUCTION if param_fit_on else ""
    carry = ""

    out_dir = args.out / spec.replace(":", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    turns_path = out_dir / "turns.jsonl"
    if turns_path.exists():
        turns_path.unlink()
    (out_dir / "buffer_fit.jsonl").write_text(
        "\n".join(json.dumps(t) for t in t_fit) + "\n", encoding="utf-8")
    (out_dir / "buffer_fresh.jsonl").write_text(
        "\n".join(json.dumps(t) for t in t_fresh) + "\n", encoding="utf-8")
    (out_dir / "buffer_fresh_uniform.jsonl").write_text(
        "\n".join(json.dumps(t) for t in t_fresh_uniform) + "\n", encoding="utf-8")
    track_cost = "runs/v2" in str(args.out)
    stopped = False

    for rnd in range(args.max_rounds):
        # Repair looks only at counterexamples on T_fit. T_fresh is never shown.
        # With param_fit, the teacher sees the PARAMS program and the residual,
        # not the numbers the fitter wrote back.
        error = carry if param_fit_on else ""
        shown = code
        best_raw, best_note = None, None
        best_wm, best_code, best_fit, best_fresh = None, None, -1.0, -1.0
        best_mism = ["no model yet"]
        best_fresh_res = {"compile_ok": False, "all_match": 0.0, "cert": False}
        best_uni = 0.0
        for attempt in range(args.max_repair + 1):
            if track_cost and (_cap_spent(ledger_path) >= TOTAL_COST_CAP or cost_usd >= getattr(args, "env_cap", ENV_COST_CAP)):
                print(f"[{spec}] STOP budget ledger={_cap_spent(ledger_path):.4f} this_env={cost_usd:.4f}", flush=True)
                stopped = True
                break
            if writer is None:
                raw, reasoning, usage, prompt_msgs = write_model(
                    env, t_fit, shown, error, settings, args.max_tokens,
                    cap=cap, mode=mode, strategy=strategy, rng=rng,
                    temperature=temperature, extra_instruction=extra_instruction,
                    teacher=getattr(args, "teacher", "v2"), effort=getattr(args, "effort", "low"),
                )
            else:
                raw, reasoning, usage, prompt_msgs = writer(
                    env, t_fit, shown, error, cap=cap, mode=mode, strategy=strategy, rng=rng,
                )
            n_llm += 1
            cost_usd += float(usage.get("cost_usd") or 0.0)
            scored, note = raw, None
            if param_fit_on:
                # Fit on the current T_fit only. T_fresh is never passed in.
                scored, costs = fit_params(raw, t_fit, gate_kind)
                note = _fit_note(costs)
                (out_dir / f"round{rnd}_attempt{attempt}_before_fit.py").write_text(
                    raw or "", encoding="utf-8")
                (out_dir / f"round{rnd}_attempt{attempt}_fitted.py").write_text(
                    scored or "", encoding="utf-8")
            before_fit = raw if param_fit_on else None
            cert_fit, cert_fresh, mism = 0.0, 0.0, []
            try:
                wm = compile_wm(scored)
            except Exception as exc:  # noqa: BLE001
                error = f"compile error: {exc}"
                mism = [error]
                shown = raw
                if note:
                    error = f"{error}\n{note}"
                (out_dir / f"round{rnd}_attempt{attempt}_bad.py").write_text(scored or "", encoding="utf-8")
                _append_jsonl(turns_path, _turn_row(
                    spec, rnd, attempt, prompt_msgs, reasoning, scored, 0.0, 0.0, 0.0,
                    mism, usage, tb, state_version, False,
                    code_before_fit=before_fit, fit_residual=note,
                ))
                continue
            cert_fit, mism, fit_res = certify(wm, t_fit, tol, gate_kind)
            cert_fresh, _fresh_mism, fresh_res = certify(wm, t_fresh, tol, gate_kind)
            cert_uni, _, _uni_res = certify(wm, t_fresh_uniform, tol, gate_kind)
            if cert_fit > best_fit:
                best_wm, best_code, best_fit, best_fresh, best_mism = wm, scored, cert_fit, cert_fresh, mism
                best_fresh_res = fresh_res
                best_uni = cert_uni
                best_raw = raw
                best_note = note
            shown = raw
            _append_jsonl(turns_path, _turn_row(
                spec, rnd, attempt, prompt_msgs, reasoning, scored, cert_fit, cert_fresh, cert_uni,
                mism, usage, tb, state_version,
                bool(fresh_res.get("cert") and not tb.get("cert")),
                code_before_fit=before_fit, fit_residual=note,
            ))
            if fit_res["cert"]:
                break
            error = "\n".join(mism)
            if note:
                error = f"{error}\n{note}" if error else note
        if stopped:
            break
        wm = best_wm
        scored_code = best_code
        if param_fit_on:
            code = best_raw
            carry = best_note or ""
        else:
            code = scored_code
        nm, fresh_nm, mism = best_fit, best_fresh, best_mism
        certified = (
            wm is not None
            and best_fresh_res.get("cert")
            and gate_certified({"compile_ok": True, "all_match": nm}, gate_kind)
            and not tb.get("cert")
        )
        if scored_code:
            (out_dir / f"round{rnd}_model.py").write_text(scored_code, encoding="utf-8")
        if param_fit_on and best_raw:
            (out_dir / f"round{rnd}_model_before_fit.py").write_text(best_raw, encoding="utf-8")

        # New transitions join T_fit only, so T_fresh stays a disjoint held-out set.
        ep_returns, surprises = [], 0
        if wm is None:
            extra_seeds = fit_seeds[args.init_episodes: args.init_episodes + args.episodes]
            if len(extra_seeds) < args.episodes:
                extra_seeds = [fit_seeds[i % len(fit_seeds)] for i in range(args.episodes)]
            t_fit += collect_seeded(env, rng, extra_seeds[: args.episodes], args.max_steps)
        else:
            for ep in range(args.episodes):
                if fit_only:
                    k = args.init_episodes + rnd * args.episodes + ep
                    s = env["reset"](seed=int(fit_seeds[k % len(fit_seeds)]))
                else:
                    s = env["reset"]()
                G, steps = 0.0, 0
                while steps < args.max_steps:
                    seq = plan_sequence(wm, s, env["actions"], rng, kind, args.horizon,
                                        dim=int(env.get("dim") or 1),
                                        scalar_action=bool(env.get("scalar_action")))
                    if not seq:
                        break
                    try:
                        t, g, surprise, s, done = execute(env, wm, s, seq, tol, gate_kind)
                    except Exception as exc:  # noqa: BLE001
                        surprise = f"execute failed: {type(exc).__name__}: {exc}"
                        surprises += 1
                        break
                    t_fit += t
                    G += g
                    steps += len(t)
                    if surprise:
                        surprises += 1
                        break
                    if done:
                        break
                ep_returns.append(G)
        rounds.append({
            "round": rnd, "certify_fit": round(float(nm), 4),
            "certify_fresh": round(float(fresh_nm), 4),
            "certify_next_match": round(float(fresh_nm), 4),
            "certified": certified,
            "n_fit": len(t_fit), "n_fresh": len(t_fresh),
            "parse/exec surprises": surprises,
            "episode_returns": ep_returns, "n_llm_calls": n_llm,
            "cost_usd": round(cost_usd, 6), "ts": time.time(),
        })
        (out_dir / "buffer_fit.jsonl").write_text(
            "\n".join(json.dumps(t) for t in t_fit) + "\n", encoding="utf-8")
        print(f"[{spec}] round {rnd}: cert_fit={nm:.3f} cert_fresh={fresh_nm:.3f} "
              f"certified={certified} fit={len(t_fit)} fresh={len(t_fresh)} "
              f"surprises={surprises} cost=${cost_usd:.4f}", flush=True)
        if fit_only:
            # T_fresh must not decide when to stop: stop once the model matches
            # T_fit and survived its own exploration episodes without a surprise.
            fit_ok = wm is not None and gate_certified({"compile_ok": True, "all_match": nm}, gate_kind)
            if fit_ok and surprises == 0:
                break
        # Later rounds keep calling the API and can drop a fit match that already
        # certified. Stop on the first nontrivial certify.
        elif certified:
            break

    ever_certified = any(bool(r.get("certified")) for r in rounds)
    summary = {
        "env": spec, "kind": kind, "split": env_split(spec),
        "serialize": mode, "select": strategy, "prompt_n": cap,
        "state_version": state_version, "temperature": temperature,
        "trivial_best_all_match": tb.get("all_match"),
        "trivial_certified": bool(tb.get("cert")),
        "fresh_strat_n": len(t_fresh), "fresh_uniform_n": len(t_fresh_uniform),
        "budget_stopped": stopped,
        "stop_on": stop_on,
        "param_fit": "on" if param_fit_on else "off",
        "rounds": rounds,
        "final_certify_fit": rounds[-1]["certify_fit"] if rounds else 0.0,
        "final_certify_fresh": rounds[-1]["certify_fresh"] if rounds else 0.0,
        "final_certify_next_match": rounds[-1]["certify_fresh"] if rounds else 0.0,
        "certified": ever_certified,
        "last_round_certified": bool(rounds[-1].get("certified")) if rounds else False,
        "final_buffer": len(t_fit), "n_fresh": len(t_fresh),
        "gate_version": "v3" if scales is not None else "v2",
        "teacher_version": getattr(args, "teacher", "v2"),
        "effort": getattr(args, "effort", None),
        "cost_usd": round(cost_usd, 6), "n_llm_calls": n_llm,
        "out_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if track_cost and cost_usd:
        _ledger_add(cost_usd, spec, ledger_path)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", required=True, help="e.g. minigrid:MiniGrid-Empty-5x5-v0 or atari:Pong")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-rounds", type=int, default=4)
    p.add_argument("--max-repair", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--episodes", type=int, default=3, help="plan+execute episodes per round")
    p.add_argument("--init-episodes", type=int, default=2, help="random exploration episodes")
    p.add_argument("--horizon", type=int, default=25)
    p.add_argument("--certify-at", type=float, default=1.0, help="full-history match threshold")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--prompt-n", type=int, default=32, help="transitions shown in the Markov prompt")
    p.add_argument("--serialize", choices=["full", "diff", "chain"], default="full")
    p.add_argument("--state", choices=["v1", "v2", "v3"], default="v2")
    p.add_argument("--gate", choices=["v2", "v3"], default="v2")
    p.add_argument("--teacher", choices=["v2", "v3"], default="v2",
                   help="v3: moderate thinking and a no-comment retry when the reply is empty or cut off")
    p.add_argument("--effort", choices=["low", "medium", "high"], default="low")
    p.add_argument("--param-fit", action="store_true", help="constants go in PARAMS and are fitted on T_fit")
    p.add_argument("--ledger", type=Path, default=None)
    p.add_argument("--env-cap", type=float, default=ENV_COST_CAP, help="per-run USD stop line (at most 0.50)")
    p.add_argument("--runs-per-env", type=int, default=1)
    p.add_argument("--run-offset", type=int, default=0,
                   help="first run_index. 1 skips the fit-seed shift already used by distill_r1")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--stop-on", choices=["fresh", "fit"], default="fresh",
                   help="fit: stop rule and exploration resets use fit seeds only; "
                        "required for proc: and game: envs, whose reset needs a seed")
    p.add_argument("--fresh-pool", type=int, default=300)
    p.add_argument("--fresh-k", type=int, default=60)
    p.add_argument("--select", choices=["uniform", "stratified", "all"], default="stratified")
    p.add_argument("--out", type=Path, default=REPO / "runs" / "schema_281")
    p.add_argument("--grounded-dir", type=Path, default=None,
                   help="use a trained neural grounder (obs -> learned state) instead of "
                        "the simulator's privileged state (MiniGrid only)")
    p.add_argument("--grounded-mode", choices=["pixel", "grid"], default="pixel",
                   help="grounder observation: raw pixels or the semantic grid")
    p.add_argument("--oracle-seed", type=int, default=0,
                   help="seed the timeline with N goal-reaching oracle episodes (MiniGrid+grounded)")
    args = p.parse_args()
    args.env_cap = min(float(args.env_cap), ENV_COST_CAP)
    n_runs = max(1, int(args.runs_per_env))
    offset = max(0, int(args.run_offset))
    base_out = args.out
    base_seed = int(args.seed)
    summaries = []
    for i in range(n_runs):
        idx = offset + i
        args.run_index = idx
        args.seed = base_seed + idx
        # A single run at offset 0 stays flat, matching distill_r1. Any other
        # index goes in run{idx}/ so it does not overwrite that run.
        args.out = base_out if n_runs == 1 and offset == 0 else base_out / f"run{idx}"
        summaries.append(run(args.env, args))
    print(json.dumps(summaries[-1])[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
