#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash code world models on REAL tasks (DMC / MiniGrid / Meta-World).

Explores the env, asks deepseek-flash to write `WorldModel.step(state, action)`, gates by
replay (next/reward match), then plans in the accepted code (CEM / shooting) and compares
return to random.

  python3.11 scripts/deepseek_code_wm_real.py --env dmc:cartpole_swingup --episodes 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from codewm_rl.config import load_teacher_settings  # noqa: E402
from codewm_rl.llm import chat  # noqa: E402
from codewm_rl.sandbox import extract_python  # noqa: E402
from codewm_rl.planners import bfs_goal, random_shooting, cem_mpc, _clamp  # noqa: E402

def unwrap_code(text: str) -> str:
    """Fenced block, including a truncated reply that never closed the fence."""
    code = extract_python(text)
    if "```" in code:
        code = re.sub(r"^```(?:python)?\s*", "", code, count=1, flags=re.IGNORECASE)
        code = re.sub(r"\s*```\s*$", "", code)
    return code.strip()


SYSTEM = ("You are CodeWM-RL-Constructor. Given a task spec and observed transitions, "
          "write an executable Python class `WorldModel` with `step(self, state, action)` "
          "returning `(next_state, reward, done)`. Use only `math`. `state` is a dict. "
          "Reproduce the spec exactly. Output one code block.")


def _named_obs(obs) -> dict:
    """dm_control observation dict -> float64 fields named after the observation key."""
    out = {}
    for name, value in obs.items():
        v = np.asarray(value, dtype=np.float64).reshape(-1)
        if v.size == 1:
            out[name] = float(v[0])
        else:
            out.update({f"{name}_{i}": float(x) for i, x in enumerate(v)})
    return out


# Meta-World v3 observation: current frame (18), previous frame (18), goal (3).
_MW_FRAME = ["hand_x", "hand_y", "hand_z", "gripper",
             "obj_x", "obj_y", "obj_z", "obj_qx", "obj_qy", "obj_qz", "obj_qw",
             "obj2_x", "obj2_y", "obj2_z", "obj2_qx", "obj2_qy", "obj2_qz", "obj2_qw"]
MW_NAMES = _MW_FRAME + [f"prev_{k}" for k in _MW_FRAME] + ["goal_x", "goal_y", "goal_z"]

# GIF-MCTS CWMB (arXiv:2405.15383). Gymnasium ids that load here.
# CliffWalking-v0 and Taxi-v3 are deprecated in gymnasium 1.3, so they are
# constructed from the still-present env classes. Pusher-v4 needs mujoco<3,
# CarRacing-v2 is pixels, and RTFM needs its own package: those three are not wrapped.
CWMB_ENVS = (
    "Acrobot-v1", "Ant-v4", "Blackjack-v1", "CartPole-v1", "CliffWalking-v0",
    "HalfCheetah-v4", "Hopper-v4", "Humanoid-v4", "HumanoidStandup-v4",
    "InvertedDoublePendulum-v4", "InvertedPendulum-v4", "MountainCar-v0",
    "MountainCarContinuous-v0", "Pendulum-v1", "Reacher-v4", "Swimmer-v4",
    "Taxi-v3", "Walker2d-v4",
)
CWMB_STOCHASTIC = frozenset({"Blackjack-v1"})


def _cwmb_env(name: str):
    if name == "CliffWalking-v0":
        from gymnasium.envs.toy_text.cliffwalking import CliffWalkingEnv
        return CliffWalkingEnv()
    if name == "Taxi-v3":
        from gymnasium.envs.toy_text.taxi import TaxiEnv
        return TaxiEnv()
    if name not in CWMB_ENVS:
        raise ValueError(name)
    import gymnasium as gym
    return gym.make(name)


def _cwmb_obs(obs) -> dict:
    if isinstance(obs, tuple):
        out = {}
        for i, value in enumerate(obs):
            if isinstance(value, (bool, np.bool_)):
                out[f"t{i}"] = int(value)
            elif isinstance(value, (int, np.integer)):
                out[f"t{i}"] = int(value)
            else:
                out[f"t{i}"] = float(value)
        return out
    arr = np.asarray(obs)
    if arr.shape == ():
        if np.issubdtype(arr.dtype, np.integer):
            return {"s": int(arr)}
        return {"s": float(arr)}
    flat = arr.reshape(-1)
    if np.issubdtype(arr.dtype, np.integer):
        return {f"o{i}": int(v) for i, v in enumerate(flat)}
    return {f"o{i}": float(v) for i, v in enumerate(flat)}


def _make_cwmb(name: str) -> dict:
    env = _cwmb_env(name)
    space = env.action_space
    discrete = hasattr(space, "n")
    probe = env.reset(seed=0)
    obs0 = probe[0] if isinstance(probe, tuple) else probe
    state0 = _cwmb_obs(obs0)
    state_kind = "disc" if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in state0.values()) else "cont"
    if discrete:
        actions, dim = int(space.n), None
        low = high = None
    else:
        actions = None
        dim = int(np.prod(space.shape))
        low = np.asarray(space.low, dtype=np.float64).reshape(-1)
        high = np.asarray(space.high, dtype=np.float64).reshape(-1)

    def reset(seed=None):
        if seed is None:
            raise ValueError("cwmb reset requires a seed")
        got = env.reset(seed=int(seed))
        obs = got[0] if isinstance(got, tuple) else got
        return _cwmb_obs(obs)

    def step(action):
        if discrete:
            act = int(action)
        else:
            act = np.clip(np.asarray(action, dtype=np.float32).reshape(space.shape), space.low, space.high)
        obs, reward, term, trunc, _info = env.step(act)
        return _cwmb_obs(obs), float(reward), bool(term or trunc)

    keys = ", ".join(sorted(state0))
    if discrete:
        action_text = f"a discrete integer in 0..{actions - 1}"
    else:
        action_text = f"a continuous vector in [{low.min():.3g}, {high.max():.3g}]^{dim}"
    stochastic = name in CWMB_STOCHASTIC
    spec = (
        f"CWMB {name} (Gymnasium). State keys: {keys}. Action is {action_text}. "
        + ("Transitions are stochastic. " if stochastic else "Transitions are deterministic given the seed. ")
        + "Reward and done are the environment's."
    )
    out = {
        "reset": reset, "step": step, "actions": actions, "dim": dim,
        "spec": spec, "state_version": "cwmb", "state_kind": state_kind,
        "stochastic": stochastic, "cwmb_name": name,
    }
    if not discrete:
        out["action_low"] = [float(x) for x in low]
        out["action_high"] = [float(x) for x in high]
        out["scalar_action"] = dim == 1
    return out


def make_env(spec, state="v1"):
    """state v1/v2 keep the original serialisation. v3 names DMC and Meta-World fields,
    keeps DMC float64, and turns off ALE sticky actions so transitions are deterministic."""
    if spec.startswith("dmc:") and state == "v3":
        from codewm_rl.envs.dmc_suite import DMCPixelEnv
        task = spec.split(":", 1)[1]
        e = DMCPixelEnv(task, size=(64, 64))
        if e._official is None:
            raise RuntimeError(f"{spec} state v3 needs official dm_control")

        def reset(seed=None):
            st = e.reset(seed=None if seed is None else int(seed))
            return _named_obs(st.info["time_step"].observation)

        def step(a):
            st = e.step(a)
            if "time_step" not in st.info:
                return {k: 0.0 for k in keys}, 0.0, True
            return _named_obs(st.info["time_step"].observation), float(st.reward), bool(st.done)

        keys = sorted(reset(seed=0))
        return {"reset": reset, "step": step, "actions": None, "dim": e.act_dim,
                "state_version": "v3",
                "spec": f"dm_control {task}. State fields are the dm_control observations "
                        f"(arrays split as name_i): {', '.join(keys)}. Continuous action in "
                        f"[-1,1]^{e.act_dim}, rescaled to the actuator range."}
    if spec.startswith("dmc:"):
        from codewm_rl.envs.dmc_suite import DMCPixelEnv
        e = DMCPixelEnv(spec.split(":", 1)[1], size=(64, 64))

        def reset(seed=None):
            st = e.reset(seed=None if seed is None else int(seed))
            return {f"p{i}": float(v) for i, v in enumerate(st.proprio)}

        def step(a):
            st = e.step(a)
            return {f"p{i}": float(v) for i, v in enumerate(st.proprio)}, float(st.reward), bool(st.done)
        return {"reset": reset, "step": step, "actions": None, "dim": e.act_dim,
                "spec": f"dm_control {spec.split(':',1)[1]} proprio state p0..p{e.proprio_dim-1}, "
                        f"continuous action in [-1,1]^{e.act_dim}."}
    if spec.startswith("minigrid:"):
        if state in ("v2", "v3"):
            from codewm_rl.env_adapter import make as adapt_make
            return adapt_make("minigrid", spec.split(":", 1)[1], state="v2")
        import gymnasium as gym
        import minigrid  # noqa: F401
        e = gym.make(spec.split(":", 1)[1])

        def reset(seed=None):
            if seed is None:
                seed = int(np.random.randint(1 << 30))
            e.reset(seed=int(seed))
            u = e.unwrapped
            return {"x": int(u.agent_pos[0]), "y": int(u.agent_pos[1]), "dir": int(u.agent_dir)}

        def step(a):
            o, r, term, trunc, info = e.step(int(a))
            u = e.unwrapped
            return ({"x": int(u.agent_pos[0]), "y": int(u.agent_pos[1]), "dir": int(u.agent_dir)},
                    float(r), bool(term or trunc))
        return {"reset": reset, "step": step, "actions": int(e.action_space.n),
                "spec": f"MiniGrid {spec.split(':',1)[1]}: gridworld, discrete actions "
                        f"0=left,1=right,2=forward (0..{int(e.action_space.n)-1}); reward on success."}
    if spec.startswith("metaworld:"):
        import gymnasium as gym
        import metaworld  # noqa: F401
        name = spec.split(":", 1)[1]
        e = gym.make("Meta-World/MT1", env_name=name)
        probe, _info = e.reset(seed=0)
        nobs = int(np.asarray(probe, dtype=np.float64).reshape(-1).size)
        dim = int(np.prod(e.action_space.shape))

        names = MW_NAMES if (state == "v3" and nobs == len(MW_NAMES)) else None

        def _obs(o):
            v = np.asarray(o, dtype=np.float64).reshape(-1)
            if names is not None:
                return {names[i]: float(v[i]) for i in range(v.size)}
            return {f"p{i}": float(v[i]) for i in range(v.size)}

        def reset(seed=None):
            # The Gymnasium seed argument is ignored; seed() plus seeded_rand_vec is what sticks.
            u = e.unwrapped
            if seed is None:
                u.seeded_rand_vec = False
                o, _info = e.reset()
            else:
                u.seeded_rand_vec = True
                u.seed(int(seed))
                o, _info = e.reset()
            return _obs(o)

        def step(a):
            o, r, term, trunc, _info = e.step(np.asarray(a, dtype=np.float32).reshape(dim))
            return _obs(o), float(r), bool(term or trunc)

        if names is not None:
            return {"reset": reset, "step": step, "actions": None, "dim": dim, "state_version": "v3",
                    "spec": f"Meta-World {name}: Sawyer arm manipulation. State fields: hand position, "
                            f"gripper opening, object position and quaternion (xyzw), a second object "
                            f"slot (zero if unused), the same 18 fields of the previous step with prefix "
                            f"prev_, and the goal: {', '.join(names)}. Continuous action in [-1,1]^{dim} "
                            f"(hand dx, dy, dz, gripper). Reward is the environment reward."}
        return {"reset": reset, "step": step, "actions": None, "dim": dim,
                "spec": f"Meta-World {name}: Sawyer arm manipulation. STATE is the {nobs}-d "
                        f"observation vector as keys p0..p{nobs - 1}. Continuous action in "
                        f"[-1,1]^{dim}. Reward is the environment reward."}
    if spec.startswith("atari:"):
        import gymnasium as gym, ale_py
        gym.register_envs(ale_py)
        game = spec.split(":", 1)[1]
        sticky = {"repeat_action_probability": 0.0} if state == "v3" else {}
        e = gym.make(f"ALE/{game}-v5", frameskip=4, **sticky)
        def reset(seed=None):
            if seed is None:
                seed = int(np.random.randint(1 << 30))
            o, _ = e.reset(seed=int(seed))
            return {f"r{i}": int(v) for i, v in enumerate(e.unwrapped.ale.getRAM())}
        def step(a):
            o, r, term, trunc, _ = e.step(int(a))
            return ({f"r{i}": int(v) for i, v in enumerate(e.unwrapped.ale.getRAM())}, float(r), bool(term or trunc))
        return {"reset": reset, "step": step, "actions": int(e.action_space.n),
                "spec": f"Atari {game}: discrete actions 0..{int(e.action_space.n)-1}; state = 128 RAM bytes r0..r127; maximize score."}
    if spec.startswith("crafter:"):
        import crafter
        box = {"e": crafter.Env()}
        def state():
            p = box["e"]._player
            d = {f"inv_{k}": float(v) for k, v in dict(p.inventory).items()}
            d["health"] = float(p.health)
            return d
        def reset(seed=None):
            if seed is not None:
                box["e"] = crafter.Env(seed=int(seed))
            box["e"].reset()
            return state()
        def step(a):
            _o, r, done, _ = box["e"].step(int(a))
            return state(), float(r), bool(done)
        return {"reset": reset, "step": step, "actions": int(e.action_space.n),
                "spec": f"Crafter: discrete actions 0..{int(e.action_space.n)-1}; state = player stats + inventory counts; sparse achievements."}
    if spec.startswith("game:"):
        # Anonymous spec: no equation, no constant, no real game name.
        # The reference program in GAMES is not copied onto this env.
        from codewm_rl.constructor_task import all_envs
        name = spec.split(":", 1)[1]
        games = all_envs()
        if name not in games:
            raise ValueError(spec)
        g = games[name]
        continuous = g["actions"] is None
        box = {"s": None}

        def reset(seed=None):
            if seed is None:
                raise ValueError("game reset requires a seed")
            state = dict(g["init"](np.random.default_rng(int(seed))))
            box["s"] = state
            return dict(state)

        def step(a):
            if continuous:
                if isinstance(a, (list, tuple, np.ndarray)):
                    act = float(np.ravel(a)[0])
                else:
                    act = float(a)
            else:
                act = int(a)
            ns, r, done = g["step"](dict(box["s"]), act)
            box["s"] = dict(ns)
            return dict(ns), float(r), bool(done)

        keys = sorted(reset(seed=0))
        out = {
            "reset": reset, "step": step, "actions": g["actions"],
            "spec": _anonymous_game_spec(g["actions"], keys),
            "state_version": "v2",
        }
        if continuous:
            out["dim"] = 1
            out["scalar_action"] = True
        return out
    if spec.startswith("proc:"):
        # Same loop, gate, and anonymous spec as game:. The record lives under
        # data/v2/proc_dyn and is not a 16-game reference program.
        from codewm_rl.proc_dyn import make_proc_env
        return make_proc_env(spec)
    if spec.startswith("cwmb:"):
        return _make_cwmb(spec.split(":", 1)[1])
    raise ValueError(spec)


def _anonymous_game_spec(actions, keys) -> str:
    """One template for every 16-game env. The name is always ``game``."""
    key_text = ", ".join(keys)
    if actions is None:
        action = "a continuous scalar in [-1, 1]"
    else:
        action = f"a discrete integer in 0..{int(actions) - 1}"
    return (
        "Deterministic environment named game. "
        f"State keys: {key_text}. "
        f"Action is {action}. "
        "Reward and done must be inferred from the transitions."
    )


def collect(env, n, rng):
    s = env["reset"]()
    trans = []
    for _ in range(n):
        a = (int(rng.integers(0, env["actions"])) if env["actions"]
             else np.clip(rng.uniform(-1, 1, size=env["dim"]).astype(np.float32), -1, 1))
        ns, r, done = env["step"](a)
        aa = int(a) if env["actions"] else [float(x) for x in a]
        trans.append({"s": s, "a": aa, "next": ns, "r": r, "done": done})
        s = ns if not done else env["reset"]()
    return trans


class _PlanTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _PlanTimeout()


def _call_with_timeout(fn, seconds):
    old = signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


def gate(code, trans):
    try:
        ns: dict = {}
        exec(extract_python(code), ns)
        wm = ns["WorldModel"]()
    except Exception as exc:
        return None, {"compile_ok": False, "error": str(exc)[:120]}
    # Primary gate is 1e-4; 1e-3 is reported alongside and does not change acceptance.
    tols = (1e-4, 1e-3)
    hit = {tol: [0, 0] for tol in tols}
    for t in trans:
        try:
            ns2, r, done = wm.step(dict(t["s"]), t["a"])
            for tol in tols:
                if all(abs(float(ns2[k]) - float(t["next"][k])) <= tol for k in t["next"]):
                    hit[tol][0] += 1
                if abs(float(r) - float(t["r"])) <= tol:
                    hit[tol][1] += 1
        except Exception:
            pass
    n = max(1, len(trans))
    return wm, {
        "compile_ok": True,
        "next_match": hit[1e-4][0] / n,
        "reward_match": hit[1e-4][1] / n,
        "next_match_1e3": hit[1e-3][0] / n,
        "reward_match_1e3": hit[1e-3][1] / n,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", default="dmc:cartpole_swingup")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--collect", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--out", type=Path, default=REPO / "runs" / "deepseek_code_wm_real")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    settings = load_teacher_settings("value")
    env = make_env(args.env)
    rng = np.random.default_rng(0)

    tr = collect(env, args.collect, rng)
    prompt = (f"SPEC: {env['spec']}\nACTIONS: {env['actions']}\n"
              f"STATE KEYS: {sorted(tr[0]['s'].keys())}\n"
              f"TRANSITIONS: {json.dumps([{'s': t['s'], 'a': t['a'], 'next': t['next'], 'r': t['r']} for t in tr])}")
    resp = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                settings=settings, temperature=0.0, max_tokens=args.max_tokens)
    code = unwrap_code(resp.choices[0].message.content or "")
    wm, info = gate(code, tr)
    # Repair loop: feed the compile error back and ask only for a syntax fix.
    for _repair in range(3):
        if info.get("compile_ok"):
            break
        raw2 = chat(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content":
              f"The following WorldModel failed to compile. Fix the Python error and return the "
              f"FULL corrected code in one ```python``` block. Error: {info.get('error')}\n\n"
              f"```python\n{code}\n```"}],
            settings=settings, temperature=0.0, max_tokens=max(args.max_tokens, 4096))
        code = unwrap_code(raw2.choices[0].message.content or "")
        wm, info = gate(code, tr)

    def cem_md(s, r, H=12, N=48, iters=4):
        dim = env["dim"]; mu = np.zeros((H, dim)); sig = np.ones((H, dim))
        best = mu.copy()
        for _ in range(iters):
            pop = np.clip(r.normal(mu, sig, size=(N, H, dim)), -1, 1)
            R = []
            for seq in pop:
                st = dict(s); g = 0.0
                for a in seq:
                    ns2, rr, done = wm.step(dict(st), [float(x) for x in a]); g += float(rr); st = ns2
                    if done: break
                R.append(g)
            R = np.array(R); k = max(1, int(0.1 * N)); idx = np.argsort(R)[-k:]
            mu = pop[idx].mean(0); sig = pop[idx].std(0) + 1e-3; best = pop[idx[-1]]
        return [float(x) for x in best[0]]

    def plan(s, r):
        fallback = (int(r.integers(0, env["actions"])) if env["actions"] else [0.0] * env["dim"])

        def _inner():
            if env["actions"]:
                a = bfs_goal(wm, s, env["actions"])
                return a if a is not None else random_shooting(wm, s, env["actions"], r)
            return cem_md(s, r)

        try:
            # Bound a runaway generated model (infinite loop / huge BFS).
            return _call_with_timeout(_inner, 4.0)
        except Exception:
            return fallback

    pr, rr = [], []
    for ep in range(args.episodes):
        s = env["reset"](); G = 0.0
        for _ in range(args.max_steps):
            a = plan(s, rng) if wm is not None else (int(rng.integers(0, env["actions"])) if env["actions"] else np.clip(rng.uniform(-1, 1, size=env["dim"]), -1, 1))
            a = _clamp(a, env["actions"]) if env["actions"] else np.clip(np.asarray(a, dtype=np.float32), -1, 1)
            s2, r, done = env["step"](a); G += r; s = s2
            if done:
                break
        pr.append(G)
        s = env["reset"](); G = 0.0
        for _ in range(args.max_steps):
            a = int(rng.integers(0, env["actions"])) if env["actions"] else np.clip(rng.uniform(-1, 1, size=env["dim"]), -1, 1)
            s2, r, done = env["step"](a); G += r; s = s2
            if done:
                break
        rr.append(G)
    res = {"env": args.env, "compile_ok": info.get("compile_ok"), "next_match": info.get("next_match"),
           "reward_match": info.get("reward_match"),
           "next_match_1e3": info.get("next_match_1e3"), "reward_match_1e3": info.get("reward_match_1e3"),
           "plan_return": round(float(np.mean(pr)), 2),
           "random_return": round(float(np.mean(rr)), 2),
           "error": info.get("error"),
           "max_tokens": args.max_tokens,
           "code_head": code[:300]}
    fp = args.out / "summary.json"
    allres = json.loads(fp.read_text()) if fp.exists() else {}
    allres[args.env] = res
    fp.write_text(json.dumps(allres, indent=2) + "\n")
    print(json.dumps(res)[:500], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
