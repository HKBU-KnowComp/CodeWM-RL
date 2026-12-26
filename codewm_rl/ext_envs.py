"""External zero-shot transfer environments (AutumnBench, MinAtar, PDDLGym).

Wraps three unmodified external simulators into CodeWM-RL's standard symbolic
state-dict interface (`reset`, `step`, `actions`, `spec`, `family`, `seeded`):
  - AutumnBench (BasisResearch/Autumn.cpp C++ interpreter + Zenodo public .sexp):
      autumn:7WWW9  (magnetic attraction/repulsion puzzle)
      autumn:QFSVC  (grid coin collector)
  - MinAtar (kenjyoung/MinAtar, sticky_action_prob=0.0, difficulty_ramping=False):
      minatar:breakout
      minatar:space_invaders
  - PDDLGym (tomsilver/pddlgym, unmodified PDDLEnv on official PDDL domains):
      pddl:hanoi    (3-disk Tower of Hanoi, problem 0)
      pddl:blocks   (4-block Blocksworld, problem 0)

All 6 environments are 100% deterministic and Markovian in their exposed state
dicts and require zero modifications to trained model weights.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXT_ROOT = Path(os.environ.get("CODEWM_RL_EXT_BENCH", str(REPO / "runs" / "ext_bench")))

EXT6_ENVS: list[str] = [
    "autumn:7WWW9",
    "autumn:QFSVC",
    "minatar:breakout",
    "minatar:space_invaders",
    "pddl:hanoi",
    "pddl:blocks",
]


def _ensure_py311_ext_path() -> None:
    p = str(EXT_ROOT / "py311")
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


class _DummyStub:
    """Fallback stub for optional rendering packages unused in headless stepping."""

    def __getattr__(self, _name: str) -> "_DummyStub":
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> "_DummyStub":
        return self


def _import_pddlgym():
    _ensure_py311_ext_path()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import gymnasium as gym

        sys.modules.setdefault("gym", gym)
        sys.modules.setdefault("gym.envs", gym.envs)
        sys.modules.setdefault("gym.envs.registration", gym.envs.registration)
        sys.modules.setdefault("gym.spaces", gym.spaces)
        for mod_name in (
            "imageio",
            "matplotlib",
            "matplotlib.pyplot",
            "matplotlib.patches",
            "matplotlib.offsetbox",
            "PIL",
            "PIL.Image",
            "skimage",
            "skimage.transform",
        ):
            try:
                __import__(mod_name)
            except Exception:
                stub_mod = types.ModuleType(mod_name)
                stub_mod.__getattr__ = lambda _n, _s=_DummyStub(): _s  # type: ignore[attr-defined]
                sys.modules[mod_name] = stub_mod
        import pddlgym
        from pddlgym.core import PDDLEnv

        return pddlgym, PDDLEnv


# ---------------------------------------------------------------------------
# AutumnBench (via persistent python3.12 Autumn.cpp worker)
# ---------------------------------------------------------------------------

class _AutumnClient:
    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None

    def _start(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        worker = str(REPO / "codewm_rl" / "_autumn_worker.py")
        py312 = os.environ.get("AUTUMN_PYTHON", "/usr/bin/python3.12")
        env = dict(os.environ)
        pkg_path = str(EXT_ROOT / "autumn" / "pkg")
        env["PYTHONPATH"] = pkg_path + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._proc = subprocess.Popen(
            [py312, worker],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        return self._proc

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._start()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Autumn.cpp worker terminated unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Autumn.cpp worker error: {resp}")
        return resp["render"]

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
        self._proc = None


_SHARED_AUTUMN: _AutumnClient | None = None
_AUTUMN_SLOT_SEQ = 0


def _get_autumn_client() -> tuple[_AutumnClient, str]:
    global _SHARED_AUTUMN, _AUTUMN_SLOT_SEQ
    if _SHARED_AUTUMN is None:
        _SHARED_AUTUMN = _AutumnClient()
        atexit.register(_SHARED_AUTUMN.close)
    _AUTUMN_SLOT_SEQ += 1
    return _SHARED_AUTUMN, str(_AUTUMN_SLOT_SEQ)


def _autumn_paths(name: str) -> tuple[str, str, str]:
    base = EXT_ROOT / "autumn"
    prog = base / "data" / "autumnbench_public" / "programs" / f"{name}.sexp"
    stdlib = base / "stdlib.sexp"
    prompt = base / "data" / "autumnbench_public" / "prompts" / f"{name}_planning.json"
    if not prog.exists() or not stdlib.exists():
        raise FileNotFoundError(
            f"AutumnBench assets missing under {base} (set CODEWM_RL_EXT_BENCH if stored elsewhere)"
        )
    return str(prog), str(stdlib), str(prompt)


def _make_autumn_7www9() -> dict[str, Any]:
    prog, stdlib, _ = _autumn_paths("7WWW9")
    client, slot = _get_autumn_client()
    actions = ["noop", "left", "right", "up", "down"]
    # Official 7WWW9_planning.json goal: fixedMagnet at (7,7)-(7,8), mobileMagnet at (6,8)-(6,9).
    goal_mx, goal_my = 6, 8

    def _to_state(render: dict[str, Any]) -> dict[str, Any]:
        objs = render["objects"]
        fx, fy = min((p[0], p[1]) for p in objs["fixedMagnet"])
        mx, my = min((p[0], p[1]) for p in objs["mobileMagnet"])
        return {
            "fixed_x": int(fx),
            "fixed_y": int(fy),
            "mobile_x": int(mx),
            "mobile_y": int(my),
        }

    def reset(seed: int | None = None) -> dict[str, Any]:
        s = 0 if seed is None else int(seed)
        render = client.call({"cmd": "load", "slot": slot, "program": prog, "stdlib": stdlib, "seed": 0})
        st = _to_state(render)
        if s > 0:
            rng = np.random.default_rng(s + 17001)
            n_warm = 4 + (s % 9)
            for _ in range(n_warm):
                act = actions[int(rng.integers(1, 5))]
                r2 = client.call({"cmd": "step", "slot": slot, "action": act})
                st = _to_state(r2)
            # Ensure initial state is not already at the goal.
            if st["mobile_x"] == goal_mx and st["mobile_y"] == goal_my:
                r2 = client.call({"cmd": "step", "slot": slot, "action": "left"})
                st = _to_state(r2)
                if st["mobile_x"] == goal_mx and st["mobile_y"] == goal_my:
                    r2 = client.call({"cmd": "step", "slot": slot, "action": "up"})
                    st = _to_state(r2)
        return st

    def step(a: int) -> tuple[dict[str, Any], float, bool]:
        act = actions[int(a)]
        render = client.call({"cmd": "step", "slot": slot, "action": act})
        st = _to_state(render)
        done = st["mobile_x"] == goal_mx and st["mobile_y"] == goal_my
        return st, (1.0 if done else 0.0), bool(done)

    return {
        "reset": reset,
        "step": step,
        "actions": len(actions),
        "spec": (
            "AutumnBench-7WWW9 (Magnets): 16x16 grid (x,y in 0..15) with two vertical 2-cell magnets: "
            "fixedMagnet occupying (fixed_x, fixed_y) [pos pole] and (fixed_x, fixed_y+1) [neg pole], "
            "and mobileMagnet occupying (mobile_x, mobile_y) [pos pole] and (mobile_x, mobile_y+1) [neg pole]. "
            "Actions: 0=noop, 1=left, 2=right, 3=up, 4=down (moves mobileMagnet by 1 cell if in bounds and not colliding). "
            "Like poles adjacent (distance 1) repel (revert move); opposite poles at Manhattan offset 2 along x or y "
            "attract mobileMagnet by 1 step toward fixedMagnet. Goal: reach mobileMagnet at (6, 8) (reward 1.0, done=True)."
        ),
        "family": "autumn",
        "seeded": True,
    }


def _make_autumn_qfsvc() -> dict[str, Any]:
    prog, stdlib, _ = _autumn_paths("QFSVC")
    client, slot = _get_autumn_client()
    actions = ["noop", "left", "right", "up", "down"]
    state_box = {"n_coins": 10}

    def _to_state(render: dict[str, Any]) -> dict[str, Any]:
        objs = render["objects"]
        ax, ay = objs["agent"][0][0], objs["agent"][0][1]
        coins = sorted([int(p[0]), int(p[1])] for p in objs.get("coins", []))
        return {"ax": int(ax), "ay": int(ay), "coins": coins}

    def reset(seed: int | None = None) -> dict[str, Any]:
        s = 0 if seed is None else int(seed)
        render = client.call({"cmd": "load", "slot": slot, "program": prog, "stdlib": stdlib, "seed": 0})
        st = _to_state(render)
        if s > 0:
            rng = np.random.default_rng(s + 17002)
            # Random valid horizontal/downward moves keeping agent below coin rows (y >= 6) so all 10 coins remain.
            n_warm = 3 + (s % 8)
            for _ in range(n_warm):
                cand = ["left", "right", "down"]
                if st["ay"] > 7:
                    cand.append("up")
                act = cand[int(rng.integers(0, len(cand)))]
                st = _to_state(client.call({"cmd": "step", "slot": slot, "action": act}))
        state_box["n_coins"] = len(st["coins"])
        return st

    def step(a: int) -> tuple[dict[str, Any], float, bool]:
        act = actions[int(a)]
        st = _to_state(client.call({"cmd": "step", "slot": slot, "action": act}))
        collected = max(0, state_box["n_coins"] - len(st["coins"]))
        state_box["n_coins"] = len(st["coins"])
        done = len(st["coins"]) == 0
        return st, float(collected), bool(done)

    return {
        "reset": reset,
        "step": step,
        "actions": len(actions),
        "spec": (
            "AutumnBench-QFSVC (Coin Collector): 16x16 grid (x,y in 0..15). "
            "Agent at (ax, ay) moves with actions 0=noop, 1=left, 2=right, 3=up, 4=down (clamped to 0..15). "
            "`coins` is a sorted list of remaining [x, y] coin coordinates. "
            "Stepping onto a coin removes it on the following step (intersects prev agent and prev coins) and gives +1.0 reward; "
            "episode terminates (done=True) when all coins are collected."
        ),
        "family": "autumn",
        "seeded": True,
    }


# ---------------------------------------------------------------------------
# MinAtar (unmodified kenjyoung/MinAtar, deterministic mode)
# ---------------------------------------------------------------------------

def _make_minatar_breakout() -> dict[str, Any]:
    _ensure_py311_ext_path()
    import minatar

    env = minatar.Environment("breakout", sticky_action_prob=0.0, difficulty_ramping=False)
    min_acts = env.minimal_action_set()  # [0='n', 1='l', 3='r']

    def _state() -> dict[str, Any]:
        e = env.env
        bricks = [
            "".join("1" if e.brick_map[y, x] else "0" for x in range(10))
            for y in range(1, 4)
        ]
        return {
            "pos": int(e.pos),
            "ball_x": int(e.ball_x),
            "ball_y": int(e.ball_y),
            "ball_dir": int(e.ball_dir),
            "strike": int(bool(e.strike)),
            "bricks": bricks,
        }

    def reset(seed: int | None = None) -> dict[str, Any]:
        s = 0 if seed is None else int(seed)
        env.seed(s)
        env.reset()
        if s > 0:
            rng = np.random.default_rng(s + 27001)
            for _ in range(1 + (s % 3)):
                _, d = env.act(min_acts[int(rng.integers(0, len(min_acts)))])
                if d:
                    env.seed(s)
                    env.reset()
                    break
        return _state()

    def step(a: int) -> tuple[dict[str, Any], float, bool]:
        r, d = env.act(min_acts[int(a)])
        return _state(), float(r), bool(d)

    return {
        "reset": reset,
        "step": step,
        "actions": len(min_acts),
        "spec": (
            "MinAtar/breakout: 10x10 deterministic arcade Breakout (x,y in 0..9). "
            "Actions: 0=noop, 1=left, 2=right (paddle pos in 0..9 on bottom row y=9). "
            "Ball at (ball_x, ball_y) moves diagonally by ball_dir (0=(-1,-1), 1=(+1,-1), 2=(+1,+1), 3=(-1,+1)). "
            "bricks is 3 strings of length 10 for rows y=1,2,3 ('1'=brick, '0'=empty); strike (0/1) prevents double-breaking on consecutive steps. "
            "Hitting a brick gives +1.0 reward; missing the paddle at y=9 ends the episode (done=True)."
        ),
        "family": "minatar",
        "seeded": True,
    }


def _make_minatar_space_invaders() -> dict[str, Any]:
    _ensure_py311_ext_path()
    import minatar

    env = minatar.Environment("space_invaders", sticky_action_prob=0.0, difficulty_ramping=False)
    min_acts = env.minimal_action_set()  # [0='n', 1='l', 3='r', 5='f']

    def _state() -> dict[str, Any]:
        e = env.env
        aliens = [
            "".join("A" if e.alien_map[y, x] else "." for x in range(10))
            for y in range(10)
        ]
        fb = [[int(y), int(x)] for y, x in zip(*np.nonzero(e.f_bullet_map))]
        eb = [[int(y), int(x)] for y, x in zip(*np.nonzero(e.e_bullet_map))]
        return {
            "pos": int(e.pos),
            "shot_timer": int(e.shot_timer),
            "alien_dir": int(e.alien_dir),
            "alien_move_timer": int(e.alien_move_timer),
            "alien_shot_timer": int(e.alien_shot_timer),
            "aliens": aliens,
            "f_bullets": fb,
            "e_bullets": eb,
        }

    def reset(seed: int | None = None) -> dict[str, Any]:
        s = 0 if seed is None else int(seed)
        env.seed(s)
        env.reset()
        if s > 0:
            rng = np.random.default_rng(s + 27002)
            # Non-firing warmup moves so cannon position and timers vary without scoring.
            for _ in range(1 + (s % 6)):
                _, d = env.act(min_acts[int(rng.integers(0, 3))])
                if d:
                    env.seed(s)
                    env.reset()
                    break
        return _state()

    def step(a: int) -> tuple[dict[str, Any], float, bool]:
        r, d = env.act(min_acts[int(a)])
        return _state(), float(r), bool(d)

    return {
        "reset": reset,
        "step": step,
        "actions": len(min_acts),
        "spec": (
            "MinAtar/space_invaders: 10x10 deterministic Space Invaders (x,y in 0..9). "
            "Actions: 0=noop, 1=left, 2=right, 3=fire (cannon at (pos, 9); fire spawns friendly bullet when shot_timer==0, cooldown 5). "
            "aliens is 10 rows of 10 chars ('A'=alien, '.'=empty) shifting horizontally by alien_dir (-1/+1) when alien_move_timer==0 "
            "(reversing and dropping 1 row at edges). Nearest alien fires an enemy bullet when alien_shot_timer==0 (interval 10). "
            "f_bullets move up (-1 in y), e_bullets move down (+1 in y). Destroying an alien gives +1.0; being hit or invaded sets done=True."
        ),
        "family": "minatar",
        "seeded": True,
    }


# ---------------------------------------------------------------------------
# PDDLGym (unmodified tomsilver/pddlgym PDDLEnv)
# ---------------------------------------------------------------------------

def _make_pddl_hanoi() -> dict[str, Any]:
    pddlgym, PDDLEnv = _import_pddlgym()
    pddl_dir = os.path.join(os.path.dirname(pddlgym.__file__), "pddl")
    env = PDDLEnv(
        os.path.join(pddl_dir, "hanoi.pddl"),
        os.path.join(pddl_dir, "hanoi"),
        operators_as_actions=False,
        dynamic_action_space=False,
    )
    env.fix_problem_index(0)
    obs0, _ = env.reset()
    all_lits = sorted(list(env.action_space.all_ground_literals(obs0, valid_only=False)), key=str)
    # Keep all 15 ground disk-move actions move(d, target) for d in {d1, d2, d3}; model must learn preconditions + size rules.
    disks = {"d1", "d2", "d3"}
    action_lits = [lit for lit in all_lits if lit.variables[0].name in disks]
    action_names = [f"move({lit.variables[0].name},{lit.variables[1].name})" for lit in action_lits]

    def _to_state(obs: Any) -> dict[str, Any]:
        on_map: dict[str, str] = {}
        clear_list: list[str] = []
        for lit in obs.literals:
            pname = lit.predicate.name
            if pname == "on":
                on_map[lit.variables[0].name] = lit.variables[1].name
            elif pname == "clear":
                clear_list.append(lit.variables[0].name)
        return {
            "on": {k: on_map[k] for k in ("d1", "d2", "d3")},
            "clear": sorted(clear_list),
        }

    def reset(seed: int | None = None) -> dict[str, Any]:
        s = 0 if seed is None else int(seed)
        obs, _ = env.reset()
        if s > 0:
            rng = np.random.default_rng(s + 37001)
            n_warm = 5 + (s % 15)
            for _ in range(n_warm):
                prev_obs = obs
                cur = _to_state(obs)
                order = rng.permutation(len(action_lits))
                for idx in order:
                    obs2, _, done2, _, _ = env.step(action_lits[int(idx)])
                    if done2:
                        env.set_state(prev_obs)
                        continue
                    if _to_state(obs2) != cur:
                        obs = obs2
                        break
        return _to_state(obs)

    def step(a: int) -> tuple[dict[str, Any], float, bool]:
        obs, r, done, _, _ = env.step(action_lits[int(a)])
        return _to_state(obs), float(r), bool(done)

    act_desc = ", ".join(f"{i}={n}" for i, n in enumerate(action_names))
    return {
        "reset": reset,
        "step": step,
        "actions": len(action_lits),
        "spec": (
            "PDDLGym/hanoi (3-disk Tower of Hanoi): disks d1 < d2 < d3 on pegs peg1, peg2, peg3. "
            "State has `on` dict mapping each disk to what it rests on, and sorted `clear` list of objects with nothing on top. "
            f"Actions ({len(action_lits)}): {act_desc}. "
            "A move(disc, dst) succeeds only if disc and dst are both clear and disc is smaller than dst (pegs are larger than all disks); "
            "otherwise state is unchanged. Goal: d3 on peg3, d2 on d3, d1 on d2 (reward 1.0, done=True)."
        ),
        "family": "pddl",
        "seeded": True,
    }


def _make_pddl_blocks() -> dict[str, Any]:
    pddlgym, PDDLEnv = _import_pddlgym()
    pddl_dir = os.path.join(os.path.dirname(pddlgym.__file__), "pddl")
    env = PDDLEnv(
        os.path.join(pddl_dir, "blocks.pddl"),
        os.path.join(pddl_dir, "blocks"),
        operators_as_actions=False,
        dynamic_action_space=False,
    )
    env.fix_problem_index(0)
    obs0, _ = env.reset()
    action_lits = sorted(list(env.action_space.all_ground_literals(obs0, valid_only=False)), key=str)
    action_names = [
        f"{lit.predicate.name}({','.join(v.name for v in lit.variables)})"
        for lit in action_lits
    ]

    def _to_state(obs: Any) -> dict[str, Any]:
        on_pairs: list[list[str]] = []
        ontable: list[str] = []
        clear_list: list[str] = []
        holding: str | None = None
        for lit in obs.literals:
            pname = lit.predicate.name
            if pname == "on":
                on_pairs.append([lit.variables[0].name, lit.variables[1].name])
            elif pname == "ontable":
                ontable.append(lit.variables[0].name)
            elif pname == "clear":
                clear_list.append(lit.variables[0].name)
            elif pname == "holding":
                holding = lit.variables[0].name
        return {
            "on": sorted(on_pairs),
            "ontable": sorted(ontable),
            "clear": sorted(clear_list),
            "holding": holding,
        }

    def reset(seed: int | None = None) -> dict[str, Any]:
        s = 0 if seed is None else int(seed)
        obs, _ = env.reset()
        if s > 0:
            rng = np.random.default_rng(s + 37002)
            n_warm = 4 + (s % 12)
            for _ in range(n_warm):
                prev_obs = obs
                cur = _to_state(obs)
                order = rng.permutation(len(action_lits))
                for idx in order:
                    obs2, _, done2, _, _ = env.step(action_lits[int(idx)])
                    if done2:
                        env.set_state(prev_obs)
                        continue
                    if _to_state(obs2) != cur:
                        obs = obs2
                        break
        return _to_state(obs)

    def step(a: int) -> tuple[dict[str, Any], float, bool]:
        obs, r, done, _, _ = env.step(action_lits[int(a)])
        return _to_state(obs), float(r), bool(done)

    act_desc = ", ".join(f"{i}={n}" for i, n in enumerate(action_names))
    return {
        "reset": reset,
        "step": step,
        "actions": len(action_lits),
        "spec": (
            "PDDLGym/blocks (4-block Blocksworld): blocks a, b, c, d and one robot hand. "
            "State has sorted `on` ([top, bottom] pairs), sorted `ontable`, sorted `clear`, and `holding` (block name or None). "
            f"Actions ({len(action_lits)}): {act_desc}. "
            "pickup(x) picks clear block x from table when hand is empty; putdown(x) places held x on table; "
            "unstack(x) lifts clear block x off another block when hand is empty; stack(x,y) places held x onto clear y. "
            "Illegal actions leave state unchanged. Goal: d on c, c on b, b on a (reward 1.0, done=True)."
        ),
        "family": "pddl",
        "seeded": True,
    }


def make_ext_env(spec: str) -> dict[str, Any]:
    if spec == "autumn:7WWW9":
        return _make_autumn_7www9()
    if spec == "autumn:QFSVC":
        return _make_autumn_qfsvc()
    if spec == "minatar:breakout":
        return _make_minatar_breakout()
    if spec == "minatar:space_invaders":
        return _make_minatar_space_invaders()
    if spec == "pddl:hanoi":
        return _make_pddl_hanoi()
    if spec == "pddl:blocks":
        return _make_pddl_blocks()
    raise ValueError(f"Unknown external env spec: {spec!r}")
