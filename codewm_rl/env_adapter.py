"""Unified env adapter for all families: dmc | minigrid | metaworld | atari | crafter.

Returns a dict with reset(), step(), actions (int #discrete or None for continuous),
dim (continuous action dim), spec (text), family. State is always a JSON-serializable dict.

  from codewm_rl.env_adapter import make
  env = make("atari", "Pong"); s = env["reset"](); s2, r, done = env["step"](0)
"""

from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

# Cells the agent is not drawn into. Doors keep lock/open in the character.
_GRID_CHAR = {
    "wall": "#",
    "lava": "L",
    "goal": "G",
    "key": "K",
    "ball": "B",
    "box": "O",
}
_OBJECT_TYPES = ("door", "key", "ball", "box")


def minigrid_state(env, version="v2"):
    """v1 is the degenerate {x, y, dir}. v2 adds the grid, objects, mission, and step."""
    u = env.unwrapped
    base = {"x": int(u.agent_pos[0]), "y": int(u.agent_pos[1]), "dir": int(u.agent_dir)}
    if version == "v1":
        return base
    if version != "v2":
        raise ValueError(f"unknown minigrid state version {version!r}")
    carrying = u.carrying
    if carrying is None:
        base["carrying"] = "none"
    else:
        base["carrying"] = f"{carrying.type}_{carrying.color}"
    rows = []
    objects = []
    for y in range(int(u.height)):
        chars = []
        for x in range(int(u.width)):
            obj = u.grid.get(x, y)
            if obj is None or obj.type == "floor":
                chars.append(".")
                continue
            if obj.type == "door":
                if obj.is_open:
                    chars.append("d")
                    door_state = "open"
                elif obj.is_locked:
                    chars.append("X")
                    door_state = "locked"
                else:
                    chars.append("D")
                    door_state = "closed"
            else:
                chars.append(_GRID_CHAR.get(obj.type, "?"))
                door_state = None
            if obj.type in _OBJECT_TYPES:
                item = {"t": obj.type, "c": str(obj.color), "x": int(x), "y": int(y)}
                if door_state is not None:
                    item["state"] = door_state
                objects.append(item)
        rows.append("".join(chars))
    objects.sort(key=lambda o: (o["y"], o["x"], o["t"], o["c"]))
    base["grid"] = rows
    base["objects"] = objects
    base["mission"] = str(u.mission)
    base["step"] = int(u.step_count)
    base["max_steps"] = int(u.max_steps)
    return base


def make(family: str, name: str, state="v2"):
    if family == "dmc":
        from codewm_rl.envs.dmc_suite import DMCPixelEnv
        e = DMCPixelEnv(name, size=(64, 64))

        def reset(seed=None):
            st = e.reset(seed=None if seed is None else int(seed))
            return {f"p{i}": float(v) for i, v in enumerate(st.proprio)}

        def step(a):
            st = e.step(a)
            return ({f"p{i}": float(v) for i, v in enumerate(st.proprio)}, float(st.reward), bool(st.done))
        return {"reset": reset, "step": step, "actions": None, "dim": e.act_dim,
                "spec": f"dm_control {name}: proprio state p0..p{e.proprio_dim-1}; continuous action in [-1,1]^{e.act_dim}.",
                "family": family, "seeded": True}
    if family == "minigrid":
        import gymnasium as gym, minigrid  # noqa
        e = gym.make(name)

        def _st():
            return minigrid_state(e, state)
        def reset(seed=None):
            if seed is None:
                seed = int(np.random.randint(1 << 30))
            e.reset(seed=int(seed))
            return _st()

        def step(a):
            o, r, term, trunc, _ = e.step(int(a))
            return _st(), float(r), bool(term or trunc)
        spec = (
            f"MiniGrid {name}: gridworld, discrete actions 0..{int(e.action_space.n)-1} "
            "(0 left, 1 right, 2 forward, 3 pickup, 4 drop, 5 toggle, 6 done)."
        )
        if state == "v2":
            spec += (
                " State grid is one string per row, agent not drawn: .=empty #=wall L=lava "
                "G=goal D=closed door d=open door X=locked door K=key B=ball O=box. "
                "carrying is type_color or none. objects lists door/key/ball/box. "
                "reward is 1 - 0.9 * step / max_steps on success."
            )
        return {"reset": reset, "step": step, "actions": int(e.action_space.n),
                "spec": spec, "family": family, "seeded": True, "state_version": state}
    if family == "metaworld":
        import gymnasium as gym, metaworld  # noqa
        e = gym.make("Meta-World/MT1", env_name=name)

        def reset(seed=None):
            # Gymnasium's seed argument is ignored. Goals come from the global
            # RNG unless seeded_rand_vec is set and seed() is called first.
            u = e.unwrapped
            if seed is None:
                u.seeded_rand_vec = False
                o, _ = e.reset()
            else:
                u.seeded_rand_vec = True
                u.seed(int(seed))
                o, _ = e.reset()
            return {f"s{i}": float(v) for i, v in enumerate(np.ravel(o))}
        def step(a):
            o, r, term, trunc, _ = e.step(np.asarray(a, dtype=np.float32))
            return ({f"s{i}": float(v) for i, v in enumerate(np.ravel(o))}, float(r), bool(term or trunc))
        return {"reset": reset, "step": step, "actions": None, "dim": int(np.prod(e.action_space.shape)),
                "spec": f"Meta-World {name}: state vector; continuous action dim {int(np.prod(e.action_space.shape))}.",
                "family": family, "seeded": True}
    if family == "atari":
        import gymnasium as gym, ale_py
        gym.register_envs(ale_py)
        e = gym.make(f"ALE/{name}-v5", frameskip=4)
        def reset(seed=None):
            if seed is None:
                seed = int(np.random.randint(1 << 30))
            e.reset(seed=int(seed))
            return {f"r{i}": int(v) for i, v in enumerate(e.unwrapped.ale.getRAM())}

        def step(a):
            o, r, term, trunc, _ = e.step(int(a))
            return ({f"r{i}": int(v) for i, v in enumerate(e.unwrapped.ale.getRAM())}, float(r), bool(term or trunc))
        return {"reset": reset, "step": step, "actions": int(e.action_space.n),
                "spec": f"Atari {name}: discrete actions 0..{int(e.action_space.n)-1}; state = 128 RAM bytes r0..r127.",
                "family": family, "seeded": True}
    if family == "crafter":
        import crafter
        box = {"e": crafter.Env()}

        def _st():
            p = box["e"]._player
            d = {f"inv_{k}": float(v) for k, v in dict(p.inventory).items()}
            d["health"] = float(p.health)
            return d

        def reset(seed=None):
            # Env(seed=) only stores the seed. The world is built in reset(),
            # which hashes (seed, episode). A new env plus one reset is deterministic.
            if seed is not None:
                box["e"] = crafter.Env(seed=int(seed))
            box["e"].reset()
            return _st()

        def step(a):
            _o, r, done, _ = box["e"].step(int(a))
            return _st(), float(r), bool(done)
        return {"reset": reset, "step": step, "actions": int(box["e"].action_space.n),
                "spec": f"Crafter: discrete actions 0..{int(box['e'].action_space.n)-1}; state = inventory/status.",
                "family": family, "seeded": True}
    raise ValueError(family)
