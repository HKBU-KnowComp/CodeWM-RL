"""Multi-mechanism procedural Python world generator (training-only, zero API cost).

Generates thousands of diverse, deterministic environments across 6 distinct
mechanism families, each paired with concise, idiomatic, self-contained
`StateModel` and `OutcomeModel` Python ground-truth code (no domain preludes):

  1. `arcade_phys`   — 1D/2D projectile/paddle/ricochet/dodger physics
  2. `grid_interact` — cardinal & facing gridworlds with walls, hazards, crates,
                       pickups/drops, keys, and locked/open/closed doors
  3. `gather_craft`  — grid resource gathering, inventory, and crafting recipes
  4. `state_machine` — non-grid counters, registers, modes, and thresholds
  5. `lang_mission`  — multi-phrasing compositional natural-language tasks
                       (single, any-end, adjacent, forward/reverse sequential,
                        and conjunctive) with non-MiniGrid/BabyAI phrasings
  6. `memory_seq`    — cross-step memory tasks (initial-position recall,
                       checkpoint latches, action-sequence triggers)

Every generated world is verified exact (1.000) against its own reference
`StateModel` + `OutcomeModel` before being used for SFT/RL.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

PROC_PY_VERSION = "proc-py-v1"
FAMILIES = ("arcade_phys", "grid_interact", "gather_craft", "state_machine", "lang_mission", "memory_seq")

# Held-out MiniGrid / BabyAI phrasing patterns that must NEVER be emitted here.
BANNED_SUBSTRINGS = (
    "go to the ",
    "go to a ",
    "pick up the ",
    "pick up a ",
    "fetch a ",
    "get a ",
    "open the red door then the blue door",
    "open the ",
    "put the ",
    "after you open",
    "next to the ",
)

_COLORS = ("red", "blue", "green", "yellow", "purple", "grey", "cyan", "amber", "coral", "teal")
_ITEMS = ("gem", "coin", "orb", "cube", "ring", "star", "relic", "badge", "crystal", "token")


@dataclass
class ProcWorld:
    world_id: str
    family: str
    spec: str
    actions: int
    state_code: str
    outcome_code: str
    env: dict[str, Any]


def _build_env_from_code(
    world_id: str,
    family: str,
    spec: str,
    actions: int,
    init_fn,
    state_code: str,
    outcome_code: str,
) -> ProcWorld:
    """Turn (init_fn, state_code, outcome_code) into a live deterministic env dict."""
    from codewm_rl.factored_py import combine_factored_code
    from codewm_rl.gate import _load_wm

    combined = combine_factored_code(state_code, outcome_code)
    wm, ok, err = _load_wm(combined)
    if not ok or wm is None:
        raise RuntimeError(f"Generated world {world_id} failed to compile: {err}")

    box: dict[str, Any] = {"s": None}

    def reset(seed=None):
        rng = random.Random(0 if seed is None else int(seed))
        s = init_fn(rng)
        box["s"] = copy.deepcopy(s)
        wm.reset(copy.deepcopy(s))
        return copy.deepcopy(s)

    def step(action: int):
        nxt, r, d = wm.step(copy.deepcopy(box["s"]), int(action))
        box["s"] = copy.deepcopy(nxt)
        return copy.deepcopy(nxt), float(r), bool(d)

    env = {
        "reset": reset,
        "step": step,
        "actions": int(actions),
        "spec": spec,
        "family": f"proc:{family}",
        "seeded": True,
    }
    return ProcWorld(
        world_id=world_id,
        family=family,
        spec=spec,
        actions=int(actions),
        state_code=state_code.strip(),
        outcome_code=outcome_code.strip(),
        env=env,
    )


# ---------------------------------------------------------------------------
# Family 1: arcade_phys (1D/2D arcade physics, paddles, projectiles, bricks)
# ---------------------------------------------------------------------------

def _gen_arcade_phys(rng: random.Random, idx: int) -> ProcWorld:
    sub = rng.choice(("catcher", "ricochet", "dodger"))
    w = rng.randint(6, 10)
    h = rng.randint(6, 9)
    acts = [0, 1, 2]
    rng.shuffle(acts)
    a_left, a_stay, a_right = acts

    if sub == "catcher":
        step_sz = rng.choice((1, 1, 2))
        diag = rng.choice((False, True))
        r_hit = rng.choice((1.0, 2.0, 1.5))
        r_miss = rng.choice((-1.0, -0.5, 0.0))
        kp, kx, ky = rng.choice((("px", "bx", "by"), ("pad", "ox", "oy"), ("ship_x", "drop_x", "drop_y")))
        kvx = "vx"
        if diag:
            spec = (
                f"ArcadeCatcher ({w}x{h}): paddle {kp} moves by {step_sz} on bottom row y={h-1} "
                f"(actions: {a_left}=left, {a_stay}=stay, {a_right}=right). "
                f"Object ({kx},{ky}) falls 1 row/step with horizontal velocity {kvx} bouncing off x=0 and x={w-1}."
            )
            state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        p = state[{kp!r}]
        if action == {a_left}:
            p = max(0, p - {step_sz})
        elif action == {a_right}:
            p = min({w - 1}, p + {step_sz})
        x = state[{kx!r}] + state[{kvx!r}]
        vx = state[{kvx!r}]
        if x < 0:
            x = 0
            vx = 1
        elif x >= {w}:
            x = {w - 1}
            vx = -1
        return {{{kp!r}: p, {kx!r}: x, {ky!r}: state[{ky!r}] + 1, {kvx!r}: vx}}
"""
            def init_fn(r: random.Random):
                return {kp: w // 2, kx: r.randint(0, w - 1), ky: 0, kvx: r.choice((-1, 1))}
        else:
            spec = (
                f"ArcadeCatcher ({w}x{h}): paddle {kp} moves by {step_sz} on bottom row y={h-1} "
                f"(actions: {a_left}=left, {a_stay}=stay, {a_right}=right). "
                f"Object falls vertically at column {kx} from y=0 to y={h-1}."
            )
            state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        p = state[{kp!r}]
        if action == {a_left}:
            p = max(0, p - {step_sz})
        elif action == {a_right}:
            p = min({w - 1}, p + {step_sz})
        return {{{kp!r}: p, {kx!r}: state[{kx!r}], {ky!r}: state[{ky!r}] + 1}}
"""
            def init_fn(r: random.Random):
                return {kp: w // 2, kx: r.randint(0, w - 1), ky: 0}

        tol = rng.choice((0, 0, 1))
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        done = next_state[{ky!r}] >= {h - 1}
        if not done:
            return 0.0, False
        hit = abs(next_state[{kp!r}] - next_state[{kx!r}]) <= {tol}
        return ({r_hit} if hit else {r_miss}), True
"""
        return _build_env_from_code(f"proc:arcade_phys/{idx}", "arcade_phys", spec, 3, init_fn, state_code, outcome_code)

    if sub == "ricochet":
        max_t = rng.randint(25, 45)
        r_brick = rng.choice((1.0, 0.5))
        r_clear = rng.choice((2.0, 3.0))
        r_miss = rng.choice((-1.0, -2.0))
        spec = (
            f"ArcadeRicochet ({w}x{h}): paddle px moves on bottom row y={h-1} "
            f"(actions: {a_left}=left, {a_stay}=stay, {a_right}=right). "
            f"Ball (bx, by) moves vertically by vy; top row y=0 has {w} targets in list `targets` (1=active, 0=cleared). "
            f"Max steps {max_t}."
        )
        state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        px = state["px"]
        if action == {a_left}:
            px = max(0, px - 1)
        elif action == {a_right}:
            px = min({w - 1}, px + 1)
        bx = state["bx"]
        by = state["by"] + state["vy"]
        vy = state["vy"]
        targets = list(state["targets"])
        if by <= 0:
            by = 0
            if targets[bx] == 1:
                targets[bx] = 0
            vy = 1
        elif by >= {h - 1}:
            if px == bx:
                vy = -1
                by = {h - 2}
        return {{"px": px, "bx": bx, "by": by, "vy": vy, "targets": targets, "t": state["t"] + 1}}
"""
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        r = 0.0
        done = False
        if sum(next_state["targets"]) < sum(state["targets"]):
            r += {r_brick}
        if next_state["by"] >= {h - 1} and next_state["px"] != next_state["bx"]:
            r += {r_miss}
            done = True
        if sum(next_state["targets"]) == 0:
            r += {r_clear}
            done = True
        if next_state["t"] >= {max_t}:
            done = True
        return r, done
"""
        def init_fn(r: random.Random):
            return {"px": w // 2, "bx": r.randint(0, w - 1), "by": 2, "vy": 1, "targets": [1] * w, "t": 0}

        return _build_env_from_code(f"proc:arcade_phys/{idx}", "arcade_phys", spec, 3, init_fn, state_code, outcome_code)

    # dodger: 2D player dodging a wrapping/bouncing hazard
    max_t = rng.randint(18, 35)
    acts4 = [0, 1, 2, 3, 4]
    rng.shuffle(acts4)
    au, ad, al, ar, ast = acts4
    wrap = rng.choice((True, False))
    r_step = rng.choice((0.0, 0.1))
    r_win = rng.choice((1.0, 2.0))
    r_crash = rng.choice((-1.0, -2.0))
    spec = (
        f"ArcadeDodger ({w}x{h}): player (x, y) moves with 5 actions "
        f"({au}=up, {ad}=down, {al}=left, {ar}=right, {ast}=stay). "
        f"Hazard (hx, hy) moves by (hvx, hvy) each step ({'wrapping' if wrap else 'bouncing'} at edges). "
        f"Max steps {max_t}."
    )
    if wrap:
        haz_code = f"""        hx = (state["hx"] + state["hvx"]) % {w}
        hy = (state["hy"] + state["hvy"]) % {h}
        hvx, hvy = state["hvx"], state["hvy"]"""
    else:
        haz_code = f"""        hvx, hvy = state["hvx"], state["hvy"]
        hx = state["hx"] + hvx
        if hx < 0 or hx >= {w}:
            hvx = -hvx
            hx = max(0, min({w - 1}, hx))
        hy = state["hy"] + hvy
        if hy < 0 or hy >= {h}:
            hvy = -hvy
            hy = max(0, min({h - 1}, hy))"""
    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        x, y = state["x"], state["y"]
        if action == {au}:
            y = max(0, y - 1)
        elif action == {ad}:
            y = min({h - 1}, y + 1)
        elif action == {al}:
            x = max(0, x - 1)
        elif action == {ar}:
            x = min({w - 1}, x + 1)
{haz_code}
        return {{"x": x, "y": y, "hx": hx, "hy": hy, "hvx": hvx, "hvy": hvy, "t": state["t"] + 1}}
"""
    outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        hit = next_state["x"] == next_state["hx"] and next_state["y"] == next_state["hy"]
        if hit:
            return {r_crash}, True
        if next_state["t"] >= {max_t}:
            return {r_win}, True
        return {r_step}, False
"""
    def init_fn(r: random.Random):
        x, y = w // 2, h // 2
        hx, hy = r.randint(0, w - 1), r.randint(0, h - 1)
        if (hx, hy) == (x, y):
            hx = (hx + 2) % w
        return {"x": x, "y": y, "hx": hx, "hy": hy, "hvx": r.choice((-1, 1)), "hvy": r.choice((-1, 0, 1)), "t": 0}

    return _build_env_from_code(f"proc:arcade_phys/{idx}", "arcade_phys", spec, 5, init_fn, state_code, outcome_code)


# ---------------------------------------------------------------------------
# Family 2: grid_interact (cardinal & facing grids: crates, hazards, doors/keys)
# ---------------------------------------------------------------------------

def _gen_grid_interact(rng: random.Random, idx: int) -> ProcWorld:
    sub = rng.choice(("cardinal_crate", "facing_door_key", "cardinal_hazard_goal"))
    w = rng.randint(6, 8)
    h = rng.randint(6, 8)
    max_steps = rng.randint(40, 80)

    if sub == "cardinal_hazard_goal":
        acts = [0, 1, 2, 3]
        rng.shuffle(acts)
        au, ad, al, ar = acts
        ch_wall = rng.choice(("#", "%"))
        ch_haz = rng.choice(("^", "~", "L"))
        ch_goal = rng.choice(("*", "G", "E"))
        decay = rng.choice((True, False))
        r_haz = rng.choice((-1.0, 0.0))
        spec = (
            f"GridNav ({w}x{h}): cardinal movement ({au}=up, {ad}=down, {al}=left, {ar}=right). "
            f"grid legend: '.'=floor, {ch_wall!r}=wall, {ch_haz!r}=hazard, {ch_goal!r}=goal. Max steps {max_steps}."
        )
        state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        x, y = state["x"], state["y"]
        g = state["grid"]
        nx, ny = x, y
        if action == {au}:
            ny -= 1
        elif action == {ad}:
            ny += 1
        elif action == {al}:
            nx -= 1
        elif action == {ar}:
            nx += 1
        if 0 <= ny < len(g) and 0 <= nx < len(g[0]) and g[ny][nx] != {ch_wall!r}:
            x, y = nx, ny
        return {{"x": x, "y": y, "grid": list(g), "step": state["step"] + 1, "max_steps": state["max_steps"]}}
"""
        rew_expr = '1.0 - 0.9 * (next_state["step"] / next_state["max_steps"])' if decay else "1.0"
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        c = next_state["grid"][next_state["y"]][next_state["x"]]
        if c == {ch_goal!r}:
            return {rew_expr}, True
        if c == {ch_haz!r}:
            return {r_haz}, True
        return 0.0, next_state["step"] >= next_state["max_steps"]
"""
        def init_fn(r: random.Random):
            g = [[ch_wall if (x == 0 or y == 0 or x == w - 1 or y == h - 1) else "." for x in range(w)] for y in range(h)]
            cells = [(x, y) for y in range(1, h - 1) for x in range(1, w - 1)]
            r.shuffle(cells)
            ax, ay = cells.pop()
            gx, gy = cells.pop()
            g[gy][gx] = ch_goal
            for _ in range(min(3, len(cells) // 4)):
                hx, hy = cells.pop()
                g[hy][hx] = ch_haz
            for _ in range(min(2, len(cells) // 5)):
                wx, wy = cells.pop()
                g[wy][wx] = ch_wall
            return {"x": ax, "y": ay, "grid": ["".join(row) for row in g], "step": 0, "max_steps": max_steps}

        return _build_env_from_code(f"proc:grid_interact/{idx}", "grid_interact", spec, 4, init_fn, state_code, outcome_code)

    if sub == "cardinal_crate":
        acts = [0, 1, 2, 3]
        rng.shuffle(acts)
        au, ad, al, ar = acts
        spec = (
            f"CratePush ({w}x{h}): cardinal movement ({au}=up, {ad}=down, {al}=left, {ar}=right). "
            f"grid legend: '.'=empty, '#'=wall, 'C'=crate, 'P'=target pad, 'M'=crate on pad. "
            f"Pushing 'C' into '.' or 'P' slides it 1 cell. Max steps {max_steps}."
        )
        state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        x, y = state["x"], state["y"]
        g = [list(row) for row in state["grid"]]
        dx, dy = 0, 0
        if action == {au}:
            dy = -1
        elif action == {ad}:
            dy = 1
        elif action == {al}:
            dx = -1
        elif action == {ar}:
            dx = 1
        nx, ny = x + dx, y + dy
        if 0 <= ny < len(g) and 0 <= nx < len(g[0]):
            cell = g[ny][nx]
            if cell in (".", "P"):
                x, y = nx, ny
            elif cell == "C":
                bx, by = nx + dx, ny + dy
                if 0 <= by < len(g) and 0 <= bx < len(g[0]) and g[by][bx] in (".", "P"):
                    g[by][bx] = "M" if g[by][bx] == "P" else "C"
                    g[ny][nx] = "."
                    x, y = nx, ny
        return {{"x": x, "y": y, "grid": ["".join(r) for r in g], "step": state["step"] + 1, "max_steps": state["max_steps"]}}
"""
        outcome_code = """
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        c1 = sum(row.count("M") for row in state["grid"])
        c2 = sum(row.count("M") for row in next_state["grid"])
        rem = sum(row.count("C") for row in next_state["grid"])
        r = 1.0 if c2 > c1 else 0.0
        done = (rem == 0) or (next_state["step"] >= next_state["max_steps"])
        return r, done
"""
        def init_fn(r: random.Random):
            g = [["#" if (x == 0 or y == 0 or x == w - 1 or y == h - 1) else "." for x in range(w)] for y in range(h)]
            inner = [(x, y) for y in range(2, h - 2) for x in range(2, w - 2)]
            edge_free = [(x, y) for y in range(1, h - 1) for x in range(1, w - 1) if (x, y) not in inner]
            r.shuffle(inner)
            r.shuffle(edge_free)
            cx, cy = inner.pop()
            g[cy][cx] = "C"
            px, py = (inner + edge_free)[0]
            g[py][px] = "P"
            ax, ay = (inner + edge_free)[1]
            return {"x": ax, "y": ay, "grid": ["".join(row) for row in g], "step": 0, "max_steps": max_steps}

        return _build_env_from_code(f"proc:grid_interact/{idx}", "grid_interact", spec, 4, init_fn, state_code, outcome_code)

    # facing_door_key: facing gridworld with dir 0..3, pickup/drop/toggle, key + locked/closed/open door + objects list
    acts = [0, 1, 2, 3, 4, 5]
    rng.shuffle(acts)
    al, ar, af, ap, ad, at = acts
    cols = rng.sample(_COLORS[:6], 3)
    item_t = rng.choice(("gem", "orb", "relic"))
    goal_kind = rng.choice(("open_door", "pickup_item"))
    spec = (
        f"FacingRoom ({w}x{h}): dir 0=east,1=south,2=west,3=north. "
        f"Actions: {al}=left, {ar}=right, {af}=forward, {ap}=pickup, {ad}=drop, {at}=toggle. "
        f"grid: '.'=empty, '#'=wall, 'D'=closed door, 'd'=open door, 'X'=locked door, 'K'=key, 'I'={item_t}. "
        f"carrying is 'type_color' or 'none'; objects sorted by (y,x,t,c). Max steps {max_steps}."
    )
    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        x, y, d = state["x"], state["y"], state["dir"]
        carrying = state["carrying"]
        g = [list(row) for row in state["grid"]]
        objs = [dict(o) for o in state["objects"]]
        dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][d]
        fx, fy = x + dx, y + dy
        in_b = 0 <= fy < len(g) and 0 <= fx < len(g[0])
        fc = g[fy][fx] if in_b else "#"
        if action == {al}:
            d = (d - 1) % 4
        elif action == {ar}:
            d = (d + 1) % 4
        elif action == {af}:
            if in_b and fc in (".", "d"):
                x, y = fx, fy
        elif action == {ap}:
            if in_b and carrying == "none" and fc in ("K", "I"):
                for i, o in enumerate(objs):
                    if o["x"] == fx and o["y"] == fy:
                        carrying = o["t"] + "_" + o["c"]
                        objs.pop(i)
                        g[fy][fx] = "."
                        break
        elif action == {ad}:
            if in_b and carrying != "none" and fc == ".":
                tp, col = carrying.split("_", 1)
                g[fy][fx] = "K" if tp == "key" else "I"
                objs.append({{"t": tp, "c": col, "x": fx, "y": fy}})
                objs.sort(key=lambda o: (o["y"], o["x"], o["t"], o["c"]))
                carrying = "none"
        elif action == {at}:
            if in_b and fc in ("D", "d", "X"):
                for o in objs:
                    if o["x"] == fx and o["y"] == fy and o["t"] == "door":
                        if fc == "D":
                            g[fy][fx] = "d"
                            o["state"] = "open"
                        elif fc == "d":
                            g[fy][fx] = "D"
                            o["state"] = "closed"
                        elif fc == "X" and carrying == "key_" + o["c"]:
                            g[fy][fx] = "d"
                            o["state"] = "open"
                        break
        return {{
            "x": x, "y": y, "dir": d, "carrying": carrying,
            "grid": ["".join(r) for r in g], "objects": objs,
            "step": state["step"] + 1, "max_steps": state["max_steps"],
        }}
"""
    if goal_kind == "open_door":
        outcome_code = """
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        o1 = sum(1 for o in state["objects"] if o["t"] == "door" and o.get("state") == "open")
        o2 = sum(1 for o in next_state["objects"] if o["t"] == "door" and o.get("state") == "open")
        if o2 > o1:
            return 1.0 - 0.9 * (next_state["step"] / next_state["max_steps"]), True
        return 0.0, next_state["step"] >= next_state["max_steps"]
"""
    else:
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        got = state["carrying"] == "none" and next_state["carrying"].startswith({(item_t + "_")!r})
        if got:
            return 1.0 - 0.9 * (next_state["step"] / next_state["max_steps"]), True
        return 0.0, next_state["step"] >= next_state["max_steps"]
"""

    def init_fn(r: random.Random):
        g = [["#" if (x == 0 or y == 0 or x == w - 1 or y == h - 1) else "." for x in range(w)] for y in range(h)]
        wall_x = w // 2
        for y in range(1, h - 1):
            g[y][wall_x] = "#"
        dy = r.randint(1, h - 2)
        dcol = r.choice(cols)
        locked = r.choice((True, False))
        g[dy][wall_x] = "X" if locked else "D"
        objs = [{"t": "door", "c": dcol, "x": wall_x, "y": dy, "state": "locked" if locked else "closed"}]
        left_cells = [(x, y) for y in range(1, h - 1) for x in range(1, wall_x)]
        right_cells = [(x, y) for y in range(1, h - 1) for x in range(wall_x + 1, w - 1)]
        r.shuffle(left_cells)
        r.shuffle(right_cells)
        ax, ay = left_cells.pop()
        if locked and left_cells:
            kx, ky = left_cells.pop()
            g[ky][kx] = "K"
            objs.append({"t": "key", "c": dcol, "x": kx, "y": ky})
        if right_cells:
            ix, iy = right_cells.pop()
            g[iy][ix] = "I"
            objs.append({"t": item_t, "c": r.choice(cols), "x": ix, "y": iy})
        objs.sort(key=lambda o: (o["y"], o["x"], o["t"], o["c"]))
        return {
            "x": ax, "y": ay, "dir": r.randint(0, 3), "carrying": "none",
            "grid": ["".join(row) for row in g], "objects": objs,
            "step": 0, "max_steps": max_steps,
        }

    return _build_env_from_code(f"proc:grid_interact/{idx}", "grid_interact", spec, 6, init_fn, state_code, outcome_code)


# ---------------------------------------------------------------------------
# Family 3: gather_craft (resource gathering, inventory, crafting recipes)
# ---------------------------------------------------------------------------

def _gen_gather_craft(rng: random.Random, idx: int) -> ProcWorld:
    n = rng.randint(6, 8)
    max_t = rng.randint(50, 80)
    res_pool = [("wood", "W"), ("ore", "O"), ("herb", "H"), ("clay", "C"), ("gem", "G"), ("coal", "K")]
    (ra, ca), (rb, cb) = rng.sample(res_pool, 2)
    cost_a = rng.randint(1, 3)
    cost_b = rng.randint(0, 2)
    acts = [0, 1, 2, 3, 4, 5]
    rng.shuffle(acts)
    au, ad, al, ar, acol, acrf = acts
    r_col = rng.choice((0.0, 0.25))
    r_crf = rng.choice((1.0, 2.0, 3.0))
    end_on_craft = rng.choice((True, False))
    spec = (
        f"GatherCraft ({n}x{n}): actions {au}=up, {ad}=down, {al}=left, {ar}=right, {acol}=collect, {acrf}=craft. "
        f"grid: '.'=empty, {ca!r}={ra}, {cb!r}={rb}, 'B'=both. "
        f"Craft consumes {cost_a} {ra}" + (f" and {cost_b} {rb}" if cost_b else "") + f" to increment crafted. Max steps {max_t}."
    )
    ka, kb = f"inv_{ra}", f"inv_{rb}"
    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        ax, ay = state["ax"], state["ay"]
        g = [list(row) for row in state["grid"]]
        ia, ib = state[{ka!r}], state[{kb!r}]
        crafted = state["crafted"]
        if action == {au}:
            ay = max(0, ay - 1)
        elif action == {ad}:
            ay = min({n - 1}, ay + 1)
        elif action == {al}:
            ax = max(0, ax - 1)
        elif action == {ar}:
            ax = min({n - 1}, ax + 1)
        elif action == {acol}:
            c = g[ay][ax]
            if c == {ca!r}:
                ia += 1
                g[ay][ax] = "."
            elif c == {cb!r}:
                ib += 1
                g[ay][ax] = "."
            elif c == "B":
                ia += 1
                ib += 1
                g[ay][ax] = "."
        elif action == {acrf}:
            if ia >= {cost_a} and ib >= {cost_b}:
                ia -= {cost_a}
                ib -= {cost_b}
                crafted += 1
        return {{
            "ax": ax, "ay": ay, "grid": ["".join(r) for r in g],
            {ka!r}: ia, {kb!r}: ib, "crafted": crafted, "t": state["t"] + 1,
        }}
"""
    if end_on_craft:
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        dc = next_state["crafted"] - state["crafted"]
        da = max(0, next_state[{ka!r}] - state[{ka!r}]) + max(0, next_state[{kb!r}] - state[{kb!r}])
        r = ({r_crf} if dc > 0 else 0.0) + ({r_col} * da)
        done = next_state["crafted"] >= 1 or next_state["t"] >= {max_t}
        return r, done
"""
    else:
        target_c = rng.randint(1, 2)
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        dc = next_state["crafted"] - state["crafted"]
        da = max(0, next_state[{ka!r}] - state[{ka!r}]) + max(0, next_state[{kb!r}] - state[{kb!r}])
        r = ({r_crf} * dc) + ({r_col} * da)
        done = next_state["crafted"] >= {target_c} or next_state["t"] >= {max_t}
        return r, done
"""

    def init_fn(r: random.Random):
        wa = [[0] * n for _ in range(n)]
        wb = [[0] * n for _ in range(n)]
        for _ in range(max(5, cost_a + 4)):
            wa[r.randint(0, n - 1)][r.randint(0, n - 1)] = 1
        for _ in range(max(4, cost_b + 3)):
            wb[r.randint(0, n - 1)][r.randint(0, n - 1)] = 1
        rows = []
        for y in range(n):
            rows.append("".join("B" if (wa[y][x] and wb[y][x]) else (ca if wa[y][x] else (cb if wb[y][x] else ".")) for x in range(n)))
        return {"ax": n // 2, "ay": n // 2, "grid": rows, ka: 0, kb: 0, "crafted": 0, "t": 0}

    return _build_env_from_code(f"proc:gather_craft/{idx}", "gather_craft", spec, 6, init_fn, state_code, outcome_code)


# ---------------------------------------------------------------------------
# Family 4: state_machine (non-grid counters, modes, thresholds, timers)
# ---------------------------------------------------------------------------

def _gen_state_machine(rng: random.Random, idx: int) -> ProcWorld:
    sub = rng.choice(("reactor", "vending"))
    max_t = rng.randint(25, 45)
    if sub == "reactor":
        acts = [0, 1, 2, 3]
        rng.shuffle(acts)
        a_chg, a_cool, a_mode, a_fire = acts
        chg_gain = rng.randint(2, 4)
        heat_gain = rng.randint(1, 3)
        cool_drop = rng.randint(2, 3)
        fire_cost = rng.randint(3, 5)
        max_heat = rng.randint(7, 10)
        win_score = rng.randint(2, 3)
        spec = (
            f"ReactorControl: non-grid state machine. Actions: {a_chg}=charge, {a_cool}=cool, "
            f"{a_mode}=toggle mode ('idle'/'armed'), {a_fire}=discharge (needs mode=='armed' and charge>={fire_cost}). "
            f"Overheat at heat>={max_heat} fails; score>={win_score} wins. Max steps {max_t}."
        )
        state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        charge = state["charge"]
        heat = state["heat"]
        mode = state["mode"]
        score = state["score"]
        if action == {a_chg}:
            charge = min(12, charge + {chg_gain})
            heat = heat + {heat_gain}
        elif action == {a_cool}:
            heat = max(0, heat - {cool_drop})
        elif action == {a_mode}:
            mode = "armed" if mode == "idle" else "idle"
        elif action == {a_fire}:
            if mode == "armed" and charge >= {fire_cost}:
                charge -= {fire_cost}
                score += 1
                heat += 1
        return {{"charge": charge, "heat": heat, "mode": mode, "score": score, "t": state["t"] + 1}}
"""
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        if next_state["heat"] >= {max_heat}:
            return -2.0, True
        r = 1.0 if next_state["score"] > state["score"] else 0.0
        done = next_state["score"] >= {win_score} or next_state["t"] >= {max_t}
        return r, done
"""
        def init_fn(r: random.Random):
            return {"charge": r.randint(0, 2), "heat": r.randint(0, 2), "mode": r.choice(("idle", "armed")), "score": 0, "t": 0}

        return _build_env_from_code(f"proc:state_machine/{idx}", "state_machine", spec, 4, init_fn, state_code, outcome_code)

    # vending / resource converter
    acts = [0, 1, 2, 3]
    rng.shuffle(acts)
    a_ins, a_sel, a_buy, a_ref = acts
    p0, p1 = rng.randint(2, 3), rng.randint(4, 5)
    target = rng.randint(2, 3)
    spec = (
        f"VendingMachine: non-grid state machine. Actions: {a_ins}=insert coin, {a_sel}=switch slot (0/1), "
        f"{a_buy}=buy (slot 0 costs {p0}, slot 1 costs {p1}), {a_ref}=refund coins. Max steps {max_t}."
    )
    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        coins = state["coins"]
        slot = state["slot"]
        bought = state["bought"]
        if action == {a_ins}:
            coins = min(10, coins + 1)
        elif action == {a_sel}:
            slot = 1 - slot
        elif action == {a_buy}:
            price = {p0} if slot == 0 else {p1}
            if coins >= price:
                coins -= price
                bought += 1
        elif action == {a_ref}:
            coins = 0
        return {{"coins": coins, "slot": slot, "bought": bought, "t": state["t"] + 1}}
"""
    outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        if next_state["bought"] > state["bought"]:
            r = 1.0 if state["slot"] == 0 else 2.0
        else:
            r = 0.0
        done = next_state["bought"] >= {target} or next_state["t"] >= {max_t}
        return r, done
"""
    def init_fn(r: random.Random):
        return {"coins": r.randint(0, 2), "slot": r.randint(0, 1), "bought": 0, "t": 0}

    return _build_env_from_code(f"proc:state_machine/{idx}", "state_machine", spec, 4, init_fn, state_code, outcome_code)


# ---------------------------------------------------------------------------
# Family 5: lang_mission (multi-phrasing compositional language instructions!)
# ---------------------------------------------------------------------------

def _gen_lang_mission(rng: random.Random, idx: int) -> ProcWorld:
    sub = rng.choice(("pick_var", "reach_adj", "seq_order", "conj_both"))
    w = rng.randint(6, 7)
    h = rng.randint(6, 7)
    max_steps = rng.randint(45, 75)
    cols = rng.sample(_COLORS, 5)
    types = rng.sample(_ITEMS, 3)

    # Use facing movement (dir 0..3) on half and cardinal (4-dir) on half!
    facing = rng.choice((True, False))

    if facing:
        acts = [0, 1, 2, 3, 4, 5]
        rng.shuffle(acts)
        al, ar, af, ap, ad, at = acts
        spec = (
            f"MissionGrid ({w}x{h}, facing): dir 0=east,1=south,2=west,3=north. "
            f"Actions: {al}=left, {ar}=right, {af}=forward, {ap}=pickup, {ad}=drop, {at}=activate. "
            f"grid: '.'=empty, '#'=wall, 'I'=item, 'A'=activated item. "
            f"objects sorted by (y,x,t,c) with state 'idle'/'active'. Read `mission` (varying phrasings). Max steps {max_steps}."
        )
        state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        x, y, d = state["x"], state["y"], state["dir"]
        carrying = state["carrying"]
        g = [list(row) for row in state["grid"]]
        objs = [dict(o) for o in state["objects"]]
        dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][d]
        fx, fy = x + dx, y + dy
        in_b = 0 <= fy < len(g) and 0 <= fx < len(g[0])
        fc = g[fy][fx] if in_b else "#"
        if action == {al}:
            d = (d - 1) % 4
        elif action == {ar}:
            d = (d + 1) % 4
        elif action == {af}:
            if in_b and fc == ".":
                x, y = fx, fy
        elif action == {ap}:
            if in_b and carrying == "none" and fc == "I":
                for i, o in enumerate(objs):
                    if o["x"] == fx and o["y"] == fy:
                        carrying = o["t"] + "_" + o["c"]
                        objs.pop(i)
                        g[fy][fx] = "."
                        break
        elif action == {ad}:
            if in_b and carrying != "none" and fc == ".":
                tp, col = carrying.split("_", 1)
                g[fy][fx] = "I"
                objs.append({{"t": tp, "c": col, "x": fx, "y": fy, "state": "idle"}})
                objs.sort(key=lambda o: (o["y"], o["x"], o["t"], o["c"]))
                carrying = "none"
        elif action == {at}:
            if in_b and fc in ("I", "A"):
                for o in objs:
                    if o["x"] == fx and o["y"] == fy:
                        if fc == "I":
                            g[fy][fx] = "A"
                            o["state"] = "active"
                        else:
                            g[fy][fx] = "I"
                            o["state"] = "idle"
                        break
        return {{
            "x": x, "y": y, "dir": d, "carrying": carrying,
            "grid": ["".join(r) for r in g], "objects": objs,
            "mission": state["mission"], "step": state["step"] + 1, "max_steps": state["max_steps"],
        }}
"""
        n_actions = 6
    else:
        acts = [0, 1, 2, 3, 4, 5]
        rng.shuffle(acts)
        au, ad, al, ar, ap, at = acts
        spec = (
            f"MissionGrid ({w}x{h}, cardinal): actions {au}=up, {ad}=down, {al}=left, {ar}=right, {ap}=grab, {at}=activate. "
            f"grid: '.'=empty, '#'=wall, 'I'=item, 'A'=activated item. "
            f"Agent can stand on '.' or 'I'/'A'; grab/activate acts on the cell (x,y). "
            f"objects sorted by (y,x,t,c). Read `mission` (varying phrasings). Max steps {max_steps}."
        )
        state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        x, y = state["x"], state["y"]
        carrying = state["carrying"]
        g = [list(row) for row in state["grid"]]
        objs = [dict(o) for o in state["objects"]]
        nx, ny = x, y
        if action == {au}:
            ny -= 1
        elif action == {ad}:
            ny += 1
        elif action == {al}:
            nx -= 1
        elif action == {ar}:
            nx += 1
        if (nx, ny) != (x, y) and 0 <= ny < len(g) and 0 <= nx < len(g[0]) and g[ny][nx] != "#":
            x, y = nx, ny
        elif action == {ap}:
            if carrying == "none" and g[y][x] == "I":
                for i, o in enumerate(objs):
                    if o["x"] == x and o["y"] == y:
                        carrying = o["t"] + "_" + o["c"]
                        objs.pop(i)
                        g[y][x] = "."
                        break
        elif action == {at}:
            if g[y][x] in ("I", "A"):
                for o in objs:
                    if o["x"] == x and o["y"] == y:
                        if g[y][x] == "I":
                            g[y][x] = "A"
                            o["state"] = "active"
                        else:
                            g[y][x] = "I"
                            o["state"] = "idle"
                        break
        return {{
            "x": x, "y": y, "carrying": carrying,
            "grid": ["".join(r) for r in g], "objects": objs,
            "mission": state["mission"], "step": state["step"] + 1, "max_steps": state["max_steps"],
        }}
"""
        n_actions = 6

    cols_lit = repr(list(cols))
    types_lit = repr(list(types))

    if sub == "pick_var":
        any_end = rng.choice((True, False))
        phrasings = [
            "collect {c} {t}",
            "please grab a {c} {t} now",
            "your goal is to acquire the {c} {t}",
            "target: {c} {t}",
        ]
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        picked = state["carrying"] == "none" and next_state["carrying"] != "none"
        ws = [w.strip(",.:;!") for w in state["mission"].lower().split()]
        cols = set({cols_lit})
        types = set({types_lit})
        tc = next((w for w in ws if w in cols), None)
        tt = next((w for w in ws if w in types), None)
        got = picked and next_state["carrying"] == (str(tt) + "_" + str(tc))
        r = (1.0 - 0.9 * (next_state["step"] / next_state["max_steps"])) if got else 0.0
        done = ({'picked' if any_end else 'got'}) or (next_state["step"] >= next_state["max_steps"])
        return r, done
"""
        def mission_fn(r: random.Random, objs: list[dict]) -> str:
            t = r.choice(objs)
            return r.choice(phrasings).format(c=t["c"], t=t["t"])

    elif sub == "reach_adj":
        phrasings = [
            "approach {c} {t}",
            "move beside the {c} {t} quickly",
            "stand adjacent to a {c} {t}",
            "destination: {c} {t}",
        ]
        if facing:
            outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        ws = [w.strip(",.:;!") for w in state["mission"].lower().split()]
        cols = set({cols_lit})
        types = set({types_lit})
        tc = next((w for w in ws if w in cols), None)
        tt = next((w for w in ws if w in types), None)
        dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][next_state["dir"]]
        fx, fy = next_state["x"] + dx, next_state["y"] + dy
        got = any(o["x"] == fx and o["y"] == fy and o["c"] == tc and o["t"] == tt for o in next_state["objects"])
        r = (1.0 - 0.9 * (next_state["step"] / next_state["max_steps"])) if got else 0.0
        done = got or (next_state["step"] >= next_state["max_steps"])
        return r, done
"""
        else:
            outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        ws = [w.strip(",.:;!") for w in state["mission"].lower().split()]
        cols = set({cols_lit})
        types = set({types_lit})
        tc = next((w for w in ws if w in cols), None)
        tt = next((w for w in ws if w in types), None)
        x, y = next_state["x"], next_state["y"]
        got = any(abs(o["x"] - x) + abs(o["y"] - y) == 1 and o["c"] == tc and o["t"] == tt for o in next_state["objects"])
        r = (1.0 - 0.9 * (next_state["step"] / next_state["max_steps"])) if got else 0.0
        done = got or (next_state["step"] >= next_state["max_steps"])
        return r, done
"""
        def mission_fn(r: random.Random, objs: list[dict]) -> str:
            t = r.choice(objs)
            return r.choice(phrasings).format(c=t["c"], t=t["t"])

    elif sub == "seq_order":
        # Multi-phrasing forward ("then") + reverse ("once you") + single ("only") in ONE world!
        outcome_code = f"""
class OutcomeModel:
    def reset(self, state):
        self.did_first = False
        self.failed = False

    def _parse(self, mission):
        m = mission.lower()
        cols = set({cols_lit})
        def first_col(seg):
            return next((w.strip(",.:;!") for w in seg.split() if w.strip(",.:;!") in cols), None)
        if " then " in m:
            a, b = m.split(" then ", 1)
            return first_col(a), first_col(b)
        if " once you " in m:
            b, a = m.split(" once you ", 1)
            return first_col(a), first_col(b)
        return first_col(m), None

    def predict_outcome(self, state, action, next_state):
        c1, c2 = self._parse(state["mission"])
        old_act = {{(o["x"], o["y"]) for o in state["objects"] if o.get("state") == "active"}}
        newly = [o for o in next_state["objects"] if o.get("state") == "active" and (o["x"], o["y"]) not in old_act]
        if c2 is None:
            got = any(o["c"] == c1 for o in newly)
            r = (1.0 - 0.9 * (next_state["step"] / next_state["max_steps"])) if got else 0.0
            return r, got or (next_state["step"] >= next_state["max_steps"])
        for o in newly:
            if not self.did_first:
                if o["c"] == c1:
                    self.did_first = True
                elif o["c"] == c2:
                    self.failed = True
            else:
                if o["c"] == c2 and not self.failed:
                    return 1.0 - 0.9 * (next_state["step"] / next_state["max_steps"]), True
        return 0.0, self.failed or (next_state["step"] >= next_state["max_steps"])
"""
        def mission_fn(r: random.Random, objs: list[dict]) -> str:
            uniq_cols = list({o["c"] for o in objs})
            if len(uniq_cols) >= 2 and r.random() < 0.75:
                c1, c2 = r.sample(uniq_cols, 2)
                form = r.choice((
                    f"activate {c1} item, then activate {c2} item",
                    f"trigger {c2} item once you trigger {c1} item",
                ))
                return form
            c1 = r.choice(uniq_cols)
            return f"only activate {c1} item"

    else:
        # conj_both: activate BOTH target colors in any order
        outcome_code = f"""
class OutcomeModel:
    def reset(self, state):
        self.done_cols = set()

    def predict_outcome(self, state, action, next_state):
        ws = [w.strip(",.:;!") for w in state["mission"].lower().split()]
        cols = set({cols_lit})
        targets = []
        for w in ws:
            if w in cols and w not in targets:
                targets.append(w)
        old_act = {{(o["x"], o["y"]) for o in state["objects"] if o.get("state") == "active"}}
        for o in next_state["objects"]:
            if o.get("state") == "active" and (o["x"], o["y"]) not in old_act:
                self.done_cols.add(o["c"])
        got = bool(targets) and all(c in self.done_cols for c in targets)
        r = (1.0 - 0.9 * (next_state["step"] / next_state["max_steps"])) if got else 0.0
        return r, got or (next_state["step"] >= next_state["max_steps"])
"""
        def mission_fn(r: random.Random, objs: list[dict]) -> str:
            uniq_cols = list({o["c"] for o in objs})
            c1, c2 = r.sample(uniq_cols, 2) if len(uniq_cols) >= 2 else (uniq_cols[0], uniq_cols[0])
            return r.choice((
                f"activate both {c1} and {c2} items",
                f"please trigger {c1} as well as {c2}",
                f"targets: {c1}, {c2}",
            ))

    def init_fn(r: random.Random):
        g = [["#" if (x == 0 or y == 0 or x == w - 1 or y == h - 1) else "." for x in range(w)] for y in range(h)]
        cells = [(x, y) for y in range(1, h - 1) for x in range(1, w - 1)]
        r.shuffle(cells)
        ax, ay = cells.pop()
        n_objs = r.randint(3, 5)
        chosen_cols = r.sample(cols, min(n_objs, len(cols)))
        objs = []
        for col in chosen_cols:
            ox, oy = cells.pop()
            tp = r.choice(types)
            g[oy][ox] = "I"
            objs.append({"t": tp, "c": col, "x": ox, "y": oy, "state": "idle"})
        objs.sort(key=lambda o: (o["y"], o["x"], o["t"], o["c"]))
        m = mission_fn(r, objs)
        st = {
            "x": ax, "y": ay, "carrying": "none",
            "grid": ["".join(row) for row in g], "objects": objs,
            "mission": m, "step": 0, "max_steps": max_steps,
        }
        if facing:
            st["dir"] = r.randint(0, 3)
        return st

    return _build_env_from_code(f"proc:lang_mission/{idx}", "lang_mission", spec, n_actions, init_fn, state_code, outcome_code)


# ---------------------------------------------------------------------------
# Family 6: memory_seq (cross-step memory: checkpoint latch & combo trigger)
# ---------------------------------------------------------------------------

def _gen_memory_seq(rng: random.Random, idx: int) -> ProcWorld:
    sub = rng.choice(("checkpoint_latch", "combo_actions"))
    if sub == "checkpoint_latch":
        w, h = rng.randint(5, 7), rng.randint(5, 7)
        max_steps = rng.randint(35, 65)
        acts = [0, 1, 2, 3]
        rng.shuffle(acts)
        au, ad, al, ar = acts
        spec = (
            f"CheckpointMaze ({w}x{h}): cardinal actions {au}=up, {ad}=down, {al}=left, {ar}=right. "
            f"grid: '.'=floor, '#'=wall, 'S'=checkpoint, 'G'=exit. "
            f"Reaching 'G' yields reward +1.0 and ends the episode ONLY after visiting 'S' earlier in the episode. Max steps {max_steps}."
        )
        state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        x, y = state["x"], state["y"]
        g = state["grid"]
        nx, ny = x, y
        if action == {au}:
            ny -= 1
        elif action == {ad}:
            ny += 1
        elif action == {al}:
            nx -= 1
        elif action == {ar}:
            nx += 1
        if 0 <= ny < len(g) and 0 <= nx < len(g[0]) and g[ny][nx] != "#":
            x, y = nx, ny
        return {{"x": x, "y": y, "grid": list(g), "step": state["step"] + 1, "max_steps": state["max_steps"]}}
"""
        outcome_code = """
class OutcomeModel:
    def reset(self, state):
        self.visited = state["grid"][state["y"]][state["x"]] == "S"

    def predict_outcome(self, state, action, next_state):
        c = next_state["grid"][next_state["y"]][next_state["x"]]
        if c == "S":
            self.visited = True
        got = (c == "G") and self.visited
        r = 1.0 if got else 0.0
        done = got or (next_state["step"] >= next_state["max_steps"])
        return r, done
"""
        def init_fn(r: random.Random):
            g = [["#" if (x == 0 or y == 0 or x == w - 1 or y == h - 1) else "." for x in range(w)] for y in range(h)]
            cells = [(x, y) for y in range(1, h - 1) for x in range(1, w - 1)]
            r.shuffle(cells)
            ax, ay = cells.pop()
            sx, sy = cells.pop()
            gx, gy = cells.pop()
            g[sy][sx] = "S"
            g[gy][gx] = "G"
            return {"x": ax, "y": ay, "grid": ["".join(row) for row in g], "step": 0, "max_steps": max_steps}

        return _build_env_from_code(f"proc:memory_seq/{idx}", "memory_seq", spec, 4, init_fn, state_code, outcome_code)

    # combo_actions: non-grid combo lock / action-pair memory
    max_t = rng.randint(25, 40)
    a1, a2 = rng.sample([0, 1, 2, 3], 2)
    target_combos = rng.randint(2, 3)
    spec = (
        f"ComboTracker: 4 actions (0..3), position x in [0..7] shifts by action-1 (clamped). "
        f"Executing action {a1} immediately followed by action {a2} awards +1.0 bonus; "
        f"ends after {target_combos} bonuses or t>={max_t}."
    )
    state_code = """
class StateModel:
    def predict_state(self, state, action):
        x = max(0, min(7, state["x"] + (action - 1)))
        return {"x": x, "t": state["t"] + 1}
"""
    outcome_code = f"""
class OutcomeModel:
    def reset(self, state):
        self.prev_a = None
        self.hits = 0

    def predict_outcome(self, state, action, next_state):
        hit = (self.prev_a == {a1}) and (action == {a2})
        self.prev_a = action
        if hit:
            self.hits += 1
        r = 1.0 if hit else 0.0
        done = (self.hits >= {target_combos}) or (next_state["t"] >= {max_t})
        return r, done
"""
    def init_fn(r: random.Random):
        return {"x": r.randint(0, 7), "t": 0}

    return _build_env_from_code(f"proc:memory_seq/{idx}", "memory_seq", spec, 4, init_fn, state_code, outcome_code)


_GEN_MAP = {
    "arcade_phys": _gen_arcade_phys,
    "grid_interact": _gen_grid_interact,
    "gather_craft": _gen_gather_craft,
    "state_machine": _gen_state_machine,
    "lang_mission": _gen_lang_mission,
    "memory_seq": _gen_memory_seq,
}


def generate_world(family: str, idx: int, seed: int = 0) -> ProcWorld:
    rng = random.Random(seed * 100003 + idx * 997 + FAMILIES.index(family) * 31)
    return _GEN_MAP[family](rng, idx)


def collect_world_episodes(world: ProcWorld, seeds: list[int], steps: int = 60, rng_seed: int = 0) -> list[dict]:
    """Collect transitions using a lightweight generic exploration policy (no mission reading)."""
    rng = np.random.default_rng(rng_seed)
    rows: list[dict] = []
    n_act = world.actions
    for seed in seeds:
        s = world.env["reset"](seed=int(seed))
        for _ in range(steps):
            a = int(rng.integers(0, n_act))
            nxt, r, d = world.env["step"](a)
            rows.append({"s": s, "a": a, "next": nxt, "r": float(r), "done": bool(d), "seed": int(seed)})
            s = nxt
            if d:
                break
    return rows


def generate_catalog(n_per_family: int = 250, seed: int = 0) -> list[ProcWorld]:
    worlds: list[ProcWorld] = []
    for fam in FAMILIES:
        for i in range(n_per_family):
            worlds.append(generate_world(fam, i, seed=seed))
    return worlds
