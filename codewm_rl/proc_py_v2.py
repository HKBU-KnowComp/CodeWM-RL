"""Compositional, continuous-ODE, and integer-encoded procedural Python worlds (v2).

Extends `codewm_rl/proc_py_worlds.py` (`proc-py-v1`) with 3 high-diversity
mechanism families specifically designed to prevent template memorization and
cover real cross-domain benchmarks (CWMB continuous physics, tabular/bit-packed
RL, and arbitrary-schema compositional gridworlds):

  7. `cont_ode`      : continuous-state discrete-action physics ODEs
                       (cart_slide, hill_car, thruster_2d) verified with kind="cont"
  8. `encoded_state` : single-integer / mixed-radix packed state worlds
                       (cliff_index, radix_delivery) with permuted action IDs
  9. `comp_grid`     : orthogonal combinator gridworlds sampling independent
                       (movement law x action permutation x schema names x
                        entity mechanics x outcome/memory/language law)

All worlds execute via their own exact `StateModel` + `OutcomeModel` code and
pass `BANNED_SUBSTRINGS` leakage checks.
"""

from __future__ import annotations

import math
import random
from typing import Any

from codewm_rl.proc_py_worlds import (
    BANNED_SUBSTRINGS,
    FAMILIES as FAMILIES_V1,
    ProcWorld,
    _build_env_from_code,
    generate_world as generate_world_v1,
)

PROC_PY_V2_VERSION = "proc-py-v2.1"
FAMILIES_V2: tuple[str, ...] = ("cont_ode", "encoded_state", "comp_grid", "dual_obj_grid")
ALL_FAMILIES: tuple[str, ...] = FAMILIES_V1 + FAMILIES_V2


def _build_world(
    *,
    family: str,
    variant: str,
    world_id: str,
    spec: str,
    actions: int,
    state_code: str,
    outcome_code: str,
    init_fn,
    max_steps: int,
    kind: str = "disc",
    tags: list[str] | None = None,
) -> ProcWorld:
    def _init_from_rng(r: random.Random) -> dict[str, Any]:
        return init_fn(r.randrange(1 << 30))

    pw = _build_env_from_code(
        world_id=world_id,
        family=family,
        spec=spec,
        actions=actions,
        init_fn=_init_from_rng,
        state_code=state_code,
        outcome_code=outcome_code,
    )
    pw.env["state_kind"] = kind
    pw.env["variant"] = variant
    pw.env["max_steps"] = max_steps
    return pw


# ---------------------------------------------------------------------------
# Family 7: cont_ode (Continuous physics ODEs with discrete actions)
# ---------------------------------------------------------------------------

def _gen_cont_cart_slide(rng: random.Random, seed: int) -> ProcWorld:
    key_sets = [
        ("o0", "o1", "o2", "o3"),
        ("x", "vx", "ang", "vang"),
        ("p0", "p1", "p2", "p3"),
    ]
    k0, k1, k2, k3 = rng.choice(key_sets)
    n_act = rng.choice([2, 3])
    dt = rng.choice([0.02, 0.025, 0.04, 0.05])
    force = rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])
    grav = rng.choice([6.0, 8.0, 9.8, 12.0])
    drag = rng.choice([0.0, 0.05, 0.1, 0.15])
    coup = rng.choice([0.5, 0.75, 1.0, 1.25])
    x_lim = rng.choice([2.0, 2.4, 3.0])
    a_lim = rng.choice([0.16, 0.2, 0.25, 0.3, 0.35])
    max_t = rng.randint(45, 75)
    # Randomize action-to-direction map
    if n_act == 2:
        dirs = [-1.0, 1.0]
        rng.shuffle(dirs)
        act_map = {0: dirs[0], 1: dirs[1]}
    else:
        dirs = [-1.0, 0.0, 1.0]
        rng.shuffle(dirs)
        act_map = {0: dirs[0], 1: dirs[1], 2: dirs[2]}
    opaque_spec = rng.random() < 0.55
    use_step = False if opaque_spec else rng.choice([True, False])
    use_sin = rng.choice([True, False])
    const_surv_reward = rng.choice([True, False])

    if use_sin:
        ang_acc_expr = f"{grav} * math.sin(a) - {coup} * u * math.cos(a)"
    else:
        ang_acc_expr = f"{grav} * a - {coup} * u"

    t_line = '        ns["t"] = s["t"] + 1\n' if use_step else ""
    t_term = f' or ns["t"] >= {max_t}' if use_step else ""

    state_code = f"""
import math

class StateModel:
    def predict_state(self, state, action):
        s = dict(state)
        u = {act_map!r}.get(int(action), 0.0) * {force}
        x, vx, a, va = float(s[{k0!r}]), float(s[{k1!r}]), float(s[{k2!r}]), float(s[{k3!r}])
        dt = {dt}
        x_acc = u - {drag} * vx
        a_acc = {ang_acc_expr}
        nx = x + dt * vx
        nvx = vx + dt * x_acc
        na = a + dt * va
        nva = va + dt * a_acc
        ns = {{{k0!r}: nx, {k1!r}: nvx, {k2!r}: na, {k3!r}: nva}}
{t_line}        return ns
"""
    if opaque_spec:
        failed_expr = f"abs(float(ns[{k2!r}])) > {a_lim}"
    else:
        failed_expr = f"abs(float(ns[{k0!r}])) > {x_lim} or abs(float(ns[{k2!r}])) > {a_lim}"
    ret_expr = "1.0, done" if const_surv_reward else "(0.0 if failed else 1.0), done"
    outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        ns = next_state
        failed = {failed_expr}
        done = bool(failed{t_term})
        return {ret_expr}
"""

    def init_fn(ep_seed: int) -> dict[str, Any]:
        r = random.Random(ep_seed * 131 + seed * 17 + 5)
        st: dict[str, Any] = {
            k0: round(r.uniform(-0.08, 0.08), 5),
            k1: round(r.uniform(-0.08, 0.08), 5),
            k2: round(r.uniform(-0.06, 0.06), 5),
            k3: round(r.uniform(-0.06, 0.06), 5),
        }
        if use_step:
            st["t"] = 0
        return st

    if opaque_spec:
        spec = (
            f"Continuous 4D control system with state keys {k0}, {k1}, {k2}, {k3}. "
            f"Action is a discrete integer in 0..{n_act - 1}. "
            "Transitions are deterministic. Reward and done are the environment's."
        )
    else:
        spec = (
            f"Continuous cart-pole-like system with state keys {k0}, {k1}, {k2}, {k3}"
            + (", t" if use_step else "")
            + f". Discrete actions 0..{n_act - 1} apply horizontal force. "
            f"Episode ends if |{k0}|>{x_lim} or |{k2}|>{a_lim}" + (f" or t>={max_t}." if use_step else ".")
        )
    return _build_world(
        family="cont_ode",
        variant="cart_slide",
        world_id=f"cont_ode_cart_{seed}",
        spec=spec,
        actions=n_act,
        state_code=state_code,
        outcome_code=outcome_code,
        init_fn=init_fn,
        max_steps=max_t,
        kind="cont",
    )


def _gen_cont_hill_car(rng: random.Random, seed: int) -> ProcWorld:
    kp, kv = rng.choice([("o0", "o1"), ("pos", "vel"), ("x", "v")])
    thrust = rng.choice([0.001, 0.0015, 0.002, 0.0025])
    grav = rng.choice([0.002, 0.0025, 0.003, 0.0035])
    freq = rng.choice([2.0, 2.5, 3.0, 3.5])
    use_cos = rng.choice([True, False])
    lo_x = rng.choice([-1.2, -1.0, -1.5])
    hi_x = rng.choice([0.6, 0.8, 1.0])
    goal_x = round(hi_x - rng.choice([0.1, 0.15, 0.2]), 2)
    v_lim = rng.choice([0.06, 0.07, 0.08, 0.1])
    dirs = [-1, 0, 1]
    rng.shuffle(dirs)
    act_map = {0: dirs[0], 1: dirs[1], 2: dirs[2]}
    trig = "math.cos" if use_cos else "math.sin"
    max_t = 70

    state_code = f"""
import math

class StateModel:
    def predict_state(self, state, action):
        p = float(state[{kp!r}])
        v = float(state[{kv!r}])
        u = {act_map!r}.get(int(action), 0)
        nv = v + u * {thrust} - {grav} * {trig}({freq} * p)
        nv = max(-{v_lim}, min({v_lim}, nv))
        np_ = p + nv
        if np_ < {lo_x}:
            np_ = {lo_x}
            if nv < 0.0:
                nv = 0.0
        elif np_ > {hi_x}:
            np_ = {hi_x}
        return {{{kp!r}: np_, {kv!r}: nv}}
"""
    outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        reached = float(next_state[{kp!r}]) >= {goal_x}
        return (0.0 if reached else -1.0), bool(reached)
"""

    def init_fn(ep_seed: int) -> dict[str, Any]:
        r = random.Random(ep_seed * 149 + seed * 29 + 11)
        return {
            kp: round(r.uniform(lo_x * 0.55, lo_x * 0.35), 5),
            kv: 0.0,
        }

    spec = (
        f"Continuous 1D hill-car with state keys {kp}, {kv} and 3 discrete thrust actions 0..2. "
        f"Position clamped to [{lo_x}, {hi_x}], velocity clamped to [-{v_lim}, {v_lim}]. "
        f"Goal is {kp} >= {goal_x}."
    )
    return _build_world(
        family="cont_ode",
        variant="hill_car",
        world_id=f"cont_ode_hill_{seed}",
        spec=spec,
        actions=3,
        state_code=state_code,
        outcome_code=outcome_code,
        init_fn=init_fn,
        max_steps=max_t,
        kind="cont",
    )


def _gen_cont_thruster_2d(rng: random.Random, seed: int) -> ProcWorld:
    kx, ky, kvx, kvy = rng.choice([("x", "y", "vx", "vy"), ("o0", "o1", "o2", "o3")])
    dt = rng.choice([0.1, 0.15, 0.2])
    thrust = rng.choice([0.4, 0.5, 0.6, 0.8])
    drag = rng.choice([0.85, 0.9, 0.95])
    bound = rng.choice([2.0, 3.0, 4.0])
    gx = round(rng.uniform(-bound * 0.6, bound * 0.6), 1)
    gy = round(rng.uniform(-bound * 0.6, bound * 0.6), 1)
    rad = rng.choice([0.4, 0.5, 0.6])
    max_t = rng.randint(35, 55)
    vecs = [(0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
    rng.shuffle(vecs)
    act_map = {i: vecs[i] for i in range(5)}

    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        x, y = float(state[{kx!r}]), float(state[{ky!r}])
        vx, vy = float(state[{kvx!r}]), float(state[{kvy!r}])
        ax, ay = {act_map!r}.get(int(action), (0.0, 0.0))
        nvx = vx * {drag} + ax * {thrust}
        nvy = vy * {drag} + ay * {thrust}
        nx = x + {dt} * nvx
        ny = y + {dt} * nvy
        if nx < -{bound}:
            nx, nvx = -{bound}, -0.5 * nvx
        elif nx > {bound}:
            nx, nvx = {bound}, -0.5 * nvx
        if ny < -{bound}:
            ny, nvy = -{bound}, -0.5 * nvy
        elif ny > {bound}:
            ny, nvy = {bound}, -0.5 * nvy
        return {{{kx!r}: nx, {ky!r}: ny, {kvx!r}: nvx, {kvy!r}: nvy, "t": int(state["t"]) + 1}}
"""
    outcome_code = f"""
import math

class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        dx = float(next_state[{kx!r}]) - {gx}
        dy = float(next_state[{ky!r}]) - {gy}
        hit = math.hypot(dx, dy) <= {rad}
        done = bool(hit or int(next_state["t"]) >= {max_t})
        return (5.0 if hit else -0.1), done
"""

    def init_fn(ep_seed: int) -> dict[str, Any]:
        r = random.Random(ep_seed * 163 + seed * 31 + 19)
        return {
            kx: round(r.uniform(-bound * 0.5, bound * 0.5), 4),
            ky: round(r.uniform(-bound * 0.5, bound * 0.5), 4),
            kvx: round(r.uniform(-0.2, 0.2), 4),
            kvy: round(r.uniform(-0.2, 0.2), 4),
            "t": 0,
        }

    spec = (
        f"2D bounded continuous thruster with state keys {kx}, {ky}, {kvx}, {kvy}, t. "
        f"5 discrete thrust actions 0..4; elastic walls at +/-{bound}; target circle near ({gx}, {gy}), max steps {max_t}."
    )
    return _build_world(
        family="cont_ode",
        variant="thruster_2d",
        world_id=f"cont_ode_thruster_{seed}",
        spec=spec,
        actions=5,
        state_code=state_code,
        outcome_code=outcome_code,
        init_fn=init_fn,
        max_steps=max_t,
        kind="cont",
    )


# ---------------------------------------------------------------------------
# Family 8: encoded_state (Single-integer & mixed-radix encoded worlds)
# ---------------------------------------------------------------------------

def _gen_encoded_cliff(rng: random.Random, seed: int) -> ProcWorld:
    h = rng.randint(4, 6)
    w = rng.randint(5, 9)
    sk = rng.choice(["s", "state", "idx"])
    cliff_row = rng.choice([0, h - 1])
    start_r, start_c = cliff_row, 0
    goal_r, goal_c = cliff_row, w - 1
    start_s = start_r * w + start_c
    goal_s = goal_r * w + goal_c
    cliff_set = sorted(cliff_row * w + c for c in range(1, w - 1))
    cliff_pen = rng.choice([-25.0, -50.0, -100.0])
    step_pen = rng.choice([-1.0, -0.5])
    goal_rew = rng.choice([0.0, 10.0])
    # Permute 4 cardinal directions
    deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    rng.shuffle(deltas)
    act_map = {i: deltas[i] for i in range(4)}
    max_t = 65

    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        s = int(state[{sk!r}])
        r, c = divmod(s, {w})
        dr, dc = {act_map!r}.get(int(action), (0, 0))
        nr = max(0, min({h - 1}, r + dr))
        nc = max(0, min({w - 1}, c + dc))
        ns = nr * {w} + nc
        if ns in {set(cliff_set)!r}:
            ns = {start_s}
        return {{{sk!r}: ns}}
"""
    outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        s = int(state[{sk!r}])
        r, c = divmod(s, {w})
        dr, dc = {act_map!r}.get(int(action), (0, 0))
        nr = max(0, min({h - 1}, r + dr))
        nc = max(0, min({w - 1}, c + dc))
        raw = nr * {w} + nc
        if raw in {set(cliff_set)!r}:
            return {cliff_pen}, False
        if int(next_state[{sk!r}]) == {goal_s}:
            return {goal_rew}, True
        return {step_pen}, False
"""

    def init_fn(ep_seed: int) -> dict[str, Any]:
        r = random.Random(ep_seed * 173 + seed * 23 + 3)
        # Start near start_s or random safe cell so T_fit explores cliff and goal
        if ep_seed % 3 == 0:
            return {sk: start_s}
        safe = [i for i in range(h * w) if i not in cliff_set and i != goal_s]
        return {sk: r.choice(safe)}

    spec = (
        f"Encoded {h}x{w} gridworld with single integer state {sk} = row*{w}+col in 0..{h * w - 1}. "
        f"4 discrete movement actions 0..3; hazard strip resets to start ({start_s}); goal is {goal_s}."
    )
    return _build_world(
        family="encoded_state",
        variant="cliff_index",
        world_id=f"enc_cliff_{seed}",
        spec=spec,
        actions=4,
        state_code=state_code,
        outcome_code=outcome_code,
        init_fn=init_fn,
        max_steps=max_t,
    )


def _gen_encoded_radix_delivery(rng: random.Random, seed: int) -> ProcWorld:
    # Mixed-radix state like Taxi: ((r * W + c) * (N_LOC + 1) + pkg) * N_LOC + dest
    h = rng.choice([3, 4])
    w = rng.choice([3, 4])
    sk = rng.choice(["s", "code"])
    locs = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]
    n_loc = 4
    # Pick 1 vertical barrier between (r, c) and (r, c+1)
    bar_r = rng.randint(0, h - 1)
    bar_c = rng.randint(0, w - 2)
    barriers = {(bar_r, bar_c, bar_r, bar_c + 1), (bar_r, bar_c + 1, bar_r, bar_c)}
    # Permute 6 actions: up, down, left, right, pickup, dropoff
    names = ["up", "down", "left", "right", "pick", "drop"]
    rng.shuffle(names)
    act_map = {i: names[i] for i in range(6)}
    bad_pen = rng.choice([-5.0, -10.0])
    win_rew = rng.choice([15.0, 20.0])
    max_t = 65

    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        v = int(state[{sk!r}])
        dest = v % {n_loc}
        v //= {n_loc}
        pkg = v % {n_loc + 1}
        v //= {n_loc + 1}
        c = v % {w}
        r = v // {w}
        act = {act_map!r}.get(int(action), "")
        locs = {locs!r}
        barriers = {barriers!r}
        nr, nc = r, c
        if act == "up":
            nr = max(0, r - 1)
        elif act == "down":
            nr = min({h - 1}, r + 1)
        elif act == "left":
            nc = max(0, c - 1)
        elif act == "right":
            nc = min({w - 1}, c + 1)
        if (r, c, nr, nc) in barriers:
            nr, nc = r, c
        npkg = pkg
        if act == "pick" and pkg < {n_loc} and (nr, nc) == locs[pkg]:
            npkg = {n_loc}
        elif act == "drop" and pkg == {n_loc} and (nr, nc) in locs:
            npkg = locs.index((nr, nc))
        ns = ((nr * {w} + nc) * {n_loc + 1} + npkg) * {n_loc} + dest
        return {{{sk!r}: ns}}
"""
    outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        v = int(state[{sk!r}])
        dest = v % {n_loc}
        v //= {n_loc}
        pkg = v % {n_loc + 1}
        v //= {n_loc + 1}
        c = v % {w}
        r = v // {w}
        act = {act_map!r}.get(int(action), "")
        locs = {locs!r}
        if act == "pick":
            if pkg < {n_loc} and (r, c) == locs[pkg]:
                return -1.0, False
            return {bad_pen}, False
        if act == "drop":
            if pkg == {n_loc} and (r, c) == locs[dest]:
                return {win_rew}, True
            if pkg == {n_loc} and (r, c) in locs:
                return -1.0, False
            return {bad_pen}, False
        return -1.0, False
"""

    def init_fn(ep_seed: int) -> dict[str, Any]:
        r = random.Random(ep_seed * 191 + seed * 37 + 7)
        rr = r.randrange(h)
        cc = r.randrange(w)
        pkg = r.randrange(n_loc)
        dest = r.choice([i for i in range(n_loc) if i != pkg])
        code = ((rr * w + cc) * (n_loc + 1) + pkg) * n_loc + dest
        return {sk: code}

    spec = (
        f"Mixed-radix encoded {h}x{w} delivery world. Single integer {sk} encodes (row, col, pkg_loc, dest_loc) "
        f"over 4 corner depots (pkg_loc=4 means carried). 6 discrete actions 0..5 (4 moves, pickup, dropoff)."
    )
    return _build_world(
        family="encoded_state",
        variant="radix_delivery",
        world_id=f"enc_radix_{seed}",
        spec=spec,
        actions=6,
        state_code=state_code,
        outcome_code=outcome_code,
        init_fn=init_fn,
        max_steps=max_t,
    )


# ---------------------------------------------------------------------------
# Family 9: comp_grid (True compositional combinator worlds)
# ---------------------------------------------------------------------------

def _gen_comp_grid(rng: random.Random, seed: int) -> ProcWorld:
    # Orthogonal axes sampled independently:
    move_law = rng.choice(["cardinal", "facing", "ice_slide"])
    mechanic = rng.choice(["key_door", "switch_gate", "portal", "gems_hazard"])
    outcome_law = rng.choice(["goal", "two_stage_latch", "lang_relative"])

    kx, ky = rng.choice([("x", "y"), ("ax", "ay"), ("px", "py"), ("cx", "cy"), ("col", "row")])
    gk = rng.choice(["grid", "board", "map"])
    tk = rng.choice(["t", "step"])
    wall_ch = rng.choice(["#", "W"])
    h = rng.randint(5, 7)
    w = rng.randint(5, 7)
    max_t = rng.randint(35, 55)

    # Action set & random permutation
    if move_law == "facing":
        base_acts = ["left", "right", "fwd"]
    else:
        base_acts = ["up", "down", "left", "right"]
    has_act_btn = mechanic in ("key_door", "switch_gate")
    if has_act_btn:
        base_acts.append("use")
    perm = list(base_acts)
    rng.shuffle(perm)
    act_map = {i: perm[i] for i in range(len(perm))}
    n_act = len(perm)

    # Color / label vocabulary (strictly disjoint from MiniGrid/BabyAI BANNED_SUBSTRINGS)
    colors = ["amber", "crimson", "cobalt", "jade"]
    rel_phrases = [
        ("east of", (1, 0), ["stand immediately east of the {c} beacon", "move one tile right of the {c} marker"]),
        ("west of", (-1, 0), ["stand immediately west of the {c} beacon", "stop one tile left of the {c} marker"]),
        ("north of", (0, -1), ["stand just above the {c} beacon", "halt north of the {c} marker"]),
        ("south of", (0, 1), ["stand just below the {c} beacon", "halt south of the {c} marker"]),
    ]

    # Build StateModel source cleanly from the composed axes
    if move_law == "cardinal":
        move_block = f"""
        dm = {{"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}}
        if act in dm:
            dx, dy = dm[act]
            tx, ty = x + dx, y + dy
            if 0 <= tx < len(g[0]) and 0 <= ty < len(g) and g[ty][tx] not in blocked:
                x, y = tx, ty
"""
    elif move_law == "ice_slide":
        move_block = f"""
        dm = {{"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}}
        if act in dm:
            dx, dy = dm[act]
            while True:
                tx, ty = x + dx, y + dy
                if not (0 <= tx < len(g[0]) and 0 <= ty < len(g)) or g[ty][tx] in blocked:
                    break
                x, y = tx, ty
                if g[y][x] in ("S", "G", "C", "L", "P", "Q", "K", "T", "*"):
                    break
"""
    else:  # facing
        move_block = f"""
        dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        if act == "left":
            d = (d - 1) % 4
        elif act == "right":
            d = (d + 1) % 4
        elif act == "fwd":
            dx, dy = dirs[d]
            tx, ty = x + dx, y + dy
            if 0 <= tx < len(g[0]) and 0 <= ty < len(g) and g[ty][tx] not in blocked:
                x, y = tx, ty
"""

    extra_state_init = ""
    extra_blocked = f'{{{wall_ch!r}}}'
    mech_block = ""
    extra_return = ""

    if mechanic == "key_door":
        extra_blocked = f'{{{wall_ch!r}, "X"}}'
        extra_state_init = '        has_key = int(s["has_key"])\n'
        if move_law == "facing":
            mech_block = """
        if act == "use":
            dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][d]
            fx, fy = x + dx, y + dy
            if 0 <= fx < len(g[0]) and 0 <= fy < len(g):
                if g[fy][fx] == "K" and has_key == 0:
                    g[fy] = g[fy][:fx] + "." + g[fy][fx + 1:]
                    has_key = 1
                elif g[fy][fx] == "X" and has_key == 1:
                    g[fy] = g[fy][:fx] + "d" + g[fy][fx + 1:]
"""
        else:
            mech_block = """
        if g[y][x] == "K" and has_key == 0:
            g[y] = g[y][:x] + "." + g[y][x + 1:]
            has_key = 1
        if act == "use" and has_key == 1:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                fx, fy = x + dx, y + dy
                if 0 <= fx < len(g[0]) and 0 <= fy < len(g) and g[fy][fx] == "X":
                    g[fy] = g[fy][:fx] + "d" + g[fy][fx + 1:]
"""
        extra_return = '        ns["has_key"] = has_key\n'
    elif mechanic == "switch_gate":
        extra_blocked = f'{{{wall_ch!r}, "Z"}}'
        extra_state_init = '        sw = int(s["sw"])\n'
        mech_block = """
        if act == "use" and g[y][x] == "T":
            sw = 1 - sw
            src, dst = ("Z", ".") if sw == 1 else (".", "Z")
            # Open all Z gates when sw becomes 1
            if sw == 1:
                g = [row.replace("Z", "z") for row in g]
            else:
                g = [row.replace("z", "Z") for row in g]
"""
        extra_return = '        ns["sw"] = sw\n'
    elif mechanic == "portal":
        mech_block = """
        if (x, y) != (ox, oy) and g[y][x] in ("P", "Q"):
            other = "Q" if g[y][x] == "P" else "P"
            found = None
            for yy, row in enumerate(g):
                xx = row.find(other)
                if xx != -1:
                    found = (xx, yy)
                    break
            if found is not None:
                x, y = found
"""
    else:  # gems_hazard
        extra_state_init = '        gems = int(s["gems"])\n'
        mech_block = """
        if g[y][x] == "*":
            g[y] = g[y][:x] + "." + g[y][x + 1:]
            gems += 1
"""
        extra_return = '        ns["gems"] = gems\n'

    dir_init = '        d = int(s["dir"])\n' if move_law == "facing" else ""
    dir_ret = '        ns["dir"] = d\n' if move_law == "facing" else ""

    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        s = state
        g = list(s[{gk!r}])
        x, y = int(s[{kx!r}]), int(s[{ky!r}])
        ox, oy = x, y
{dir_init}{extra_state_init}        act = {act_map!r}.get(int(action), "")
        blocked = {extra_blocked}
{move_block}{mech_block}
        ns = dict(s)
        ns[{kx!r}] = x
        ns[{ky!r}] = y
        ns[{gk!r}] = g
        ns[{tk!r}] = int(s[{tk!r}]) + 1
{dir_ret}{extra_return}        return ns
"""

    # Build OutcomeModel based on outcome_law
    haz_check = (
        f'        if next_state[{gk!r}][int(next_state[{ky!r}])][int(next_state[{kx!r}])] == "L":\n'
        f'            return -1.0, True\n'
        if mechanic == "gems_hazard"
        else ""
    )
    req_gems = 2 if mechanic == "gems_hazard" else 0
    gem_cond = f' and int(next_state["gems"]) >= {req_gems}' if mechanic == "gems_hazard" else ""

    if outcome_law == "goal":
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
{haz_check}        x, y = int(next_state[{kx!r}]), int(next_state[{ky!r}])
        if next_state[{gk!r}][y][x] == "G"{gem_cond}:
            return 1.0, True
        if int(next_state[{tk!r}]) >= {max_t}:
            return 0.0, True
        return 0.0, False
"""
    elif outcome_law == "two_stage_latch":
        outcome_code = f"""
class OutcomeModel:
    def reset(self, state):
        self.visited = False

    def predict_outcome(self, state, action, next_state):
        if not hasattr(self, "visited"):
            self.visited = False
{haz_check}        x, y = int(next_state[{kx!r}]), int(next_state[{ky!r}])
        cell = next_state[{gk!r}][y][x]
        if cell == "C":
            self.visited = True
        if cell == "G" and self.visited{gem_cond}:
            return 1.0, True
        if int(next_state[{tk!r}]) >= {max_t}:
            return 0.0, True
        return 0.0, False
"""
    else:  # lang_relative
        outcome_code = f"""
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
{haz_check}        x, y = int(next_state[{kx!r}]), int(next_state[{ky!r}])
        msg = str(next_state["task"]).lower()
        dx, dy = 0, 0
        if "east" in msg or "right" in msg:
            dx, dy = 1, 0
        elif "west" in msg or "left" in msg:
            dx, dy = -1, 0
        elif "north" in msg or "above" in msg:
            dx, dy = 0, -1
        elif "south" in msg or "below" in msg:
            dx, dy = 0, 1
        for obj in next_state["beacons"]:
            if obj["c"] in msg and x == obj["x"] + dx and y == obj["y"] + dy:
                return 1.0, True
        if int(next_state[{tk!r}]) >= {max_t}:
            return 0.0, True
        return 0.0, False
"""

    def init_fn(ep_seed: int) -> dict[str, Any]:
        r = random.Random(ep_seed * 211 + seed * 43 + 13)
        g = [[wall_ch if (yy in (0, h - 1) or xx in (0, w - 1)) else "." for xx in range(w)] for yy in range(h)]
        interior = [(xx, yy) for yy in range(1, h - 1) for xx in range(1, w - 1)]
        r.shuffle(interior)
        ax, ay = interior.pop()
        st: dict[str, Any] = {kx: ax, ky: ay, tk: 0}
        if move_law == "facing":
            st["dir"] = r.randrange(4)
        # Place mechanic tiles
        if mechanic == "key_door":
            st["has_key"] = 0
            kx_, ky_ = interior.pop()
            dx_, dy_ = interior.pop()
            g[ky_][kx_] = "K"
            g[dy_][dx_] = "X"
        elif mechanic == "switch_gate":
            st["sw"] = 0
            tx_, ty_ = interior.pop()
            zx_, zy_ = interior.pop()
            g[ty_][tx_] = "T"
            g[zy_][zx_] = "Z"
        elif mechanic == "portal":
            px_, py_ = interior.pop()
            qx_, qy_ = interior.pop()
            g[py_][px_] = "P"
            g[qy_][qx_] = "Q"
        else:
            st["gems"] = 0
            for _ in range(min(3, len(interior) - 3)):
                gx_, gy_ = interior.pop()
                g[gy_][gx_] = "*"
            lx_, ly_ = interior.pop()
            g[ly_][lx_] = "L"

        if move_law == "ice_slide" and len(interior) >= 3:
            sx_, sy_ = interior.pop()
            g[sy_][sx_] = "S"

        # Place outcome tiles/objects
        if outcome_law == "goal":
            gx_, gy_ = interior.pop()
            g[gy_][gx_] = "G"
        elif outcome_law == "two_stage_latch":
            cx_, cy_ = interior.pop()
            gx_, gy_ = interior.pop()
            g[cy_][cx_] = "C"
            g[gy_][gx_] = "G"
        else:
            # Place 2 colored beacons with interior neighbors so target cell is reachable
            cand = [p for p in interior if 2 <= p[0] <= w - 3 and 2 <= p[1] <= h - 3]
            if len(cand) < 2:
                cand = list(interior)
            r.shuffle(cand)
            chosen_colors = r.sample(colors, 2)
            beacons = []
            for ci, cc in enumerate(chosen_colors):
                bx_, by_ = cand[ci]
                g[by_][bx_] = "B"
                beacons.append({"c": cc, "x": bx_, "y": by_})
            beacons.sort(key=lambda o: (o["y"], o["x"], o["c"]))
            st["beacons"] = beacons
            rel_name, (rdx, rdy), tmpls = r.choice(rel_phrases)
            tgt_c = r.choice(chosen_colors)
            msg = r.choice(tmpls).format(c=tgt_c)
            low = msg.lower()
            for banned in BANNED_SUBSTRINGS:
                assert banned not in low, f"banned substring {banned!r} in {msg!r}"
            st["task"] = msg

        st[gk] = ["".join(row) for row in g]
        return st

    spec = (
        f"Compositional {w}x{h} gridworld ({move_law} movement, {mechanic} mechanic, {outcome_law} objective). "
        f"Discrete actions 0..{n_act - 1}. Grid stored in {gk!r}, position ({kx}, {ky}), step counter {tk!r}. "
        f"Wall={wall_ch!r}, empty='.'. Max steps {max_t}."
    )
    return _build_world(
        family="comp_grid",
        variant=f"{move_law}_{mechanic}_{outcome_law}",
        world_id=f"comp_{move_law}_{mechanic}_{outcome_law}_{seed}",
        spec=spec,
        actions=n_act,
        state_code=state_code,
        outcome_code=outcome_code,
        init_fn=init_fn,
        max_steps=max_t,
        tags=["comp_grid", move_law, mechanic, outcome_law],
    )


def _gen_dual_obj_grid(rng: random.Random, seed: int) -> ProcWorld:
    """Dual grid+objects interactive worlds: heading, pickup, drop, toggle (open/close/unlock)."""
    w = rng.choice([5, 6, 7])
    h = rng.choice([5, 6, 7])
    max_t = rng.choice([45, 60, 75])
    # Randomized action indices for (left, right, forward, pickup, drop, toggle[, noop])
    n_act = rng.choice([6, 7])
    perm = list(range(n_act))
    rng.shuffle(perm)
    a_left, a_right, a_fwd, a_pick, a_drop, a_tog = perm[:6]

    # Pickable item types and single-char grid codes (varied across worlds)
    item_sets = [
        {"key": "K", "orb": "O", "crate": "C"},
        {"key": "K", "token": "T", "chest": "X"},
        {"key": "K", "gem": "G", "pack": "P"},
    ]
    imap = rng.choice(item_sets)
    pick_types = list(imap.keys())
    non_key_types = [t for t in pick_types if t != "key"]
    colors = ["amber", "cobalt", "crimson", "jade", "violet", "silver"]
    consume_key = rng.choice([False, True])
    objective = rng.choice(["pickup_target", "open_order", "place_adjacent", "reach_next_to"])

    state_code = f"""
class StateModel:
    def predict_state(self, state, action):
        ns = {{
            'x': int(state['x']),
            'y': int(state['y']),
            'dir': int(state['dir']),
            'carrying': str(state['carrying']),
            'grid': list(state['grid']),
            'objects': [dict(o) for o in state['objects']],
            'task': str(state['task']),
            'step': int(state['step']) + 1,
            'max_steps': int(state['max_steps']),
        }}
        dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        ch_map = {imap!r}
        grid = [list(r) for r in ns['grid']]
        objs = ns['objects']
        x, y, d = ns['x'], ns['y'], ns['dir']
        dx, dy = dirs[d]
        fx, fy = x + dx, y + dy
        h_g, w_g = len(grid), len(grid[0])

        def _find_obj(px, py):
            for idx, o in enumerate(objs):
                if o['x'] == px and o['y'] == py:
                    return idx, o
            return -1, None

        if action == {a_left}:
            ns['dir'] = (d - 1) % 4
        elif action == {a_right}:
            ns['dir'] = (d + 1) % 4
        elif action == {a_fwd}:
            if 0 <= fy < h_g and 0 <= fx < w_g and grid[fy][fx] in ('.', 'd'):
                ns['x'], ns['y'] = fx, fy
        elif action == {a_pick}:
            if ns['carrying'] == 'none' and 0 <= fy < h_g and 0 <= fx < w_g:
                idx, obj = _find_obj(fx, fy)
                if obj is not None and obj['t'] in ch_map:
                    objs.pop(idx)
                    grid[fy][fx] = '.'
                    ns['carrying'] = obj['t'] + '_' + obj['c']
        elif action == {a_drop}:
            if ns['carrying'] != 'none' and 0 <= fy < h_g and 0 <= fx < w_g and grid[fy][fx] == '.':
                t_name, c_name = ns['carrying'].split('_', 1)
                if t_name in ch_map:
                    objs.append({{'t': t_name, 'c': c_name, 'x': fx, 'y': fy}})
                    objs.sort(key=lambda o: (o['y'], o['x'], o['t'], o['c']))
                    grid[fy][fx] = ch_map[t_name]
                    ns['carrying'] = 'none'
        elif action == {a_tog}:
            if 0 <= fy < h_g and 0 <= fx < w_g:
                idx, obj = _find_obj(fx, fy)
                if obj is not None and obj['t'] == 'portal':
                    st = obj.get('state', 'closed')
                    if st == 'closed':
                        obj['state'] = 'open'
                        grid[fy][fx] = 'd'
                    elif st == 'open':
                        obj['state'] = 'closed'
                        grid[fy][fx] = 'D'
                    elif st == 'locked' and ns['carrying'] == 'key_' + obj['c']:
                        obj['state'] = 'open'
                        grid[fy][fx] = 'd'
                        if {consume_key!r}:
                            ns['carrying'] = 'none'

        ns['grid'] = [''.join(r) for r in grid]
        return ns
""".strip()

    if objective == "pickup_target":
        outcome_code = """
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        toks = next_state['task'].lower().replace(',', '').replace('.', '').split()
        colors = ('amber', 'cobalt', 'crimson', 'jade', 'violet', 'silver')
        types = ('key', 'orb', 'crate', 'token', 'chest', 'gem', 'pack')
        tc = next((w for w in toks if w in colors), '')
        tt = next((w for w in toks if w in types), '')
        won = next_state['carrying'] == (tt + '_' + tc)
        done = won or (next_state['step'] >= next_state['max_steps'])
        rew = round(1.0 - 0.9 * (next_state['step'] / max(1, next_state['max_steps'])), 6) if won else 0.0
        return rew, done
""".strip()
    elif objective == "open_order":
        outcome_code = """
class OutcomeModel:
    def reset(self, state):
        self.first_done = False

    def predict_outcome(self, state, action, next_state):
        if not hasattr(self, 'first_done'):
            self.first_done = False
        task = next_state['task'].lower().replace(',', '').replace('.', '')
        toks = task.split()
        colors = ('amber', 'cobalt', 'crimson', 'jade', 'violet', 'silver')
        found = [w for w in toks if w in colors]
        if len(found) >= 2:
            if task.startswith('before ') or ' only after ' in task:
                c1, c2 = found[1], found[0]
            else:
                c1, c2 = found[0], found[1]
        else:
            c1, c2 = '', ''

        def _is_open(objs, col):
            return any(o.get('t') == 'portal' and o.get('c') == col and o.get('state') == 'open' for o in objs)

        was1 = _is_open(state['objects'], c1)
        now1 = _is_open(next_state['objects'], c1)
        was2 = _is_open(state['objects'], c2)
        now2 = _is_open(next_state['objects'], c2)
        if now1 and not was1:
            self.first_done = True
        won = bool(self.first_done and now2 and not was2)
        done = won or (next_state['step'] >= next_state['max_steps'])
        rew = round(1.0 - 0.9 * (next_state['step'] / max(1, next_state['max_steps'])), 6) if won else 0.0
        return rew, done
""".strip()
    elif objective == "place_adjacent":
        outcome_code = """
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        toks = next_state['task'].lower().replace(',', '').replace('.', '').split()
        colors = ('amber', 'cobalt', 'crimson', 'jade', 'violet', 'silver')
        types = ('key', 'orb', 'crate', 'token', 'chest', 'gem', 'pack')
        pairs = []
        for i in range(len(toks) - 1):
            if toks[i] in colors and toks[i + 1] in types:
                pairs.append((toks[i], toks[i + 1]))
        won = False
        if len(pairs) >= 2 and next_state['carrying'] == 'none' and state['carrying'] != 'none':
            (c1, t1), (c2, t2) = pairs[0], pairs[1]
            o1s = [o for o in next_state['objects'] if o['t'] == t1 and o['c'] == c1]
            o2s = [o for o in next_state['objects'] if o['t'] == t2 and o['c'] == c2]
            for a in o1s:
                for b in o2s:
                    if abs(a['x'] - b['x']) + abs(a['y'] - b['y']) == 1:
                        won = True
        done = won or (next_state['step'] >= next_state['max_steps'])
        rew = round(1.0 - 0.9 * (next_state['step'] / max(1, next_state['max_steps'])), 6) if won else 0.0
        return rew, done
""".strip()
    else:  # reach_next_to
        outcome_code = """
class OutcomeModel:
    def predict_outcome(self, state, action, next_state):
        toks = next_state['task'].lower().replace(',', '').replace('.', '').split()
        colors = ('amber', 'cobalt', 'crimson', 'jade', 'violet', 'silver')
        types = ('key', 'orb', 'crate', 'token', 'chest', 'gem', 'pack')
        tc = next((w for w in toks if w in colors), '')
        tt = next((w for w in toks if w in types), '')
        won = any(
            o['t'] == tt and o['c'] == tc
            and abs(o['x'] - next_state['x']) + abs(o['y'] - next_state['y']) == 1
            for o in next_state['objects']
        )
        done = won or (next_state['step'] >= next_state['max_steps'])
        rew = round(1.0 - 0.9 * (next_state['step'] / max(1, next_state['max_steps'])), 6) if won else 0.0
        return rew, done
""".strip()

    def init_fn(s_seed: int) -> dict[str, Any]:
        r = random.Random(s_seed)
        g = [["#" if (x == 0 or y == 0 or x == w - 1 or y == h - 1) else "." for x in range(w)] for y in range(h)]
        cells = [(x, y) for y in range(1, h - 1) for x in range(1, w - 1)]
        r.shuffle(cells)
        ax, ay = cells.pop()
        adir = r.randrange(4)
        objs: list[dict[str, Any]] = []

        # Place 2 doors (1 closed, 1 locked or closed) + matching key + 2 other pickable items
        chosen_cols = r.sample(colors, 4)
        d1x, d1y = cells.pop()
        d2x, d2y = cells.pop()
        d2_state = r.choice(["closed", "locked"])
        g[d1y][d1x] = "D"
        g[d2y][d2x] = "L" if d2_state == "locked" else "D"
        objs.append({"t": "portal", "c": chosen_cols[0], "x": d1x, "y": d1y, "state": "closed"})
        objs.append({"t": "portal", "c": chosen_cols[1], "x": d2x, "y": d2y, "state": d2_state})

        kx, ky = cells.pop()
        g[ky][kx] = imap["key"]
        objs.append({"t": "key", "c": chosen_cols[1], "x": kx, "y": ky})

        i1_t, i2_t = non_key_types[0], non_key_types[1]
        i1x, i1y = cells.pop()
        i2x, i2y = cells.pop()
        g[i1y][i1x] = imap[i1_t]
        g[i2y][i2x] = imap[i2_t]
        objs.append({"t": i1_t, "c": chosen_cols[2], "x": i1x, "y": i1y})
        objs.append({"t": i2_t, "c": chosen_cols[3], "x": i2x, "y": i2y})
        objs.sort(key=lambda o: (o["y"], o["x"], o["t"], o["c"]))

        if objective == "pickup_target":
            tgt_c, tgt_t = r.choice([(chosen_cols[1], "key"), (chosen_cols[2], i1_t), (chosen_cols[3], i2_t)])
            msg = r.choice([
                f"acquire the {tgt_c} {tgt_t}",
                f"hold the {tgt_c} {tgt_t}",
                f"collect the {tgt_c} {tgt_t}",
            ])
        elif objective == "open_order":
            c1, c2 = chosen_cols[0], chosen_cols[1]
            if r.random() < 0.5:
                c1, c2 = c2, c1
            msg = r.choice([
                f"unlatch the {c1} portal first, afterwards unlatch the {c2} portal",
                f"unlatch the {c2} portal only after unlatching the {c1} portal",
                f"before unlatching the {c2} portal, unlatch the {c1} portal",
            ])
        elif objective == "place_adjacent":
            msg = r.choice([
                f"place the {chosen_cols[2]} {i1_t} beside the {chosen_cols[3]} {i2_t}",
                f"set the {chosen_cols[2]} {i1_t} adjacent to the {chosen_cols[3]} {i2_t}",
            ])
        else:
            tgt_c, tgt_t = r.choice([(chosen_cols[2], i1_t), (chosen_cols[3], i2_t)])
            msg = r.choice([
                f"approach the {tgt_c} {tgt_t}",
                f"reach beside the {tgt_c} {tgt_t}",
            ])

        low = msg.lower()
        for banned in BANNED_SUBSTRINGS:
            assert banned not in low, f"banned substring {banned!r} in {msg!r}"

        return {
            "x": ax,
            "y": ay,
            "dir": adir,
            "carrying": "none",
            "grid": ["".join(row) for row in g],
            "objects": objs,
            "task": msg,
            "step": 0,
            "max_steps": max_t,
        }

    spec = (
        f"Dual-representation {w}x{h} interactive gridworld with synchronized `grid` and `objects` list. "
        f"Heading `dir` in 0..3 (0=right,1=down,2=left,3=up). Discrete actions 0..{n_act - 1} cover "
        f"turn left/right, forward, pickup, drop, and toggle (doors open/close/unlock). Max steps {max_t}."
    )
    return _build_world(
        family="dual_obj_grid",
        variant=f"{objective}_ck{int(consume_key)}",
        world_id=f"dual_obj_{objective}_{seed}",
        spec=spec,
        actions=n_act,
        state_code=state_code,
        outcome_code=outcome_code,
        init_fn=init_fn,
        max_steps=max_t,
        tags=["dual_obj_grid", objective],
    )


def sample_world_v2(family: str, seed: int) -> ProcWorld:
    rng = random.Random(seed * 100003 + (FAMILIES_V2.index(family) + 7) * 997)
    if family == "cont_ode":
        fn = rng.choice([_gen_cont_cart_slide, _gen_cont_hill_car, _gen_cont_thruster_2d])
        return fn(rng, seed)
    if family == "encoded_state":
        fn = rng.choice([_gen_encoded_cliff, _gen_encoded_radix_delivery])
        return fn(rng, seed)
    if family == "comp_grid":
        return _gen_comp_grid(rng, seed)
    if family == "dual_obj_grid":
        return _gen_dual_obj_grid(rng, seed)
    raise ValueError(f"unknown v2 family: {family!r}")


def generate_world_any(family: str, idx: int, seed: int = 0) -> ProcWorld:
    if family in FAMILIES_V1:
        return generate_world_v1(family, idx, seed=seed)
    return sample_world_v2(family, seed * 1000003 + idx)
