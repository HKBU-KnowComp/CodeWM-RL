"""Event-seeking data policy for MiniGrid v2 states (data-v2).

Uniform random actions almost never pick up a key, unlock a door or reach the
goal in the larger rooms, so neither T_fit nor T_fresh exercises those rules and
the gate cannot tell a model that handles them from one that does not. This
policy reads only the v2 state (grid, x, y, dir, carrying) and mixes random
actions with walking to a randomly chosen interesting cell and acting on it.
It is the same for T_fit and T_fresh; it never sees the reference dynamics.

events-v2 adds the two events the mission environments score: the done action
in front of an object (GoToDoor, GoToObject), and dropping a carried object on
an empty cell next to another object (PutNear). It still ignores the mission,
so right-target and wrong-target events both occur.

events-v3 adds what scoring against an episode-initial position needs (GoToObject,
PutNear score the target's starting cell even after it was picked up or a box
was opened): the policy remembers cells where an object vanished from objects
and often walks back to face one and tries done, or drops next to it; its
random actions skip toggle and done so that episodes last long enough for
that. It uses only the state history, never the mission.
"""

from __future__ import annotations

from collections import deque

DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE, DONE = 0, 1, 2, 3, 4, 5, 6
PASSABLE = set(".dG")
TARGETS = set("KBODXGd")
OBJECTS = set("KBODXd")
POLICY_VERSION = "events-v1"
POLICY_VERSION_2 = "events-v2"
POLICY_VERSION_3 = "events-v3"
LATER = (POLICY_VERSION_2, POLICY_VERSION_3)


def _cell(grid, x, y):
    if 0 <= y < len(grid) and 0 <= x < len(grid[y]):
        return grid[y][x]
    return "#"


def _bfs(grid, start, goals):
    """Shortest path over passable cells from start to any cell in goals."""
    prev = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur in goals:
            path = []
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            return path[::-1]
        for dx, dy in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt not in prev and _cell(grid, *nxt) in PASSABLE:
                prev[nxt] = cur
                queue.append(nxt)
    return None


def _turn_to(dir_now: int, want: int) -> int:
    return RIGHT if (dir_now + 1) % 4 == want else LEFT


def _drop_cells(grid, x, y):
    """Empty cells next to (8-neighbourhood) an object, other than the agent's own cell."""
    out = []
    for cy, row in enumerate(grid):
        for cx, ch in enumerate(row):
            if ch != "." or (cx, cy) == (x, y):
                continue
            if any(_cell(grid, cx + dx, cy + dy) in OBJECTS for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                out.append((cx, cy))
    return out


class EventPolicy:
    def __init__(self, rng, n_actions: int, eps: float = 0.25, version: str = POLICY_VERSION):
        self.rng = rng
        self.n_actions = n_actions
        self.eps = eps
        self.version = version
        self.target = None
        self.drop = False
        self.ghost = False
        self.ghosts: list = []
        self.prev_objects = None

    def reset(self) -> None:
        self.target = None
        self.drop = False
        self.ghost = False
        self.ghosts = []
        self.prev_objects = None

    def _track(self, s) -> None:
        objs = s.get("objects")
        if self.prev_objects is not None and objs is not None:
            now = {(o["x"], o["y"]) for o in objs}
            for o in self.prev_objects:
                if (o["x"], o["y"]) not in now and (o["x"], o["y"]) not in self.ghosts:
                    self.ghosts.append((o["x"], o["y"]))
        self.prev_objects = objs

    def _pick_ghost(self, s):
        gx, gy = self.ghosts[int(self.rng.integers(0, len(self.ghosts)))]
        grid = s["grid"]
        if s.get("carrying", "none") != "none" and self.rng.random() < 0.5:
            cells = [(gx + dx, gy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                     if _cell(grid, gx + dx, gy + dy) == "." and (gx + dx, gy + dy) != (int(s["x"]), int(s["y"]))]
            if cells:
                self.drop = True
                return cells[int(self.rng.integers(0, len(cells)))]
        self.ghost = True
        return gx, gy

    def _pick_target(self, s):
        grid = s["grid"]
        self.drop = False
        self.ghost = False
        if self.version == POLICY_VERSION_3 and self.ghosts and self.rng.random() < 0.7:
            return self._pick_ghost(s)
        if self.version in LATER and s.get("carrying", "none") != "none" and self.rng.random() < 0.5:
            cells = _drop_cells(grid, int(s["x"]), int(s["y"]))
            if cells:
                self.drop = True
                return cells[int(self.rng.integers(0, len(cells)))]
        cells = [(x, y) for y, row in enumerate(grid) for x, ch in enumerate(row) if ch in TARGETS]
        if not cells:
            return None
        return cells[int(self.rng.integers(0, len(cells)))]

    def _valid(self, grid) -> bool:
        if self.target is None:
            return False
        if self.ghost:
            return True
        return _cell(grid, *self.target) in ("." if self.drop else TARGETS)

    def __call__(self, s: dict) -> int:
        grid, x, y, d = s["grid"], int(s["x"]), int(s["y"]), int(s["dir"]) % 4
        if self.version == POLICY_VERSION_3:
            self._track(s)
        if self.rng.random() < self.eps:
            # events-v3 keeps random actions away from toggle and done, which end some episodes at once.
            high = min(self.n_actions, TOGGLE) if self.version == POLICY_VERSION_3 else self.n_actions
            return int(self.rng.integers(0, high))
        if not self._valid(grid):
            self.target = self._pick_target(s)
        if self.target is None:
            return int(self.rng.integers(0, self.n_actions))
        tx, ty = self.target
        fx, fy = x + DIRS[d][0], y + DIRS[d][1]
        if (fx, fy) == (tx, ty):
            ch = _cell(grid, tx, ty)
            self.target = None
            if self.drop:
                return DROP
            if self.ghost:
                return DONE if self.n_actions > DONE else TOGGLE
            if self.version in LATER and self.n_actions > DONE and self.rng.random() < 1 / 3:
                return DONE
            if ch in "KBO":
                return PICKUP if s.get("carrying", "none") == "none" else TOGGLE if ch == "O" else DROP
            if ch in "DXd":
                return TOGGLE if ch != "d" or self.rng.random() < 0.5 else FORWARD
            return FORWARD
        adj = {(tx + dx, ty + dy) for dx, dy in DIRS}
        path = _bfs(grid, (x, y), adj)
        if path is None:
            self.target = None
            return int(self.rng.integers(0, self.n_actions))
        if len(path) == 1:
            want = DIRS.index((tx - x, ty - y))
            return _turn_to(d, want)
        nx, ny = path[1]
        want = DIRS.index((nx - x, ny - y))
        return FORWARD if want == d else _turn_to(d, want)


def collect_events(env, rng, seeds, max_steps, eps: float = 0.25, version: str = POLICY_VERSION):
    """Like schema.collect_seeded, but actions come from EventPolicy."""
    traj = []
    policy = EventPolicy(rng, env["actions"], eps, version)
    for seed in seeds:
        s = env["reset"](seed=int(seed))
        policy.reset()
        for _ in range(max_steps):
            a = policy(s)
            ns, r, done = env["step"](a)
            traj.append({"s": dict(s), "a": int(a), "next": dict(ns), "r": float(r), "done": bool(done),
                         "seed": int(seed)})
            s = ns
            if done:
                break
    return traj
