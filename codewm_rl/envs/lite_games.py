"""Open pixel stand-ins for Atari / Crafter / Minecraft (no ROMs, no MineRL).

Same contract as DreamerV3 games: uint8 image, discrete actions, dense-ish reward.
These are *protocol* toys, not ALE/Minecraft bit-matches.
"""

from __future__ import annotations

import numpy as np


def _paint(grid: np.ndarray, size: int) -> np.ndarray:
    gh, gw = grid.shape[:2]
    cell = size // max(gh, gw)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = (16, 16, 20)
    for y in range(gh):
        for x in range(gw):
            img[y * cell : (y + 1) * cell, x * cell : (x + 1) * cell] = grid[y, x]
    return img


class LitePong:
    """Catch-style pong (Atari Pong stand-in). Actions: left / stay / right."""

    def __init__(self, size: int = 64, width: int = 8, height: int = 8, seed: int = 0):
        self.size = size
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.bx = int(self.rng.integers(0, self.w))
        self.by = 0
        self.px = self.w // 2
        self.t = 0
        self.done = False
        return self._obs()

    def step(self, action: int):
        if int(action) == 0:
            self.px = max(0, self.px - 1)
        elif int(action) == 2:
            self.px = min(self.w - 1, self.px + 1)
        self.by += 1
        self.t += 1
        r = 0.0
        if self.by >= self.h - 1:
            r = 1.0 if self.px == self.bx else -1.0
            self.done = True
        if self.t >= 24:
            self.done = True
        return self._obs(), r, self.done, {}

    def _obs(self) -> dict:
        grid = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        grid[:] = (20, 20, 28)
        grid[self.by, self.bx] = (220, 60, 50)
        grid[self.h - 1, self.px] = (50, 140, 230)
        img = _paint(grid, self.size)
        return {"image": img, "ball_x": self.bx, "ball_y": self.by, "paddle_x": self.px}


class LiteBreakout:
    """One-row breakout (Atari Breakout stand-in)."""

    def __init__(self, size: int = 64, width: int = 8, seed: int = 0):
        self.size = size
        self.w = width
        self.h = 8
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.bricks = np.ones(self.w, dtype=np.int32)
        self.bx = int(self.rng.integers(0, self.w))
        self.by = 2
        self.vy = 1
        self.px = self.w // 2
        self.t = 0
        self.done = False
        return self._obs()

    def step(self, action: int):
        if int(action) == 0:
            self.px = max(0, self.px - 1)
        elif int(action) == 2:
            self.px = min(self.w - 1, self.px + 1)
        self.by += self.vy
        r = 0.0
        if self.by <= 0:
            if self.bricks[self.bx]:
                self.bricks[self.bx] = 0
                r = 1.0
                self.vy = 1
            else:
                self.vy = 1
        if self.by >= self.h - 1:
            if self.px == self.bx:
                self.vy = -1
                self.by = self.h - 2
            else:
                self.done = True
                r = -1.0
        self.t += 1
        if int(self.bricks.sum()) == 0 or self.t >= 40:
            self.done = True
            if int(self.bricks.sum()) == 0:
                r += 2.0
        return self._obs(), r, self.done, {}

    def _obs(self) -> dict:
        grid = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        grid[:] = (18, 18, 22)
        grid[0, self.bricks > 0] = (80, 200, 90)
        if 0 <= self.by < self.h:
            grid[self.by, self.bx] = (230, 220, 40)
        grid[self.h - 1, self.px] = (50, 140, 230)
        return {"image": _paint(grid, self.size)}


class LiteCraft:
    """Tiny gather/craft grid (Crafter / Minecraft-wood stand-in)."""

    ACTIONS = ("up", "down", "left", "right", "collect", "craft")

    def __init__(self, size: int = 64, n: int = 8, seed: int = 0, max_steps: int = 80):
        self.size = size
        self.n = n
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.ax = self.n // 2
        self.ay = self.n // 2
        self.wood = np.zeros((self.n, self.n), dtype=np.uint8)
        self.stone = np.zeros((self.n, self.n), dtype=np.uint8)
        for _ in range(6):
            self.wood[self.rng.integers(0, self.n), self.rng.integers(0, self.n)] = 1
        for _ in range(4):
            self.stone[self.rng.integers(0, self.n), self.rng.integers(0, self.n)] = 1
        self.inv_wood = 0
        self.inv_stone = 0
        self.table = 0
        self.t = 0
        self.done = False
        return self._obs()

    def step(self, action: int):
        name = self.ACTIONS[int(action) % len(self.ACTIONS)]
        if name == "up":
            self.ay = max(0, self.ay - 1)
        elif name == "down":
            self.ay = min(self.n - 1, self.ay + 1)
        elif name == "left":
            self.ax = max(0, self.ax - 1)
        elif name == "right":
            self.ax = min(self.n - 1, self.ax + 1)
        elif name == "collect":
            if self.wood[self.ay, self.ax]:
                self.wood[self.ay, self.ax] = 0
                self.inv_wood += 1
            if self.stone[self.ay, self.ax]:
                self.stone[self.ay, self.ax] = 0
                self.inv_stone += 1
        elif name == "craft" and self.inv_wood >= 2 and self.table == 0:
            self.inv_wood -= 2
            self.table = 1
        self.t += 1
        r = 0.15 * self.inv_wood + 0.1 * self.inv_stone + 2.0 * self.table
        self.done = self.t >= self.max_steps or self.table == 1
        return self._obs(), float(r if self.done else 0.0), self.done, {"table": self.table}

    def _obs(self) -> dict:
        grid = np.zeros((self.n, self.n, 3), dtype=np.uint8)
        grid[:] = (34, 90, 40)
        grid[self.wood > 0] = (40, 140, 50)
        grid[self.stone > 0] = (110, 110, 120)
        grid[self.ay, self.ax] = (230, 200, 40)
        img = _paint(grid, self.size)
        return {"image": img, "inv_wood": self.inv_wood, "table": self.table}


LITE_GAMES = {
    "lite_pong": LitePong,
    "lite_breakout": LiteBreakout,
    "lite_craft": LiteCraft,
}
