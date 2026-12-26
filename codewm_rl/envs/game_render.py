"""Render game states to small frames for vision-native code generation."""

from __future__ import annotations

import math

import numpy as np

W = H = 8
BG = (16, 16, 22)
RED = (220, 60, 50)
BLUE = (50, 140, 230)
GREEN = (70, 200, 90)
GREY = (90, 90, 100)


def _grid(size: int) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = BG
    return img


def _cell(img, x, y, color, size, w=1):
    c = size / W
    x0, y0 = int(x * c), int(y * c)
    img[y0:y0 + int(c * w), x0:x0 + int(c * w)] = color


def _rod(img, q, size, pivot=(0.5, 0.25), length=0.34):
    px, py = int(size * pivot[0]), int(size * pivot[1])
    L = size * length
    bx, by = int(px + L * math.sin(q)), int(py + L * math.cos(q))
    n = max(abs(bx - px), abs(by - py), 1)
    for t in np.linspace(0, 1, n):
        x, y = int(px + t * (bx - px)), int(py + t * (by - py))
        if 0 <= x < size and 0 <= y < size:
            img[y, x] = (200, 200, 210)
    for i in range(-2, 3):
        for j in range(-2, 3):
            if 0 <= bx + i < size and 0 <= by + j < size:
                img[by + j, bx + i] = RED


def render(game, s, size=64):
    img = _grid(size)
    if game in ("pong", "catch"):
        _cell(img, s["bx"], s["by"], RED, size)
        _cell(img, s["px"], H - 1, BLUE, size)
    elif game == "breakout":
        _cell(img, s["bx"], s["by"], RED, size)
        _cell(img, s["px"], H - 1, BLUE, size)
        for i in range(int(s["bricks"])):
            _cell(img, i, 0, GREEN, size)
    elif game == "snake":
        _cell(img, s["hx"], s["hy"], BLUE, size)
        _cell(img, s["fx"], s["fy"], GREEN, size)
    elif game == "freeway":
        _cell(img, 4, s["py"], BLUE, size)
        _cell(img, s["cx1"], s["y1"], RED, size)
        _cell(img, s["cx2"], s["y2"], RED, size)
    elif game == "invaders":
        _cell(img, s["sx"], H - 1, BLUE, size)
        _cell(img, s["sx2"], s["ey"], RED, size)
    elif game == "maze":
        _cell(img, s["ax"], s["ay"], BLUE, size)
        _cell(img, W - 1, H - 1, GREEN, size)
    elif game == "flappy":
        _cell(img, 0, s["y"], BLUE, size)
        for yy in range(max(0, int(s["gap"]) - 1), min(H, int(s["gap"]) + 2)):
            _cell(img, W - 1, yy, GREY, size)
    elif game == "bounce":
        y = int(np.clip(s["y"] * 8, 0, H - 1))
        _cell(img, W // 2, H - 1 - y, RED, size)
        _cell(img, W // 2, H - 1, GREY, size)
    elif game in ("pendulum", "duffing", "vanderpol", "spring"):
        if game == "spring":
            x = int(np.clip((s["q"] + 2) / 4 * (W - 1), 0, W - 1))
            _cell(img, x, H // 2, RED, size)
        else:
            _rod(img, s["q"], size)
    elif game in ("cartpole", "swingup"):
        _cell(img, W // 2, H - 1, BLUE, size)
        _rod(img, s.get("th", s.get("theta", 0.0)), size)
    elif game == "reacher":
        px, py = int(size * 0.5), int(size * 0.5)
        scale = size * 0.16
        x1, y1 = int(px + scale * math.cos(s["q1"])), int(py + scale * math.sin(s["q1"]))
        x2 = int(x1 + scale * math.cos(s["q1"] + s["q2"]))
        y2 = int(y1 + scale * math.sin(s["q1"] + s["q2"]))
        for (ax, ay, bx, by, col) in ((px, py, x1, y1, BLUE), (x1, y1, x2, y2, RED)):
            n = max(abs(bx - ax), abs(by - ay), 1)
            for t in np.linspace(0, 1, n):
                x, y = int(ax + t * (bx - ax)), int(ay + t * (by - ay))
                if 0 <= x < size and 0 <= y < size:
                    img[y, x] = col
    return img
