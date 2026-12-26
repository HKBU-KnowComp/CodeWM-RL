"""Seed ranges from configs/split.yaml meta.seed_policy.

Fit and fresh are the two disjoint halves of one split. Callers must not
invent seeds outside that range (the old `seed + 777` pattern did).
"""

from __future__ import annotations

SPLIT_RANGES = {
    "coldstart": (0, 79),
    "rl": (80, 159),
    "test": (160, 255),
}


def seed_halves(split: str) -> tuple[list[int], list[int]]:
    if split not in SPLIT_RANGES:
        raise KeyError(f"unknown split {split!r}; expected one of {sorted(SPLIT_RANGES)}")
    lo, hi = SPLIT_RANGES[split]
    seeds = list(range(lo, hi + 1))
    mid = len(seeds) // 2
    return seeds[:mid], seeds[mid:]
