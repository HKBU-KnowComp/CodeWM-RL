"""Environments excluded from every evaluation number reported in the paper.

BabyAI-KeyCorridorS3R2 (confirm6) shares its generator and size with MiniGrid-KeyCorridorS3R2,
which is in the RL training pool and the 63-environment distillation pool.  BabyAI-PutNextS5N2
(fresh10) uses the same two-room layout generator and parameters (room_size=5, objs_per_room=2)
as BabyAI-MoveTwoAcrossS5N2 in the distillation pool, so fresh10 is reported as nine
environments.  Training and suite definitions are unchanged.
"""

from __future__ import annotations

EXCLUDED_ENVS = {"BabyAI-KeyCorridorS3R2-v0", "BabyAI-PutNextS5N2-v0"}


def env_id(spec: str) -> str:
    """'minigrid:BabyAI-KeyCorridorS3R2-v0' -> 'BabyAI-KeyCorridorS3R2-v0'."""
    return spec.split(":", 1)[1] if ":" in spec else spec


def is_excluded(spec: str) -> bool:
    return env_id(spec) in EXCLUDED_ENVS
