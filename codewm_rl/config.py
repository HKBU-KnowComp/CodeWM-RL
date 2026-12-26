"""Load teacher settings from .env + configs/teacher.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEACHER_CONFIG = REPO_ROOT / "configs" / "teacher.yaml"

PROVIDER_DEFAULTS = {
    "deepseek": {
        "env_key": "DEEPSEEK_API_KEY",
        "env_base": "DEEPSEEK_BASE_URL",
        "base_url": "https://api.deepseek.com",
    },
    "deepinfra": {
        "env_key": "DEEPINFRA_API_KEY",
        "env_base": "DEEPINFRA_BASE_URL",
        "base_url": "https://api.deepinfra.com/v1/openai",
    },
}


@dataclass(frozen=True)
class TeacherSettings:
    api_key: str
    base_url: str
    model: str
    provider: str = "deepseek"
    max_tokens: int = 4096
    temperature: float = 0.4
    profile: str = "value"
    reasoning_effort: str | None = None


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def load_teacher_settings(
    profile: str = "value",
    config_path: Path | None = None,
    env_path: Path | None = None,
) -> TeacherSettings:
    """Resolve API credentials + model for a named teacher profile.

    Profiles in configs/teacher.yaml: value | quality | budget
    Env: TEACHER_PROVIDER, TEACHER_MODEL, DEEPSEEK_API_KEY, DEEPINFRA_API_KEY
    """
    load_dotenv(env_path or (REPO_ROOT / ".env"))

    cfg = _load_yaml(config_path or DEFAULT_TEACHER_CONFIG)
    profile_key = {
        "value": "teacher",
        "quality": "teacher_quality",
        "budget": "teacher_budget",
        "teacher": "teacher",
        "teacher_quality": "teacher_quality",
        "teacher_budget": "teacher_budget",
    }.get(profile, profile)

    block = cfg.get(profile_key) or cfg.get("teacher") or {}
    provider = (
        os.getenv("TEACHER_PROVIDER")
        if profile_key == "teacher" and os.getenv("TEACHER_PROVIDER")
        else None
    ) or block.get("provider") or cfg.get("provider") or "deepseek"
    provider = str(provider).lower().strip()
    if provider not in PROVIDER_DEFAULTS:
        raise RuntimeError(f"Unknown TEACHER_PROVIDER={provider!r}")

    defaults = PROVIDER_DEFAULTS[provider]
    api_key = os.getenv(defaults["env_key"], "").strip()
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError(
            f"{defaults['env_key']} missing. Copy .env.example → .env and set your token."
        )

    base_url = (
        os.getenv(defaults["env_base"])
        or block.get("base_url")
        or cfg.get("base_url")
        or defaults["base_url"]
    ).rstrip("/")

    env_model = os.getenv("TEACHER_MODEL", "").strip()
    if env_model and profile_key == "teacher":
        model = env_model
    else:
        model = block.get("model")
    if not model:
        raise RuntimeError("No teacher model configured.")

    effort = block.get("reasoning_effort")
    return TeacherSettings(
        api_key=api_key,
        base_url=base_url,
        model=model,
        provider=provider,
        max_tokens=int(block.get("max_tokens", 4096)),
        temperature=float(block.get("temperature", 0.4)),
        profile=str(block.get("profile", profile)),
        reasoning_effort=str(effort) if effort is not None else None,
    )
