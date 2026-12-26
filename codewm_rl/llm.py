"""OpenAI-compatible teacher client (DeepSeek official / DeepInfra)."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from codewm_rl.config import TeacherSettings, load_teacher_settings


def make_client(settings: TeacherSettings | None = None) -> OpenAI:
    s = settings or load_teacher_settings()
    return OpenAI(api_key=s.api_key, base_url=s.base_url)


def chat(
    messages: list[dict[str, Any]],
    *,
    settings: TeacherSettings | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    thinking: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Single chat.completions call against the configured teacher."""
    s = settings or load_teacher_settings()
    client = make_client(s)

    effort = reasoning_effort if reasoning_effort is not None else s.reasoning_effort
    extra_body = dict(kwargs.pop("extra_body", None) or {})

    # DeepSeek Chat Completions: thinking toggle lives in extra_body.
    if thinking is not None:
        extra_body["thinking"] = thinking
    elif s.provider == "deepseek":
        if effort in (None, "none", "disabled"):
            extra_body.setdefault("thinking", {"type": "disabled"})
            effort = None
        else:
            extra_body.setdefault("thinking", {"type": "enabled"})

    payload: dict[str, Any] = {
        "model": model or s.model,
        "messages": messages,
        "max_tokens": max_tokens if max_tokens is not None else s.max_tokens,
        "temperature": temperature if temperature is not None else s.temperature,
    }
    if effort is not None and effort not in ("none", "disabled"):
        payload["reasoning_effort"] = effort
    if extra_body:
        payload["extra_body"] = extra_body
    payload.update(kwargs)
    return client.chat.completions.create(**payload)


def image_user_message(
    text: str,
    image_url: str,
    *,
    detail: str = "low",
) -> dict[str, Any]:
    """Build a multimodal user message (URL or data: URL)."""
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {"url": image_url, "detail": detail},
            },
        ],
    }
