"""Mistral AI LLM client using the official mistralai SDK."""

from __future__ import annotations

import time
from typing import Any

from src.errors import (
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from src.generation.llm_base import LLMClient, LLMRequest, LLMResponse


def _map_provider_error(exc: Exception) -> LLMError:
    text = str(exc).lower()
    name = type(exc).__name__.lower()
    raw_response = getattr(exc, "raw_response", None)
    status = (
        getattr(exc, "status_code", None)
        or getattr(exc, "code", None)
        or getattr(raw_response, "status_code", None)
    )
    if "timeout" in name or "timeout" in text or "timed out" in text:
        return LLMTimeoutError(f"Mistral request timed out: {exc}")
    if status in (401, 403) or "unauthorized" in text or "forbidden" in text or "invalid api key" in text:
        return LLMAuthError(f"Mistral authentication failed: {exc}")
    if (
        status == 429
        or "429" in text
        or "rate limit" in text
        or "too many requests" in text
        or "quota" in text
    ):
        return LLMRateLimitError(f"Mistral rate limit / quota error: {exc}")
    if status in (500, 502, 503, 504) or "unavailable" in text or "internal server" in text:
        return LLMServerError(f"Mistral transient server error: {exc}")
    if name in ("noresponseerror", "connecterror", "networkerror"):
        return LLMServerError(f"Mistral network error: {exc}")
    return LLMError(f"Mistral request failed: {exc}")


class MistralClient(LLMClient):
    provider = "mistral"

    def __init__(self, api_key: str, model: str, *, timeout_s: float = 30.0) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self._client: Any | None = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        try:
            from mistralai.client import Mistral
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise LLMError(
                "mistralai is not installed. Run: pip install -r requirements.txt"
            ) from exc
        if not self.api_key:
            raise LLMAuthError(
                "MISTRAL_API_KEY is not set. Add it to .env before asking questions."
            )
        try:
            self._client = Mistral(
                api_key=self.api_key,
                timeout_ms=int(self.timeout_s * 1000),
            )
        except Exception as exc:  # pragma: no cover - SDK-specific
            raise LLMError(f"Could not create Mistral client: {exc}") from exc

    def complete(self, request: LLMRequest) -> LLMResponse:
        self._ensure_client()
        assert self._client is not None
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if request.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        try:
            response = self._client.chat.complete(**kwargs)
        except Exception as exc:
            raise _map_provider_error(exc) from exc
        elapsed = time.perf_counter() - start
        text = ""
        choices = getattr(response, "choices", None) or []
        if choices:
            message = getattr(choices[0], "message", None)
            content = getattr(message, "content", None)
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                parts: list[str] = []
                for part in content:
                    if isinstance(part, dict):
                        parts.append(str(part.get("text", "")))
                    else:
                        parts.append(str(getattr(part, "text", "") or ""))
                text = "".join(parts)
            elif content is not None:
                text = str(content)
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
        completion_tokens = (
            getattr(usage, "completion_tokens", None) if usage is not None else None
        )
        return LLMResponse(
            text=text,
            prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            completion_tokens=int(completion_tokens) if completion_tokens is not None else None,
            latency_s=elapsed,
            model=str(getattr(response, "model", None) or self.model),
            cached=False,
        )
