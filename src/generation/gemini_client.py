"""Google Gemini LLM client using the google-genai SDK (DEC-005)."""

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
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status in (401, 403) or "api key" in text or "unauthenticated" in text or "permission" in text:
        return LLMAuthError(f"Gemini authentication failed: {exc}")
    if status == 429 or "429" in text or "resource_exhausted" in text or "quota" in text or "rate limit" in text:
        return LLMRateLimitError(f"Gemini rate limit / quota error: {exc}")
    if "timeout" in text or "deadline" in text or "timed out" in text:
        return LLMTimeoutError(f"Gemini request timed out: {exc}")
    if status in (500, 502, 503, 504) or "unavailable" in text or "internal error" in text:
        return LLMServerError(f"Gemini transient server error: {exc}")
    return LLMError(f"Gemini request failed: {exc}")


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, api_key: str, model: str, *, timeout_s: float = 30.0) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self._client: Any | None = None
        self._types: Any | None = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise LLMAuthError(
                "google-genai is not installed. Run: pip install -r requirements.txt"
            ) from exc
        if not self.api_key:
            raise LLMAuthError(
                "GEMINI_API_KEY is not set. Add it to .env before asking questions."
            )
        try:
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)),
            )
            self._types = types
        except Exception as exc:  # pragma: no cover - SDK-specific
            raise LLMAuthError(f"Could not create Gemini client: {exc}") from exc

    def complete(self, request: LLMRequest) -> LLMResponse:
        self._ensure_client()
        assert self._client is not None and self._types is not None
        types = self._types
        config_kwargs: dict[str, Any] = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
        }
        if request.system:
            config_kwargs["system_instruction"] = request.system
        if request.json_mode:
            config_kwargs["response_mime_type"] = "application/json"
        config = types.GenerateContentConfig(**config_kwargs)
        start = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=request.prompt, config=config
            )
        except Exception as exc:
            raise _map_provider_error(exc) from exc
        elapsed = time.perf_counter() - start
        text = getattr(response, "text", None)
        if text is None:
            try:
                text = "".join(
                    getattr(part, "text", "") or ""
                    for cand in (getattr(response, "candidates", None) or [])
                    for part in (getattr(cand.content, "parts", None) or [])
                )
            except Exception:
                text = ""
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage is not None else None
        completion_tokens = (
            getattr(usage, "candidates_token_count", None) if usage is not None else None
        )
        return LLMResponse(
            text=str(text or ""),
            prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            completion_tokens=int(completion_tokens) if completion_tokens is not None else None,
            latency_s=elapsed,
            model=self.model,
            cached=False,
        )
