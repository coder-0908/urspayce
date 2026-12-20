"""LLM retry and MongoDB cache decorators (DEC-016)."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from typing import Any

from src.errors import LLMRateLimitError, LLMServerError, LLMTimeoutError
from src.generation.llm_base import LLMClient, LLMRequest, LLMResponse
from src.utils.hashing import hash_json
from src.utils.retry import RetryPolicy, retry_call


class RetryingLLMClient(LLMClient):
    """Retries rate-limit, timeout, and transient server errors."""

    def __init__(
        self,
        inner: LLMClient,
        policy: RetryPolicy | None = None,
        *,
        sleep=time.sleep,
    ) -> None:
        self.inner = inner
        self.policy = policy or RetryPolicy()
        self.provider = inner.provider
        self.model = inner.model
        self._sleep = sleep

    def complete(self, request: LLMRequest) -> LLMResponse:
        return retry_call(
            lambda: self.inner.complete(request),
            self.policy,
            (LLMRateLimitError, LLMTimeoutError, LLMServerError),
            sleep=self._sleep,
        )


def cache_key(provider: str, model: str, request: LLMRequest) -> str:
    return hash_json(
        {
            "provider": provider,
            "model": model,
            "system": request.system,
            "prompt": request.prompt,
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
            "json_mode": request.json_mode,
            "prompt_version": request.prompt_version,
        }
    )


class LLMCache:
    """LLM response cache stored in the MongoDB ``llm_cache`` collection."""

    def __init__(self, collection: Any) -> None:
        self._collection = collection
        self._lock = threading.RLock()

    def close(self) -> None:
        # The MongoClient is owned and closed by MongoStorage.
        pass

    def get(self, key: str) -> tuple[str, int | None, int | None] | None:
        with self._lock:
            doc = self._collection.find_one({"_id": key})
        if doc is None:
            return None
        prompt_tokens = doc.get("prompt_tokens")
        completion_tokens = doc.get("completion_tokens")
        return (
            str(doc.get("response_text", "")),
            int(prompt_tokens) if prompt_tokens is not None else None,
            int(completion_tokens) if completion_tokens is not None else None,
        )

    def put(
        self,
        key: str,
        provider: str,
        model: str,
        response: LLMResponse,
    ) -> None:
        with self._lock:
            self._collection.replace_one(
                {"_id": key},
                {
                    "_id": key,
                    "cache_key": key,
                    "provider": provider,
                    "model": model,
                    "response_text": response.text,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "created_at": datetime.now(UTC),
                },
                upsert=True,
            )


class CachedLLMClient(LLMClient):
    def __init__(self, inner: LLMClient, cache: LLMCache, *, enabled: bool = True) -> None:
        self.inner = inner
        self.cache = cache
        self.enabled = enabled
        self.provider = inner.provider
        self.model = inner.model
        self.hits = 0
        self.misses = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.enabled:
            return self.inner.complete(request)
        key = cache_key(self.provider, self.model, request)
        cached = self.cache.get(key)
        if cached is not None:
            self.hits += 1
            text, prompt_tokens, completion_tokens = cached
            return LLMResponse(
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_s=0.0,
                model=self.model,
                cached=True,
            )
        self.misses += 1
        response = self.inner.complete(request)
        self.cache.put(key, self.provider, self.model, response)
        return response
