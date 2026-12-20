"""Generation package: LLM providers, caching, prompts, citation mapping."""

from __future__ import annotations

from src.config import Paths, Settings
from src.errors import ConfigError
from src.generation.cache import CachedLLMClient, LLMCache, RetryingLLMClient
from src.generation.fake_client import FakeLLMClient
from src.generation.gemini_client import GeminiClient
from src.generation.llm_base import LLMClient, LLMRequest, LLMResponse
from src.generation.mistral_client import MistralClient
from src.storage.mongo import MongoStorage
from src.utils.retry import RetryPolicy


def _build_raw_client(provider: str, model: str, settings: Settings) -> LLMClient:
    provider = provider.lower()
    if provider in ("gemini", "google"):
        return GeminiClient(
            api_key=settings.gemini_api_key, model=model, timeout_s=settings.llm_timeout_s
        )
    if provider == "mistral":
        return MistralClient(
            api_key=settings.mistral_api_key,
            model=model or "mistral-small-latest",
            timeout_s=settings.llm_timeout_s,
        )
    if provider == "fake":
        return FakeLLMClient(model=model or "fake-model")
    raise ConfigError(f"Unknown LLM provider: {provider!r}")


def _wrap(
    client: LLMClient,
    settings: Settings,
    paths: Paths,
    storage: MongoStorage | None = None,
) -> LLMClient:
    policy = RetryPolicy(max_attempts=max(1, settings.llm_max_retries))
    wrapped: LLMClient = RetryingLLMClient(client, policy)
    if settings.llm_cache_enabled:
        store = storage or MongoStorage(settings.mongodb_uri, settings.mongodb_db)
        wrapped = CachedLLMClient(wrapped, LLMCache(store.llm_cache))
    return wrapped


def build_generator_client(
    settings: Settings, paths: Paths, storage: MongoStorage | None = None
) -> LLMClient:
    raw = _build_raw_client(settings.llm_provider, settings.llm_model, settings)
    return _wrap(raw, settings, paths, storage)


def build_judge_client(
    settings: Settings, paths: Paths, storage: MongoStorage | None = None
) -> LLMClient:
    raw = _build_raw_client(settings.judge_provider, settings.judge_model, settings)
    return _wrap(raw, settings, paths, storage)


__all__ = [
    "LLMClient",
    "LLMRequest",
    "LLMResponse",
    "FakeLLMClient",
    "GeminiClient",
    "MistralClient",
    "LLMCache",
    "CachedLLMClient",
    "RetryingLLMClient",
    "build_generator_client",
    "build_judge_client",
]
