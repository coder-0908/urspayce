from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config import Paths, Settings, load_settings
from src.errors import (
    LLMAuthError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from src.generation import build_generator_client, build_judge_client
from src.generation.cache import CachedLLMClient, RetryingLLMClient
from src.generation.llm_base import LLMRequest
from src.generation.mistral_client import MistralClient, _map_provider_error


def test_factory_selects_mistral_client(tmp_path) -> None:
    settings = Settings(
        llm_provider="mistral",
        llm_model="mistral-small-latest",
        mistral_api_key="test-key",
        llm_cache_enabled=False,
    )
    client = build_generator_client(settings, Paths(root=tmp_path))
    assert isinstance(client, RetryingLLMClient)
    assert isinstance(client.inner, MistralClient)
    assert client.provider == "mistral"
    assert client.model == "mistral-small-latest"
    assert client.inner.api_key == "test-key"


def test_judge_factory_selects_mistral_client(tmp_path) -> None:
    settings = Settings(
        judge_provider="mistral",
        judge_model="mistral-medium-latest",
        mistral_api_key="test-key",
        llm_cache_enabled=True,
    )
    client = build_judge_client(settings, Paths(root=tmp_path))
    assert isinstance(client, CachedLLMClient)
    assert isinstance(client.inner, RetryingLLMClient)
    assert isinstance(client.inner.inner, MistralClient)
    assert client.inner.inner.model == "mistral-medium-latest"


def test_gemini_and_fake_factories_still_work(tmp_path) -> None:
    paths = Paths(root=tmp_path)
    gemini = build_generator_client(
        Settings(llm_provider="gemini", gemini_api_key="k", llm_cache_enabled=False), paths
    )
    assert gemini.provider == "gemini"
    fake = build_generator_client(
        Settings(llm_provider="fake", llm_model="fake-model", llm_cache_enabled=False), paths
    )
    assert fake.provider == "fake"


def test_settings_loads_mistral_key_from_env() -> None:
    settings = load_settings(
        {
            "LLM_PROVIDER": "mistral",
            "MISTRAL_API_KEY": "env-key",
            "LLM_MODEL": "mistral-small-latest",
        }
    )
    assert settings.mistral_api_key == "env-key"
    assert settings.llm_provider == "mistral"
    assert settings.llm_model == "mistral-small-latest"


def test_missing_key_raises_auth_error() -> None:
    client = MistralClient(api_key="", model="mistral-small-latest")
    with pytest.raises(LLMAuthError):
        client.complete(LLMRequest(prompt="hello"))


def test_complete_calls_sdk_and_maps_response() -> None:
    captured: dict[str, object] = {}

    class FakeChat:
        def complete(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content='{"answer": "ok"}'))
                ],
                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
                model="mistral-small-latest",
            )

    client = MistralClient(api_key="test-key", model="mistral-small-latest")
    client._client = SimpleNamespace(chat=FakeChat())
    request = LLMRequest(
        prompt="Say ok",
        system="You are a test.",
        temperature=0.0,
        max_output_tokens=128,
        json_mode=True,
        prompt_version="gen-v1",
    )
    response = client.complete(request)
    assert response.text == '{"answer": "ok"}'
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 3
    assert response.model == "mistral-small-latest"
    assert response.cached is False
    assert captured["model"] == "mistral-small-latest"
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["max_tokens"] == 128
    messages = captured["messages"]
    assert isinstance(messages, list)
    assert messages[0] == {"role": "system", "content": "You are a test."}
    assert messages[-1] == {"role": "user", "content": "Say ok"}


def test_error_mapping() -> None:
    class RateLimited(Exception):
        raw_response = SimpleNamespace(status_code=429)

    class Unauthorized(Exception):
        raw_response = SimpleNamespace(status_code=401)

    class Unavailable(Exception):
        raw_response = SimpleNamespace(status_code=503)

    class TimeoutErrorLike(Exception):
        pass

    TimeoutErrorLike.__name__ = "APITimeoutError"

    assert isinstance(_map_provider_error(RateLimited("slow down")), LLMRateLimitError)
    assert isinstance(_map_provider_error(Unauthorized("nope")), LLMAuthError)
    assert isinstance(_map_provider_error(Unavailable("down")), LLMServerError)
    assert isinstance(_map_provider_error(TimeoutErrorLike("took too long")), LLMTimeoutError)
