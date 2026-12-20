from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from src.config import PipelineConfig
from src.errors import LLMError, LLMRateLimitError, LLMResponseFormatError
from src.generation.cache import CachedLLMClient, LLMCache, RetryingLLMClient
from src.generation.citations import ABSTAIN_MESSAGE, resolve_citations
from src.generation.fake_client import FakeLLMClient
from src.generation.generator import Generator, parse_json_object
from src.generation.llm_base import LLMRequest, LLMResponse
from src.models import Chunk, RetrievedChunk
from src.utils.retry import RetryPolicy


def _chunk(cid: str = "d:0:0", text: str = "The cooling loop nominal pressure is 2.4 bar.") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="d",
        filename="doc.md",
        page=None,
        chunk_index=0,
        text=text,
        char_start=0,
        char_end=len(text),
        token_count=8,
        truncated_by_embedder=False,
    )


def _rc(cid: str = "d:0:0") -> RetrievedChunk:
    return RetrievedChunk(chunk=_chunk(cid), rank=1, score=0.9, retriever="dense")


def test_parse_json_object_tolerates_fences_and_prose() -> None:
    assert parse_json_object('```json\n{"answer": "x"}\n```') == {"answer": "x"}
    assert parse_json_object('Here you go: {"answer": "y"} thanks') == {"answer": "y"}
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_resolve_citations_dedupes_and_flags_invalid() -> None:
    chunk = _chunk()
    citations, invalid = resolve_citations(["S1", "[S1]", "S9"], {"S1": chunk})
    assert len(citations) == 1
    assert citations[0].chunk_id == "d:0:0"
    assert invalid == ["S9"]


def test_generator_repairs_invalid_json_once() -> None:
    client = FakeLLMClient(
        responses=[
            "not json at all",
            json.dumps(
                {
                    "answer": "Pressure is 2.4 bar [S1].",
                    "sufficient_context": True,
                    "citations": ["S1"],
                }
            ),
        ]
    )
    generator = Generator(PipelineConfig(embedding_model="hash"), client)
    answer = generator.generate("What is the pressure?", [_rc()])
    assert answer.abstained is False
    assert "2.4 bar" in answer.text
    assert [c.label for c in answer.citations] == ["S1"]
    assert len(client.calls) == 2
    assert answer.tokens["gen_prompt"] is not None


def test_generator_raises_after_failed_repair() -> None:
    client = FakeLLMClient(responses=["bad", "still bad"])
    generator = Generator(PipelineConfig(embedding_model="hash"), client)
    with pytest.raises(LLMResponseFormatError):
        generator.generate("question", [_rc()])


def test_generator_abstains_and_drops_invalid_citations() -> None:
    abstain_client = FakeLLMClient(
        responses=[
            json.dumps(
                {"answer": "No idea", "sufficient_context": False, "citations": ["S1"]}
            )
        ]
    )
    gen = Generator(PipelineConfig(embedding_model="hash"), abstain_client)
    answer = gen.generate("q", [_rc()])
    assert answer.abstained is True
    assert answer.text == ABSTAIN_MESSAGE
    assert answer.citations == []

    cite_client = FakeLLMClient(
        responses=[
            json.dumps(
                {
                    "answer": "Some claim [S1] [S4].",
                    "sufficient_context": True,
                    "citations": ["S1", "S4"],
                }
            )
        ]
    )
    answer2 = Generator(PipelineConfig(embedding_model="hash"), cite_client).generate("q", [_rc()])
    assert [c.label for c in answer2.citations] == ["S1"]
    assert answer2.invalid_citations == ["S4"]


def test_generator_without_chunks_abstains_without_calling_llm() -> None:
    client = FakeLLMClient()
    answer = Generator(PipelineConfig(embedding_model="hash"), client).generate("q", [])
    assert answer.abstained is True
    assert client.calls == []


class _FlakyClient(FakeLLMClient):
    def __init__(self, fail_times: int) -> None:
        super().__init__()
        self.fail_times = fail_times

    def complete(self, request: LLMRequest) -> LLMResponse:
        if self.fail_times > 0:
            self.fail_times -= 1
            raise LLMRateLimitError("429")
        return LLMResponse("ok", 1, 1, 0.01, "fake")


def test_retrying_client_retries_rate_limit_with_backoff() -> None:
    sleeps: list[float] = []
    client = RetryingLLMClient(_FlakyClient(2), RetryPolicy(max_attempts=4), sleep=sleeps.append)
    response = client.complete(LLMRequest(prompt="p"))
    assert response.text == "ok"
    assert len(sleeps) == 2
    assert sleeps[0] > 0 and sleeps[1] >= sleeps[0] * 0.5

    client2 = RetryingLLMClient(_FlakyClient(10), RetryPolicy(max_attempts=2), sleep=sleeps.append)
    with pytest.raises(LLMError):
        client2.complete(LLMRequest(prompt="p"))


def test_retry_policy_jitter_bounds() -> None:
    policy = RetryPolicy(base_delay=2.0, factor=2.0, jitter=0.25, max_delay=10.0)
    rng = random.Random(0)
    assert 1.5 <= policy.delay_for(1, rng) <= 2.5
    assert 3.0 <= policy.delay_for(2, rng) <= 5.0
    assert policy.delay_for(10, rng) <= 10.0


def test_cache_returns_stored_response(tmp_path: Path) -> None:
    import mongomock

    from src.storage.mongo import MongoStorage

    storage = MongoStorage(
        "mongomock://local", "generation_test", client=mongomock.MongoClient()
    )
    cache = LLMCache(storage.llm_cache)
    inner = _FlakyClient(0)
    cached = CachedLLMClient(inner, cache)
    req = LLMRequest(prompt="hello", prompt_version="gen-v1")
    first = cached.complete(req)
    second = cached.complete(req)
    assert first.cached is False
    assert second.cached is True
    assert second.text == first.text
    assert cached.hits == 1 and cached.misses == 1
    other = cached.complete(LLMRequest(prompt="different", prompt_version="gen-v1"))
    assert other.cached is False
    cache.close()
    storage.close()
