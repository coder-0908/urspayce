"""Shared test fixtures: offline embedder, in-memory store, fake LLM, mock Mongo."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import mongomock
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Paths, Settings  # noqa: E402
from src.embeddings import build_embedder  # noqa: E402
from src.generation.fake_client import FakeLLMClient  # noqa: E402
from src.ingestion.registry import DocumentRegistry  # noqa: E402
from src.pipeline import AppContext, build_context  # noqa: E402
from src.retrieval.vector_store import InMemoryVectorStore  # noqa: E402
from src.storage.mongo import MongoStorage  # noqa: E402


def _storage(settings: Settings) -> MongoStorage:
    return MongoStorage(
        settings.mongodb_uri,
        settings.mongodb_db,
        client=mongomock.MongoClient(),
    )


def _context(
    settings: Settings,
    paths: Paths,
    *,
    responses: list[str] | None = None,
    judge_responses: list[str] | None = None,
) -> AppContext:
    storage = _storage(settings)
    return build_context(
        settings,
        paths,
        embedder=build_embedder("hash"),
        store=InMemoryVectorStore(),
        registry=DocumentRegistry(storage),
        storage=storage,
        llm=FakeLLMClient(responses=responses),
        judge=FakeLLMClient(responses=judge_responses),
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(
        embedding_model="hash",
        llm_provider="fake",
        llm_model="fake-model",
        judge_provider="fake",
        judge_model="fake-model",
        llm_cache_enabled=False,
        mongodb_uri="mongomock://local",
        mongodb_db="urspayce_test",
    )


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths(root=tmp_path)


@pytest.fixture
def ctx(settings: Settings, paths: Paths) -> Iterator[AppContext]:
    context = _context(settings, paths)
    yield context
    context.close()


@pytest.fixture
def make_ctx(settings: Settings, paths: Paths):
    created: list[AppContext] = []

    def _make(
        *,
        responses: list[str] | None = None,
        judge_responses: list[str] | None = None,
    ) -> AppContext:
        context = _context(
            settings, paths, responses=responses, judge_responses=judge_responses
        )
        created.append(context)
        return context

    yield _make
    for context in created:
        context.close()
