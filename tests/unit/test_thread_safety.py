from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mongomock

from src.generation.cache import LLMCache
from src.generation.llm_base import LLMResponse
from src.ingestion.registry import DocumentRecord, DocumentRegistry
from src.storage.mongo import MongoStorage


def test_registry_and_cache_can_be_used_from_another_thread(tmp_path: Path) -> None:
    storage = MongoStorage(
        "mongomock://local", "thread_safety_test", client=mongomock.MongoClient()
    )
    registry = DocumentRegistry(storage)
    cache = LLMCache(storage.llm_cache)
    try:
        record = DocumentRecord(
            doc_id="doc-1",
            filename="doc.txt",
            sha256="abc",
            source_type="txt",
            n_pages=None,
            n_chars=10,
            raw_path="raw/doc.txt",
            processed_path="processed/doc-1.txt",
            ingested_at="2026-01-01T00:00:00+00:00",
            size_bytes=10,
            n_chunks=1,
            session_id="sess-1",
        )
        registry.add(record, {"collection": 1})
        cache.put(
            "key-1",
            "fake",
            "fake-model",
            LLMResponse(
                text="cached",
                prompt_tokens=1,
                completion_tokens=1,
                latency_s=0.0,
                model="fake-model",
            ),
        )

        def use_stores() -> tuple[
            bool,
            list[DocumentRecord],
            dict[str, int],
            tuple[str, int | None, int | None] | None,
        ]:
            exists = registry.exists("doc-1")
            docs = registry.list_documents()
            collections = registry.collections_for("doc-1")
            cached = cache.get("key-1")
            return exists, docs, collections, cached

        with ThreadPoolExecutor(max_workers=1) as pool:
            exists, docs, collections, cached = pool.submit(use_stores).result()

        assert exists is True
        assert [doc.doc_id for doc in docs] == ["doc-1"]
        assert collections == {"collection": 1}
        assert cached == ("cached", 1, 1)
    finally:
        registry.close()
        cache.close()
