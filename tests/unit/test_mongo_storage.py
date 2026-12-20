"""MongoDB storage tests (mongomock by default, real local server when reachable)."""

from __future__ import annotations

import uuid
from datetime import datetime

import mongomock
import pytest
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from src.config import ChunkConfig, Paths, PipelineConfig, Settings, load_settings
from src.embeddings import build_embedder
from src.generation.cache import LLMCache
from src.generation.fake_client import FakeLLMClient
from src.generation.llm_base import LLMResponse
from src.ingestion.registry import DocumentRecord, DocumentRegistry
from src.pipeline import RAGPipeline, build_context
from src.retrieval.vector_store import InMemoryVectorStore
from src.storage.mongo import MongoStorage, new_session_id

LOCAL_URI = "mongodb://localhost:27017"


def _mock_storage() -> MongoStorage:
    return MongoStorage(
        "mongomock://local", "urspayce_test", client=mongomock.MongoClient()
    )


def test_settings_load_mongodb_env() -> None:
    settings = load_settings(
        {"MONGODB_URI": "mongodb://example:27017", "MONGODB_DB": "custom_db"}
    )
    assert settings.mongodb_uri == "mongodb://example:27017"
    assert settings.mongodb_db == "custom_db"
    defaults = load_settings({})
    assert defaults.mongodb_uri == LOCAL_URI
    assert defaults.mongodb_db == "urspayce"


def test_sessions_documents_and_queries_are_separate_collections() -> None:
    storage = _mock_storage()
    try:
        registry = DocumentRegistry(storage)
        sid = storage.start_session(new_session_id())
        session = storage.sessions.find_one({"_id": sid})
        assert session is not None
        assert session["session_id"] == sid
        assert isinstance(session["started_at"], datetime)

        record = DocumentRecord(
            doc_id="doc-1",
            filename="doc.txt",
            sha256="abc",
            source_type="txt",
            n_pages=None,
            n_chars=10,
            raw_path="raw/doc.txt",
            processed_path="processed/doc-1.json",
            ingested_at="2026-01-01T00:00:00+00:00",
            size_bytes=10,
            n_chunks=2,
            session_id=sid,
        )
        registry.add(record, {"coll": 2})
        doc = storage.documents.find_one({"_id": "doc-1"})
        assert doc is not None
        assert doc["session_id"] == sid
        assert doc["filename"] == "doc.txt"
        assert doc["sha256"] == "abc"
        assert doc["size_bytes"] == 10
        assert doc["n_chunks"] == 2
        assert doc["ingested_at"] == "2026-01-01T00:00:00+00:00"
        assert doc["collections"] == [{"collection": "coll", "n_chunks": 2}]

        loaded = registry.get("doc-1")
        assert loaded is not None
        assert loaded.session_id == sid
        assert loaded.size_bytes == 10
        assert loaded.n_chunks == 2
        assert registry.collections_for("doc-1") == {"coll": 2}
        registry.link_collection("doc-1", "coll2", 3)
        assert registry.all_collection_names() == ["coll", "coll2"]
        assert registry.get("doc-1").n_chunks == 5  # type: ignore[union-attr]
        registry.delete("doc-1")
        assert registry.get("doc-1") is None
    finally:
        storage.close()


def test_session_ids_are_unique_and_start_is_idempotent() -> None:
    storage = _mock_storage()
    try:
        first = new_session_id()
        second = new_session_id()
        assert first != second
        assert len(first) == 32
        storage.start_session(first)
        started = storage.sessions.find_one({"_id": first})["started_at"]
        storage.start_session(first)
        assert storage.sessions.find_one({"_id": first})["started_at"] == started
        assert storage.sessions.count_documents({}) == 1
    finally:
        storage.close()


def test_llm_cache_is_stored_in_mongo() -> None:
    storage = _mock_storage()
    try:
        cache = LLMCache(storage.llm_cache)
        cache.put(
            "cache-key",
            "fake",
            "fake-model",
            LLMResponse(
                text="hello",
                prompt_tokens=2,
                completion_tokens=1,
                latency_s=0.0,
                model="fake-model",
            ),
        )
        assert cache.get("cache-key") == ("hello", 2, 1)
        doc = storage.llm_cache.find_one({"_id": "cache-key"})
        assert doc is not None
        assert doc["response_text"] == "hello"
        assert doc["provider"] == "fake"
        assert isinstance(doc["created_at"], datetime)
    finally:
        storage.close()


def test_upload_and_question_flow_writes_documents_and_queries(
    settings: Settings, paths: Paths
) -> None:
    storage = _mock_storage()
    context = build_context(
        settings,
        paths,
        embedder=build_embedder("hash"),
        store=InMemoryVectorStore(),
        storage=storage,
        llm=FakeLLMClient(),
        judge=FakeLLMClient(),
    )
    try:
        session_id = storage.start_session(new_session_id())
        data = b"The battery bank has 120 kWh capacity. The cooling loop pressure is 2.4 bar."
        result = context.ingestion.ingest_bytes(
            data, "battery.txt", ChunkConfig(50, 5), session_id=session_id
        )
        assert result.status == "ok"

        doc = storage.documents.find_one({"session_id": session_id})
        assert doc is not None
        assert doc["doc_id"] == result.doc_id
        assert doc["filename"] == "battery.txt"
        assert doc["sha256"]
        assert doc["size_bytes"] == len(data)
        assert doc["n_chunks"] == result.n_chunks >= 1
        assert doc["n_chars"] == len(data)
        assert doc["ingested_at"]
        assert doc["collections"][0]["n_chunks"] == result.n_chunks

        pipeline = RAGPipeline(
            PipelineConfig(
                name="mongo-test",
                embedding_model="hash",
                chunk_size=50,
                chunk_overlap=5,
                strategy="dense",
                top_k=3,
            ),
            context,
        )
        question = "What is the battery bank capacity?"
        answer = pipeline.answer(question, session_id=session_id)

        query = storage.queries.find_one({"session_id": session_id})
        assert query is not None
        assert query["question"] == question
        assert query["answer"]["text"] == answer.text
        assert query["answer"]["abstained"] == answer.abstained
        assert query["answer"]["config_hash"] == answer.config_hash
        assert isinstance(query["asked_at"], datetime)
        assert isinstance(query["answered_at"], datetime)
        assert query["provider"] == "fake"
        assert query["model"] == "fake-model"
        assert query["config"]["strategy"] == "dense"
        assert query["retrieved_chunks"]
        top = query["retrieved_chunks"][0]
        assert top["filename"] == "battery.txt"
        assert top["chunk_id"] and "text" in top and "score" in top
        assert len(query["citations"]) == len(answer.citations)
        if answer.citations:
            assert query["citations"][0]["chunk_id"] == answer.citations[0].chunk_id

        other_session = storage.start_session(new_session_id())
        pipeline.answer(question, session_id=other_session)
        assert storage.queries.count_documents({"session_id": session_id}) == 1
        assert storage.queries.count_documents({"session_id": other_session}) == 1
        assert storage.sessions.count_documents({}) == 2
    finally:
        context.close()


def test_local_mongodb_server_roundtrip() -> None:
    client = MongoClient(LOCAL_URI, serverSelectionTimeoutMS=1500)
    try:
        client.admin.command("ping")
    except PyMongoError:
        pytest.skip("Local MongoDB server is not reachable on localhost:27017")
    db_name = f"urspayce_test_{uuid.uuid4().hex[:8]}"
    storage = MongoStorage(LOCAL_URI, db_name)
    try:
        sid = storage.start_session(new_session_id())
        registry = DocumentRegistry(storage)
        registry.add(
            DocumentRecord(
                doc_id="doc-local",
                filename="local.txt",
                sha256="hash",
                source_type="txt",
                n_pages=None,
                n_chars=5,
                raw_path="raw/local.txt",
                processed_path="processed/doc-local.json",
                ingested_at="2026-01-01T00:00:00+00:00",
                size_bytes=5,
                n_chunks=1,
                session_id=sid,
            ),
            {"coll": 1},
        )
        names = set(storage.db.list_collection_names())
        assert {"sessions", "documents", "queries"} <= names
        assert storage.documents.count_documents({"session_id": sid}) == 1
        assert storage.sessions.find_one({"_id": sid})["session_id"] == sid
        registry.delete("doc-local")
    finally:
        storage.client.drop_database(db_name)
        storage.close()
