"""MongoDB storage: sessions, documents, queries, and LLM cache collections.

Collections (default database name from MONGODB_DB, e.g. ``urspayce``):
- ``sessions``: one record per app/CLI session (id, start time, last activity).
- ``documents``: one record per ingested document (name, hash, size, chunks, session).
- ``queries``: one record per user question with the answer, sources, timestamps.
- ``llm_cache``: cached LLM responses (replaces the SQLite cache).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection

MAX_STORED_CHUNK_CHARS = 2000


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_session_id() -> str:
    return uuid.uuid4().hex


def build_client(uri: str, timeout_ms: int = 3000) -> Any:
    """Create a MongoDB client. ``mongomock://`` picks an in-memory mock for tests."""
    if uri.startswith("mongomock://"):
        import mongomock

        return mongomock.MongoClient()
    return MongoClient(uri, serverSelectionTimeoutMS=timeout_ms)


class MongoStorage:
    def __init__(
        self,
        uri: str,
        db_name: str,
        *,
        client: Any | None = None,
        timeout_ms: int = 3000,
    ) -> None:
        self.uri = uri
        self.db_name = db_name
        self.client = client if client is not None else build_client(uri, timeout_ms)
        self.db = self.client[db_name]
        self.sessions: Collection = self.db["sessions"]
        self.documents: Collection = self.db["documents"]
        self.queries: Collection = self.db["queries"]
        self.llm_cache: Collection = self.db["llm_cache"]
        self.ensure_indexes()

    def ensure_indexes(self) -> None:
        self.sessions.create_index([("started_at", ASCENDING)])
        self.documents.create_index([("session_id", ASCENDING)])
        self.documents.create_index([("sha256", ASCENDING)])
        self.queries.create_index([("session_id", ASCENDING), ("asked_at", ASCENDING)])

    def ping(self) -> bool:
        self.client.admin.command("ping")
        return True

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass

    # ---------------------------------------------------------------- sessions
    def start_session(self, session_id: str, started_at: datetime | None = None) -> str:
        now = started_at or utc_now()
        self.sessions.update_one(
            {"_id": session_id},
            {
                "$setOnInsert": {
                    "session_id": session_id,
                    "started_at": now,
                },
                "$set": {"last_active_at": now},
            },
            upsert=True,
        )
        return session_id

    def touch_session(self, session_id: str) -> None:
        if not session_id:
            return
        self.sessions.update_one(
            {"_id": session_id},
            {
                "$setOnInsert": {
                    "session_id": session_id,
                    "started_at": utc_now(),
                },
                "$set": {"last_active_at": utc_now()},
            },
            upsert=True,
        )

    # ----------------------------------------------------------------- queries
    def record_query(
        self,
        session_id: str,
        question: str,
        answer: Any,
        *,
        config: dict[str, Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        asked_at: datetime | None = None,
        answered_at: datetime | None = None,
    ) -> Any:
        asked = asked_at or utc_now()
        answered = answered_at or utc_now()
        citations = [
            {
                "label": c.label,
                "chunk_id": c.chunk_id,
                "filename": c.filename,
                "page": c.page,
                "valid": c.valid,
            }
            for c in answer.citations
        ]
        retrieved = [
            {
                "rank": item.rank,
                "chunk_id": item.chunk.chunk_id,
                "doc_id": item.chunk.doc_id,
                "filename": item.chunk.filename,
                "page": item.chunk.page,
                "score": float(item.score),
                "retriever": item.retriever,
                "text": item.chunk.text[:MAX_STORED_CHUNK_CHARS],
            }
            for item in answer.retrieved
        ]
        payload: dict[str, Any] = {
            "session_id": session_id,
            "question": question,
            "asked_at": asked,
            "answered_at": answered,
            "answer": {
                "text": answer.text,
                "abstained": bool(answer.abstained),
                "invalid_citations": list(answer.invalid_citations),
                "context_truncated": bool(answer.context_truncated),
                "config_hash": answer.config_hash,
                "tokens": dict(answer.tokens),
                "timings_s": {
                    key: float(value) for key, value in dict(answer.timings).items()
                },
            },
            "citations": citations,
            "retrieved_chunks": retrieved,
            "provider": provider,
            "model": model,
            "config": config or {},
        }
        result = self.queries.insert_one(payload)
        self.touch_session(session_id)
        return result.inserted_id
