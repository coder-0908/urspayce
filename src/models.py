"""In-memory data models (ARCHITECTURE §9.1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Page:
    doc_id: str
    page: int | None
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    token_count: int
    truncated_by_embedder: bool
    section: str = ""
    source_type: str = "txt"
    ingested_at: str = ""

    def to_metadata(self) -> dict[str, str | int | float | bool]:
        """Scalar, non-null metadata for Chroma (page uses -1 sentinel)."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page": -1 if self.page is None else int(self.page),
            "chunk_index": int(self.chunk_index),
            "char_start": int(self.char_start),
            "char_end": int(self.char_end),
            "token_count": int(self.token_count),
            "truncated_by_embedder": bool(self.truncated_by_embedder),
            "section": self.section,
            "source_type": self.source_type,
            "ingested_at": self.ingested_at,
        }

    @classmethod
    def from_metadata(
        cls, chunk_id: str, text: str, meta: Mapping[str, Any], *, collection: str = ""
    ) -> Chunk:
        page_raw = int(meta.get("page", -1))
        return cls(
            chunk_id=chunk_id,
            doc_id=str(meta.get("doc_id", "")),
            filename=str(meta.get("filename", "")),
            page=None if page_raw < 0 else page_raw,
            chunk_index=int(meta.get("chunk_index", 0)),
            text=text,
            char_start=int(meta.get("char_start", 0)),
            char_end=int(meta.get("char_end", 0)),
            token_count=int(meta.get("token_count", 0)),
            truncated_by_embedder=bool(meta.get("truncated_by_embedder", False)),
            section=str(meta.get("section", "")),
            source_type=str(meta.get("source_type", "txt")),
            ingested_at=str(meta.get("ingested_at", "")),
        )


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    rank: int
    score: float
    retriever: str
    components: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Citation:
    label: str
    chunk_id: str
    filename: str
    page: int | None
    valid: bool


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    citations: list[Citation]
    retrieved: list[RetrievedChunk]
    invalid_citations: list[str]
    timings: dict[str, float]
    tokens: dict[str, int | None]
    config_hash: str
    error: str | None = None
    context_truncated: bool = False


@dataclass(frozen=True)
class IngestResult:
    doc_id: str
    filename: str
    status: str  # "ok" | "duplicate" | "error"
    n_pages: int = 0
    n_chunks: int = 0
    message: str = ""
    error_type: str | None = None


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    embedder_id: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    n_chunks: int


@dataclass(frozen=True)
class Inconsistency:
    kind: str
    detail: str
    doc_id: str | None = None
    collection: str | None = None
