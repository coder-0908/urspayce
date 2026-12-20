"""Optional cross-encoder reranking (DEC-010, FLOW §6)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from src.errors import RetrievalError
from src.models import Chunk, RetrievedChunk
from src.retrieval.base import Retriever

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        """Return one relevance score per chunk, in input order."""


class CrossEncoderReranker(Reranker):
    def __init__(self, model_id: str = DEFAULT_RERANKER_MODEL) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RetrievalError(
                "Cross-encoder reranking needs sentence-transformers installed."
            ) from exc
        self.model_id = model_id
        self._model: Any = CrossEncoder(model_id)

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        if not chunks:
            return []
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._model.predict(pairs)
        return [float(s) for s in scores]


class RerankingRetriever(Retriever):
    """Decorator that reranks a wider candidate pool from any retriever."""

    name = "rerank"

    def __init__(self, base: Retriever, reranker: Reranker, *, pool: int = 30) -> None:
        self.base = base
        self.reranker = reranker
        self.pool = pool
        self.name = f"{base.name}+rerank"

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []
        start = time.perf_counter()
        candidates = self.base.retrieve(query, max(self.pool, k))
        if not candidates:
            return []
        scores = self.reranker.rerank(query, [c.chunk for c in candidates])
        elapsed = time.perf_counter() - start
        scored = list(zip(candidates, scores, strict=True))
        scored.sort(key=lambda item: (-item[1], item[0].rank, item[0].chunk.chunk_id))
        results: list[RetrievedChunk] = []
        for rank, (candidate, score) in enumerate(scored[:k], start=1):
            components = dict(candidate.components)
            components.update(
                {
                    "rerank_score": float(score),
                    "original_rank": float(candidate.rank),
                    "rerank_latency_s": float(elapsed),
                }
            )
            results.append(
                RetrievedChunk(
                    chunk=candidate.chunk,
                    rank=rank,
                    score=float(score),
                    retriever=self.name,
                    components=components,
                )
            )
        return results
