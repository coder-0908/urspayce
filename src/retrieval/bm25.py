"""BM25 retrieval over chunks stored in the vector store (DEC-008)."""

from __future__ import annotations

import math
import weakref
from collections import Counter
from typing import Any

from src.models import Chunk, RetrievedChunk
from src.retrieval.base import Retriever
from src.retrieval.vector_store import VectorStore
from src.utils.text import tokenize_bm25

try:  # pragma: no cover - depends on environment
    from rank_bm25 import BM25Okapi as _BM25Okapi
except ImportError:  # pragma: no cover
    _BM25Okapi = None


class _FallbackBM25:
    """Small BM25Okapi-equivalent scorer used when rank_bm25 is unavailable."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.corpus_size = len(corpus)
        self.avgdl = (
            sum(len(doc) for doc in corpus) / self.corpus_size if self.corpus_size else 0.0
        )
        self.doc_freqs = [Counter(doc) for doc in corpus]
        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        self.idf = {
            term: math.log(1 + (self.corpus_size - n + 0.5) / (n + 0.5))
            for term, n in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores: list[float] = []
        for doc_len, freqs in zip(
            (len(doc) for doc in self.corpus), self.doc_freqs, strict=True
        ):
            score = 0.0
            denom_base = self.avgdl if self.avgdl > 0 else 1.0
            for term in query_tokens:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1 - self.b + self.b * doc_len / denom_base)
                score += idf * tf * (self.k1 + 1) / denom
            scores.append(score)
        return scores


# Cache attached to each store instance (weak keys): collection+count -> (chunks, index)
_BM25_CACHE: weakref.WeakKeyDictionary[VectorStore, dict[tuple[str, int], tuple[list[Chunk], Any]]] = (
    weakref.WeakKeyDictionary()
)


def invalidate_bm25(collection: str | None = None) -> None:
    """Drop cached BM25 indexes (after ingestion, delete, or re-index)."""
    for cache in list(_BM25_CACHE.values()):
        for key in list(cache):
            if collection is None or key[0] == collection:
                cache.pop(key, None)


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, store: VectorStore, collection: str) -> None:
        self.store = store
        self.collection = collection

    def _ensure_index(self) -> tuple[list[Chunk], Any]:
        count = self.store.count(self.collection)
        cache = _BM25_CACHE.setdefault(self.store, {})
        key = (self.collection, count)
        cached = cache.get(key)
        if cached is not None:
            return cached[0], cached[1]
        chunks = self.store.get_all(self.collection)
        tokenized = [tokenize_bm25(chunk.text) for chunk in chunks]
        index: Any = _BM25Okapi(tokenized) if _BM25Okapi is not None else _FallbackBM25(tokenized)
        cache[key] = (chunks, index)
        return chunks, index

    def invalidate(self) -> None:
        invalidate_bm25(self.collection)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []
        query_tokens = tokenize_bm25(query)
        if not query_tokens:
            return []
        chunks, index = self._ensure_index()
        if not chunks:
            return []
        try:
            scores = [float(s) for s in index.get_scores(query_tokens)]
        except Exception:
            # rank_bm25 returns NaN when every document is empty or corpus edge case
            return []
        scored = [
            (chunk, score)
            for chunk, score in zip(chunks, scores, strict=True)
            if math.isfinite(score) and score > 0.0
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            RetrievedChunk(
                chunk=chunk,
                rank=rank,
                score=float(score),
                retriever=self.name,
                components={"bm25_score": float(score)},
            )
            for rank, (chunk, score) in enumerate(scored[:k], start=1)
        ]
