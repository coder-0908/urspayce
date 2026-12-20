"""Retriever factory: strategy + reranker -> object graph (ARCHITECTURE §5)."""

from __future__ import annotations

from typing import Protocol

from src.config import PipelineConfig
from src.embeddings.base import Embedder
from src.errors import RetrievalError
from src.retrieval.base import Retriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import (
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    RerankingRetriever,
)
from src.retrieval.vector_store import VectorStore


class RetrievalContext(Protocol):
    embedder: Embedder
    store: VectorStore


def build_retriever(cfg: PipelineConfig, ctx: RetrievalContext) -> Retriever:
    collection = cfg.collection_name
    if not ctx.store.exists(collection):
        raise RetrievalError(
            f"Collection {collection!r} does not exist. Ingest documents first with the "
            "matching chunk configuration."
        )
    base: Retriever
    if cfg.strategy == "dense":
        base = DenseRetriever(ctx.embedder, ctx.store, collection)
    elif cfg.strategy == "bm25":
        base = BM25Retriever(ctx.store, collection)
    elif cfg.strategy == "hybrid":
        base = HybridRetriever(
            DenseRetriever(ctx.embedder, ctx.store, collection),
            BM25Retriever(ctx.store, collection),
            rrf_k=cfg.rrf_k,
            pool=cfg.candidate_pool,
        )
    else:  # pragma: no cover - validated in PipelineConfig
        raise RetrievalError(f"Unknown retrieval strategy: {cfg.strategy}")
    if cfg.reranker:
        model_id = (
            DEFAULT_RERANKER_MODEL if cfg.reranker in ("cross-encoder", "true") else cfg.reranker
        )
        base = RerankingRetriever(
            base, CrossEncoderReranker(model_id), pool=cfg.candidate_pool
        )
    return base
