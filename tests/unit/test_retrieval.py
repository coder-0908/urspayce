from __future__ import annotations

import numpy as np

from src.config import ChunkConfig
from src.embeddings import build_embedder
from src.models import Chunk, RetrievedChunk
from src.retrieval.bm25 import BM25Retriever, invalidate_bm25
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import InMemoryVectorStore


def _chunk(chunk_id: str, doc_id: str, text: str, index: int = 0) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        filename=f"{doc_id}.txt",
        page=None,
        chunk_index=index,
        text=text,
        char_start=0,
        char_end=len(text),
        token_count=len(text.split()),
        truncated_by_embedder=False,
    )


class _ListRetriever:
    def __init__(self, name: str, items: list[tuple[str, str]]) -> None:
        self.name = name
        self._items = items

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk=_chunk(chunk_id, chunk_id, chunk_id),
                rank=rank,
                score=float(100 - rank),
                retriever=self.name,
            )
            for rank, (chunk_id, _) in enumerate(self._items[:k], start=1)
        ]


def test_hybrid_rrf_fuses_ranks() -> None:
    dense = _ListRetriever("dense", [("A", ""), ("B", "")])
    sparse = _ListRetriever("bm25", [("B", ""), ("C", "")])
    hybrid = HybridRetriever(dense, sparse, rrf_k=60, pool=30)
    results = hybrid.retrieve("query", 3)
    assert [r.chunk.chunk_id for r in results] == ["B", "A", "C"]
    assert results[0].components["dense_rank"] == 2.0
    assert results[0].components["bm25_rank"] == 1.0
    assert results[0].score > results[1].score > results[2].score


def test_hybrid_tie_break_is_deterministic() -> None:
    dense = _ListRetriever("dense", [("A", ""), ("B", "")])
    sparse = _ListRetriever("bm25", [("B", ""), ("A", "")])
    hybrid = HybridRetriever(dense, sparse, rrf_k=60, pool=30)
    results = hybrid.retrieve("query", 2)
    assert [r.chunk.chunk_id for r in results] == ["A", "B"]
    assert results[0].score == results[1].score


def _store_with_chunks() -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    store.ensure_collection("c", "hashing-offline", 384, 50, 5)
    embedder = build_embedder("hash")
    chunks = [
        _chunk("a:0:0", "a", "The cooling loop nominal pressure is 2.4 bar."),
        _chunk("b:0:0", "b", "The backup battery bank stores 120 kWh."),
        _chunk("c:0:0", "c", "Telescope dome opens at 20:30 UTC every clear night."),
    ]
    store.add("c", chunks, embedder.embed_documents([c.text for c in chunks]))
    return store


def test_bm25_ranks_keyword_match_first() -> None:
    store = _store_with_chunks()
    retriever = BM25Retriever(store, "c")
    results = retriever.retrieve("cooling loop pressure", 3)
    assert results
    assert results[0].chunk.chunk_id == "a:0:0"
    assert results[0].score > 0


def test_bm25_invalidation_after_delete() -> None:
    store = _store_with_chunks()
    retriever = BM25Retriever(store, "c")
    assert retriever.retrieve("battery bank", 3)[0].chunk.chunk_id == "b:0:0"
    store.delete("c", "b")
    retriever.invalidate()
    results = retriever.retrieve("battery bank", 3)
    assert all(r.chunk.chunk_id != "b:0:0" for r in results)
    invalidate_bm25()


def test_dense_retrieval_returns_ranked_chunks() -> None:
    store = _store_with_chunks()
    embedder = build_embedder("hash")
    retriever = DenseRetriever(embedder, store, "c")
    results = retriever.retrieve("battery bank kWh", 2)
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[0].score >= results[1].score


def test_embedder_outputs_are_l2_normalised() -> None:
    embedder = build_embedder("hash")
    vecs = embedder.embed_documents(["alpha beta", "gamma delta"])
    assert vecs.shape == (2, 384)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    query = embedder.embed_query("alpha beta")
    assert np.isclose(np.linalg.norm(query), 1.0, atol=1e-5)
    assert ChunkConfig(10, 1).chunk_size == 10
