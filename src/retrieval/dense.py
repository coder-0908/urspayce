"""Dense retrieval over Chroma / VectorStore (DEC-007)."""

from __future__ import annotations

from src.embeddings.base import Embedder
from src.models import RetrievedChunk
from src.retrieval.base import Retriever
from src.retrieval.vector_store import VectorStore


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, embedder: Embedder, store: VectorStore, collection: str) -> None:
        self.embedder = embedder
        self.store = store
        self.collection = collection

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []
        vector = self.embedder.embed_query(query)
        hits = self.store.query(self.collection, vector, k)
        return [
            RetrievedChunk(
                chunk=chunk,
                rank=rank,
                score=float(score),
                retriever=self.name,
                components={"dense_score": float(score)},
            )
            for rank, (chunk, score) in enumerate(hits, start=1)
        ]
