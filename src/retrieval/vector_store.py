"""VectorStore interface and in-memory implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from src.errors import EmbeddingModelMismatchError, VectorStoreError
from src.models import Chunk, CollectionInfo


class VectorStore(ABC):
    @abstractmethod
    def ensure_collection(
        self,
        name: str,
        embedder_id: str,
        dim: int,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None: ...

    @abstractmethod
    def exists(self, name: str) -> bool: ...

    @abstractmethod
    def collection_info(self, name: str) -> CollectionInfo | None: ...

    @abstractmethod
    def add(self, collection: str, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...

    @abstractmethod
    def query(self, collection: str, vector: np.ndarray, n: int) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def get_all(self, collection: str) -> list[Chunk]: ...

    @abstractmethod
    def delete(self, collection: str, doc_id: str) -> int: ...

    @abstractmethod
    def count(self, collection: str, doc_id: str | None = None) -> int: ...

    @abstractmethod
    def list_collections(self) -> list[CollectionInfo]: ...

    @abstractmethod
    def delete_collection(self, name: str) -> None: ...


@dataclass
class _InMemoryCollection:
    embedder_id: str
    dim: int
    chunk_size: int
    chunk_overlap: int
    records: dict[str, tuple[Chunk, np.ndarray]]


class InMemoryVectorStore(VectorStore):
    """Reference implementation used by tests and offline demos."""

    def __init__(self) -> None:
        self._collections: dict[str, _InMemoryCollection] = {}

    def ensure_collection(
        self, name: str, embedder_id: str, dim: int, chunk_size: int, chunk_overlap: int
    ) -> None:
        existing = self._collections.get(name)
        if existing is not None:
            if existing.embedder_id != embedder_id or existing.dim != dim:
                raise EmbeddingModelMismatchError(
                    f"Collection {name!r} uses embedder {existing.embedder_id!r} "
                    f"(dim {existing.dim}); configured {embedder_id!r} (dim {dim}). Re-index."
                )
            return
        self._collections[name] = _InMemoryCollection(
            embedder_id=embedder_id,
            dim=dim,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            records={},
        )

    def exists(self, name: str) -> bool:
        return name in self._collections

    def _get(self, name: str) -> _InMemoryCollection:
        if name not in self._collections:
            raise VectorStoreError(f"Collection not found: {name}")
        return self._collections[name]

    def collection_info(self, name: str) -> CollectionInfo | None:
        col = self._collections.get(name)
        if col is None:
            return None
        return CollectionInfo(
            name=name,
            embedder_id=col.embedder_id,
            embedding_dim=col.dim,
            chunk_size=col.chunk_size,
            chunk_overlap=col.chunk_overlap,
            n_chunks=len(col.records),
        )

    def add(self, collection: str, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        col = self._get(collection)
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunks and embeddings length mismatch")
        if len(chunks) == 0:
            return
        if embeddings.shape[1] != col.dim:
            raise EmbeddingModelMismatchError(
                f"Embedding dim {embeddings.shape[1]} != collection dim {col.dim}"
            )
        for chunk, vec in zip(chunks, embeddings, strict=True):
            col.records[chunk.chunk_id] = (chunk, np.asarray(vec, dtype=np.float32).copy())

    def query(self, collection: str, vector: np.ndarray, n: int) -> list[tuple[Chunk, float]]:
        col = self._get(collection)
        vector = np.asarray(vector, dtype=np.float32)
        scored: list[tuple[Chunk, float]] = []
        for chunk, emb in col.records.values():
            scored.append((chunk, float(np.dot(vector, emb))))
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[: max(0, n)]

    def get_all(self, collection: str) -> list[Chunk]:
        col = self._get(collection)
        return sorted(
            (chunk for chunk, _ in col.records.values()),
            key=lambda c: (c.doc_id, c.chunk_id),
        )

    def delete(self, collection: str, doc_id: str) -> int:
        col = self._get(collection)
        ids = [cid for cid, (chunk, _) in col.records.items() if chunk.doc_id == doc_id]
        for cid in ids:
            del col.records[cid]
        return len(ids)

    def count(self, collection: str, doc_id: str | None = None) -> int:
        col = self._get(collection)
        if doc_id is None:
            return len(col.records)
        return sum(1 for chunk, _ in col.records.values() if chunk.doc_id == doc_id)

    def list_collections(self) -> list[CollectionInfo]:
        infos = []
        for name in sorted(self._collections):
            info = self.collection_info(name)
            if info is not None:
                infos.append(info)
        return infos

    def delete_collection(self, name: str) -> None:
        self._collections.pop(name, None)
