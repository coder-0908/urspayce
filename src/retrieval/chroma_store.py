"""ChromaDB persistent vector store (DEC-003)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.errors import EmbeddingModelMismatchError, VectorStoreError
from src.models import Chunk, CollectionInfo
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)
_HNSW_METADATA_KEY = "hnsw:space"


class ChromaStore(VectorStore):
    def __init__(self, persist_dir: Path) -> None:
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise VectorStoreError(
                "chromadb is not installed. Install requirements.txt to use ChromaDB."
            ) from exc
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._persist_dir = persist_dir

    def _collection(self, name: str) -> Any:
        try:
            return self._client.get_collection(name)
        except Exception as exc:
            raise VectorStoreError(f"Collection not found: {name}") from exc

    def exists(self, name: str) -> bool:
        try:
            self._client.get_collection(name)
            return True
        except Exception:
            return False

    def ensure_collection(
        self, name: str, embedder_id: str, dim: int, chunk_size: int, chunk_overlap: int
    ) -> None:
        try:
            existing = self._client.get_collection(name)
        except Exception:
            existing = None
        if existing is not None:
            meta = dict(existing.metadata or {})
            stored_model = meta.get("embedder_id")
            stored_dim = meta.get("embedding_dim")
            if stored_model != embedder_id or int(stored_dim or 0) != dim:
                raise EmbeddingModelMismatchError(
                    f"Collection {name!r} was built with embedder {stored_model!r} "
                    f"(dim {stored_dim}); configured {embedder_id!r} (dim {dim}). "
                    "Re-index with the new model or check EMBEDDING_MODEL."
                )
            return
        metadata = {
            _HNSW_METADATA_KEY: "cosine",
            "embedder_id": embedder_id,
            "embedding_dim": int(dim),
            "chunk_size": int(chunk_size),
            "chunk_overlap": int(chunk_overlap),
            "schema_version": 1,
        }
        try:
            self._client.get_or_create_collection(name=name, metadata=metadata)
        except Exception as exc:
            raise VectorStoreError(f"Could not create collection {name}: {exc}") from exc

    def collection_info(self, name: str) -> CollectionInfo | None:
        try:
            col = self._client.get_collection(name)
        except Exception:
            return None
        meta = dict(col.metadata or {})
        return CollectionInfo(
            name=name,
            embedder_id=str(meta.get("embedder_id", "")),
            embedding_dim=int(meta.get("embedding_dim", 0) or 0),
            chunk_size=int(meta.get("chunk_size", 0) or 0),
            chunk_overlap=int(meta.get("chunk_overlap", 0) or 0),
            n_chunks=int(col.count()),
        )

    def add(self, collection: str, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        col = self._collection(collection)
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunks and embeddings length mismatch")
        if not chunks:
            return
        try:
            col.upsert(
                ids=[c.chunk_id for c in chunks],
                embeddings=[np.asarray(v, dtype=np.float32).tolist() for v in embeddings],
                documents=[c.text for c in chunks],
                metadatas=[c.to_metadata() for c in chunks],
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to add chunks to {collection}: {exc}") from exc

    def query(self, collection: str, vector: np.ndarray, n: int) -> list[tuple[Chunk, float]]:
        col = self._collection(collection)
        total = int(col.count())
        if total == 0 or n <= 0:
            return []
        try:
            res = col.query(
                query_embeddings=[np.asarray(vector, dtype=np.float32).tolist()],
                n_results=min(n, total),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Query failed on {collection}: {exc}") from exc
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        ids = (res.get("ids") or [[]])[0]
        out: list[tuple[Chunk, float]] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists, strict=True):
            chunk = Chunk.from_metadata(cid, text, meta or {})
            out.append((chunk, 1.0 - float(dist)))
        return out

    def get_all(self, collection: str) -> list[Chunk]:
        col = self._collection(collection)
        try:
            res = col.get(include=["documents", "metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"Could not read {collection}: {exc}") from exc
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        chunks = [
            Chunk.from_metadata(cid, text or "", meta or {})
            for cid, text, meta in zip(ids, docs, metas, strict=True)
        ]
        chunks.sort(key=lambda c: (c.doc_id, c.chunk_id))
        return chunks

    def delete(self, collection: str, doc_id: str) -> int:
        col = self._collection(collection)
        try:
            before = self.count(collection, doc_id)
            col.delete(where={"doc_id": doc_id})
            return before
        except Exception as exc:
            raise VectorStoreError(f"Delete failed on {collection}: {exc}") from exc

    def count(self, collection: str, doc_id: str | None = None) -> int:
        col = self._collection(collection)
        if doc_id is None:
            return int(col.count())
        res = col.get(where={"doc_id": doc_id}, include=[])
        return len(res.get("ids") or [])

    def list_collections(self) -> list[CollectionInfo]:
        infos: list[CollectionInfo] = []
        raw = self._client.list_collections()
        for entry in raw:
            name = getattr(entry, "name", entry)
            info = self.collection_info(str(name))
            if info is not None:
                infos.append(info)
        infos.sort(key=lambda i: i.name)
        return infos

    def delete_collection(self, name: str) -> None:
        try:
            self._client.delete_collection(name)
        except Exception as exc:
            raise VectorStoreError(f"Could not delete collection {name}: {exc}") from exc
