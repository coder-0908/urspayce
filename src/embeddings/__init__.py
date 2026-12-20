"""Embedder registry (ARCHITECTURE §11)."""

from __future__ import annotations

from src.embeddings.base import Embedder, HashingEmbedder
from src.embeddings.sentence_transformer import SentenceTransformerEmbedder

_OFFLINE_MODEL_IDS = {"hash", "offline-hash", "hashing"}


def build_embedder(model_id: str, batch_size: int = 32) -> Embedder:
    """Build the embedder named by EMBEDDING_MODEL."""
    if model_id.lower() in _OFFLINE_MODEL_IDS:
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_id, batch_size=batch_size)
