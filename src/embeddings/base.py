"""Embedder interface and deterministic offline embedder."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

import numpy as np

from src.utils.tokens import simple_token_count

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(ABC):
    """Embeds documents/queries into an L2-normalised vector space."""

    model_id: str
    dim: int
    max_tokens: int

    @abstractmethod
    def token_len(self, text: str) -> int:
        """Token count using the same tokenizer as the model."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) array of L2-normalised embeddings."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return a (dim,) L2-normalised embedding."""

    def token_counter(self, text: str) -> int:
        return self.token_len(text)


class HashingEmbedder(Embedder):
    """Deterministic bag-of-words hashing embedder for tests and offline demos.

    It needs no model download. It is not a semantic embedder; use the
    sentence-transformers model for real retrieval quality.
    """

    def __init__(self, dim: int = 384, max_tokens: int = 512) -> None:
        self.model_id = "hashing-offline"
        self.dim = dim
        self.max_tokens = max_tokens

    def token_len(self, text: str) -> int:
        return simple_token_count(text)

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in _TOKEN_RE.findall(text.lower()):
            idx = abs(hash_stable(token)) % self.dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)


def hash_stable(token: str) -> int:
    """Stable across processes (Python's built-in hash is salted)."""
    h = 2166136261
    for ch in token:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h
