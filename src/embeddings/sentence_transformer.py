"""sentence-transformers embedder (all-MiniLM-L6-v2 by default)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.embeddings.base import Embedder
from src.errors import ConfigError

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder(Embedder):
    """Lazy wrapper around sentence_transformers.SentenceTransformer.

    Sets max_seq_length=512 and exposes max_tokens so chunks that still exceed
    the limit are flagged (DEC-004).
    """

    def __init__(self, model_id: str, *, batch_size: int = 32, max_tokens: int = 512) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ConfigError(
                "sentence-transformers is not installed. Install requirements.txt "
                "or set EMBEDDING_MODEL=hash for an offline demo."
            ) from exc
        self.model_id = model_id
        self.batch_size = batch_size
        self._model: Any = SentenceTransformer(model_id)
        try:
            self._model.max_seq_length = max_tokens
        except Exception:  # pragma: no cover - model-specific attribute
            logger.warning("Could not set max_seq_length", exc_info=True)
        self.max_tokens = int(getattr(self._model, "max_seq_length", max_tokens) or max_tokens)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        dim = get_dim() if get_dim is not None else None
        if dim is None:
            raise ConfigError(f"Could not determine embedding dimension for {model_id}")
        self.dim = int(dim)
        self._tokenizer = getattr(self._model, "tokenizer", None)

    def token_len(self, text: str) -> int:
        if self._tokenizer is None:
            return max(1, len(text.split()))
        try:
            ids = self._tokenizer.encode(text, add_special_tokens=False, truncation=False)
        except TypeError:  # pragma: no cover - tokenizer signature variants
            ids = self._tokenizer.encode(text, add_special_tokens=False)
        return int(len(ids))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vector = self._model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)
