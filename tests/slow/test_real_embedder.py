"""Slow tests: real sentence-transformers embedder (downloads model once)."""

from __future__ import annotations

import numpy as np
import pytest

from src.embeddings import build_embedder

pytestmark = pytest.mark.slow


def test_real_embedder_dim_and_normalisation() -> None:
    embedder = build_embedder("sentence-transformers/all-MiniLM-L6-v2")
    assert embedder.dim == 384
    vectors = embedder.embed_documents(["The cooling loop pressure is 2.4 bar.", "Battery bank"])
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    query = embedder.embed_query("cooling loop pressure")
    assert np.isclose(np.linalg.norm(query), 1.0, atol=1e-4)
    assert embedder.token_len("hello world") >= 2
