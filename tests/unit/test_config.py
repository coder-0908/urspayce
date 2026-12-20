from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    ChunkConfig,
    PipelineConfig,
    Settings,
    derive_collection_name,
    load_experiment_config,
)
from src.errors import ConfigError
from src.experiments.grid import expand


def test_config_hash_ignores_name_and_changes_with_params() -> None:
    a = PipelineConfig(name="one", embedding_model="hash", top_k=5)
    b = PipelineConfig(name="two", embedding_model="hash", top_k=5)
    c = PipelineConfig(name="one", embedding_model="hash", top_k=10)
    assert a.config_hash == b.config_hash
    assert a.config_hash != c.config_hash


def test_pipeline_config_validation() -> None:
    with pytest.raises(ConfigError):
        PipelineConfig(strategy="magic")
    with pytest.raises(ConfigError):
        PipelineConfig(top_k=0)
    with pytest.raises(ConfigError):
        PipelineConfig(chunk_size=10, chunk_overlap=10)
    with pytest.raises(ConfigError):
        PipelineConfig(top_k=10, candidate_pool=5)
    assert ChunkConfig(500, 50).chunk_overlap == 50


def test_collection_name_derivation() -> None:
    assert (
        derive_collection_name("sentence-transformers/all-MiniLM-L6-v2", 500, 50)
        == "chunks__all-minilm-l6-v2__cs500_ov50"
    )


def test_experiment_config_load_and_expand() -> None:
    root = Path(__file__).resolve().parents[2]
    settings = Settings(embedding_model="hash")
    exp = load_experiment_config(root / "experiments" / "configs" / "exp1_chunk_size.toml", settings)
    configs = expand(exp)
    assert len(configs) == 3
    sizes = {c.chunk_size for c in configs}
    assert sizes == {300, 500, 800}
    assert all(c.embedding_model == "hash" for c in configs)
    assert len({c.config_hash for c in configs}) == 3
    assert configs[1].name.startswith("exp1_chunk_size__")


def test_experiment_expand_deduplicates() -> None:
    root = Path(__file__).resolve().parents[2]
    settings = Settings(embedding_model="hash")
    exp = load_experiment_config(root / "experiments" / "configs" / "exp2_top_k.toml", settings)
    configs = expand(exp)
    assert [c.top_k for c in configs] == [5, 3, 10]
