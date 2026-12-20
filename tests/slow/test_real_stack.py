"""Slow end-to-end test: real MiniLM embedder + ChromaDB + fake LLM."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ChunkConfig, Paths, PipelineConfig, Settings
from src.evaluation.dataset import load_dataset
from src.evaluation.runner import EvaluationRunner
from src.generation.fake_client import FakeLLMClient
from src.pipeline import RAGPipeline, build_context
from src.retrieval.chroma_store import ChromaStore

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "data" / "raw_documents" / "sample_corpus"
DATASET_PATH = ROOT / "data" / "evaluation" / "dataset_v1.0.0.json"

pytestmark = pytest.mark.slow


def test_real_chroma_embedder_eval_smoke(tmp_path: Path) -> None:
    settings = Settings(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        llm_provider="fake",
        llm_model="fake-model",
        judge_provider="fake",
        judge_model="fake-model",
        llm_cache_enabled=False,
    )
    paths = Paths(root=tmp_path)
    ctx = build_context(
        settings, paths, llm=FakeLLMClient(), judge=FakeLLMClient(), registry=None
    )
    try:
        assert isinstance(ctx.store, ChromaStore)
        results = ctx.ingestion.ingest_directory(SAMPLE_DIR, ChunkConfig(500, 50))
        assert [r.status for r in results] == ["ok", "ok", "ok"]
        collection = "chunks__all-minilm-l6-v2__cs500_ov50"
        assert ctx.store.exists(collection)
        assert ctx.store.count(collection) > 0

        cfg = PipelineConfig(
            name="smoke",
            embedding_model=settings.embedding_model,
            strategy="hybrid",
            top_k=5,
            chunk_size=500,
            chunk_overlap=50,
        )
        pipeline = RAGPipeline(cfg, ctx)
        answer = pipeline.answer("What is the cooling loop nominal pressure?")
        assert answer.retrieved
        assert not answer.abstained
        assert answer.citations
        assert answer.citations[0].filename == "helios_test_cell_notes.txt"

        dataset = load_dataset(DATASET_PATH)
        run_dir = EvaluationRunner(ctx).run(
            cfg, dataset, dataset_path=DATASET_PATH, split="dev", run_id="real-smoke"
        )
        assert (run_dir / "summary.json").exists()
        import json

        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["n_questions"] == 2
        assert summary["n_errors"] == 0
        assert summary["hit_rate"]["doc"]["5"] == 100.0
    finally:
        ctx.close()
