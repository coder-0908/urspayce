from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ChunkConfig, PipelineConfig, derive_collection_name
from src.errors import (
    CorruptDocumentError,
    EmptyDocumentError,
    LLMResponseFormatError,
    UnsupportedFormatError,
)
from src.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "data" / "raw_documents" / "sample_corpus"


def _cfg(strategy: str = "dense", **overrides) -> PipelineConfig:
    data = {
        "name": "test",
        "embedding_model": "hash",
        "chunk_size": 120,
        "chunk_overlap": 20,
        "strategy": strategy,
        "top_k": 5,
    }
    data.update(overrides)
    return PipelineConfig(**data)


def test_ingest_query_delete_flow(ctx) -> None:
    results = ctx.ingestion.ingest_directory(SAMPLE_DIR, ChunkConfig(120, 20))
    assert len(results) == 3
    assert all(r.status == "ok" for r in results)
    docs = ctx.registry.list_documents()
    assert len(docs) == 3

    dup = ctx.ingestion.ingest_file(SAMPLE_DIR / "helios_test_cell_notes.txt", ChunkConfig(120, 20))
    assert dup.status == "duplicate"
    assert len(ctx.registry.list_documents()) == 3

    for strategy in ("dense", "bm25", "hybrid"):
        pipeline = RAGPipeline(_cfg(strategy), ctx)
        answer = pipeline.answer("What is the cooling loop nominal pressure?")
        assert answer.retrieved, f"{strategy} returned no chunks"
        assert not answer.abstained
        assert answer.text
        assert answer.citations
        assert answer.citations[0].filename == "helios_test_cell_notes.txt"
        assert answer.timings["retrieval"] >= 0

    target = next(d for d in docs if d.filename == "helios_test_cell_notes.txt")
    ctx.ingestion.delete_document(target.doc_id)
    assert ctx.registry.get(target.doc_id) is None
    collection = derive_collection_name("hash", 120, 20)
    assert ctx.store.count(collection, target.doc_id) == 0
    assert not Path(target.processed_path).exists()
    assert not Path(target.raw_path).exists()
    assert ctx.ingestion.check_consistency() == []


def test_reindex_builds_new_collection_without_reupload(ctx) -> None:
    ctx.ingestion.ingest_directory(SAMPLE_DIR, ChunkConfig(120, 20))
    report = ctx.ingestion.reindex(ChunkConfig(60, 6))
    assert report.documents == 3
    assert report.reindexed == 3
    assert report.skipped == 0
    assert report.errors == []
    new_collection = derive_collection_name("hash", 60, 6)
    assert ctx.store.exists(new_collection)
    assert ctx.store.count(new_collection) > 0
    assert set(ctx.registry.all_collection_names()) == {
        derive_collection_name("hash", 120, 20),
        new_collection,
    }
    again = ctx.ingestion.reindex(ChunkConfig(60, 6))
    assert again.skipped == 3 and again.reindexed == 0
    replaced = ctx.ingestion.reindex(ChunkConfig(60, 6), replace=True)
    assert replaced.reindexed == 3


def test_bad_files_raise_typed_errors_and_batch_continues(ctx, tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        ctx.ingestion.ingest_file(empty, ChunkConfig(50, 5))

    bad_ext = tmp_path / "file.docx"
    bad_ext.write_bytes(b"not supported")
    with pytest.raises(UnsupportedFormatError):
        ctx.ingestion.ingest_file(bad_ext, ChunkConfig(50, 5))

    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4 broken content")
    with pytest.raises(CorruptDocumentError):
        ctx.ingestion.ingest_file(corrupt_pdf, ChunkConfig(50, 5))

    good = tmp_path / "good.txt"
    good.write_text("A valid short document about the battery bank and its 120 kWh capacity.")
    results = ctx.ingestion.ingest_directory(tmp_path, ChunkConfig(50, 5))
    statuses = {r.filename: r.status for r in results}
    assert statuses["good.txt"] == "ok"
    assert statuses["empty.txt"] == "error"
    assert statuses["broken.pdf"] == "error"
    assert statuses["file.docx"] == "error"
    assert len(ctx.registry.list_documents()) == 1


def test_image_only_pdf_reports_no_extractable_text(ctx, tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()
    with pytest.raises(EmptyDocumentError, match="no extractable text"):
        ctx.ingestion.ingest_file(pdf_path, ChunkConfig(50, 5))


def test_latin1_text_is_decoded(ctx, tmp_path: Path) -> None:
    path = tmp_path / "latin1.txt"
    path.write_bytes("Caf\u00e9 notes about pressure.".encode("cp1252"))
    result = ctx.ingestion.ingest_file(path, ChunkConfig(50, 5))
    assert result.status == "ok"


def test_llm_parse_failure_surfaces_typed_error(make_ctx) -> None:
    context = make_ctx(responses=["not json", "still not json"])
    context.ingestion.ingest_directory(SAMPLE_DIR, ChunkConfig(120, 20))
    pipeline = RAGPipeline(_cfg("dense"), context)
    with pytest.raises(LLMResponseFormatError):
        pipeline.answer("What is the cooling loop nominal pressure?")
