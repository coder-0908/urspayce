from __future__ import annotations

import pytest

from src.config import ChunkConfig
from src.errors import ConfigError
from src.ingestion.chunker import Chunker
from src.models import Page
from src.utils.tokens import simple_token_count


def _chunker(size: int = 20, overlap: int = 4) -> Chunker:
    return Chunker(simple_token_count, ChunkConfig(chunk_size=size, chunk_overlap=overlap))


def test_chunk_config_validation() -> None:
    with pytest.raises(ConfigError):
        ChunkConfig(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ConfigError):
        ChunkConfig(chunk_size=10, chunk_overlap=10)
    with pytest.raises(ConfigError):
        ChunkConfig(chunk_size=10, chunk_overlap=-1)


def test_chunks_have_valid_offsets_and_never_cross_pages() -> None:
    pages = [
        Page("doc1", 1, "Alpha beta gamma delta. Epsilon zeta eta theta."),
        Page("doc1", 2, "Iota kappa lambda mu. Nu xi omicron pi."),
    ]
    chunks = _chunker(size=8, overlap=2).split(
        "doc1", "sample.txt", pages, source_type="txt", max_tokens=100
    )
    assert chunks
    for chunk in chunks:
        page = next(p for p in pages if p.page == chunk.page)
        assert page.text[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.text.strip()
        assert chunk.chunk_id.startswith(f"doc1:{chunk.page}:")
    assert {c.page for c in chunks} == {1, 2}
    first_page_indices = [c.chunk_index for c in chunks if c.page == 1]
    assert first_page_indices == list(range(len(first_page_indices)))


def test_overlap_repeats_tail_of_previous_chunk() -> None:
    page_text = (
        "One two three four. Five six seven eight. Nine ten eleven twelve. "
        "Thirteen fourteen fifteen sixteen."
    )
    chunks = _chunker(size=12, overlap=5).split("d", "f.txt", [Page("d", None, page_text)])
    assert len(chunks) >= 2
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.char_start < prev.char_end
        assert nxt.char_start > prev.char_start


def test_truncation_flag_and_non_paginated_id() -> None:
    text = "word " * 60
    chunks = _chunker(size=30, overlap=0).split(
        "d", "f.txt", [Page("d", None, text)], max_tokens=10
    )
    assert chunks
    assert all(c.truncated_by_embedder for c in chunks)
    assert all(c.chunk_id.startswith("d:0:") for c in chunks)
    assert all(c.page is None for c in chunks)


def test_terminates_on_long_unpunctuated_text() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    chunks = _chunker(size=25, overlap=5).split("d", "f.txt", [Page("d", 1, text)])
    assert len(chunks) > 5
    assert all(c.text for c in chunks)
    assert len(chunks) < 500


def test_markdown_section_metadata() -> None:
    text = "# Title\n\nIntro paragraph here.\n\n## Details\n\nThe details are in this section."
    chunks = _chunker(size=8, overlap=0).split(
        "d", "f.md", [Page("d", None, text)], source_type="md"
    )
    assert chunks[0].section == "Title"
    assert any(c.section == "Details" for c in chunks)
