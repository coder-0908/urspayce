"""Deterministic retrieval metrics (FR-EVAL-02..04, FLOW §4)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.evaluation.evidence import ResolvedSpan
from src.models import Chunk, RetrievedChunk

KS: tuple[int, ...] = (3, 5, 10)


def _same_page(chunk: Chunk, span: ResolvedSpan) -> bool:
    chunk_page = -1 if chunk.page is None else int(chunk.page)
    span_page = -1 if span.page is None else int(span.page)
    return chunk_page == span_page


def span_coverage(chunk: Chunk, span: ResolvedSpan) -> float:
    """Fraction of an evidence span covered by a chunk (char offsets)."""
    if chunk.doc_id != span.doc_id or not _same_page(chunk, span):
        return 0.0
    if span.length <= 0:
        return 0.0
    overlap = min(chunk.char_end, span.char_end) - max(chunk.char_start, span.char_start)
    if overlap <= 0:
        return 0.0
    return min(1.0, overlap / span.length)


def doc_hit(
    ranking: Sequence[RetrievedChunk], expected_doc_ids: Iterable[str], k: int
) -> bool:
    expected = set(expected_doc_ids)
    if not expected:
        return False
    return any(item.chunk.doc_id in expected for item in ranking[:k])


def chunk_hit(
    ranking: Sequence[RetrievedChunk],
    spans: Sequence[ResolvedSpan],
    k: int,
    min_coverage: float = 0.5,
) -> bool:
    if not spans:
        return False
    for item in ranking[:k]:
        for span in spans:
            if span_coverage(item.chunk, span) >= min_coverage:
                return True
    return False


def span_recall(
    ranking: Sequence[RetrievedChunk], spans: Sequence[ResolvedSpan], k: int
) -> float:
    """Mean over evidence spans of the best coverage in the top-k ranking."""
    if not spans:
        return 0.0
    top = ranking[:k]
    recalls = [
        max((span_coverage(item.chunk, span) for item in top), default=0.0)
        for span in spans
    ]
    return sum(recalls) / len(recalls)


def hit_rate(flags: Sequence[bool]) -> float | None:
    """Percentage of hits, or None when there are no queries in the denominator."""
    if not flags:
        return None
    return round(100.0 * sum(1 for f in flags if f) / len(flags), 2)


def hit_dict(ranking: Sequence[RetrievedChunk], expected_doc_ids: Iterable[str]) -> dict[str, bool]:
    return {str(k): doc_hit(ranking, expected_doc_ids, k) for k in KS}


def chunk_hit_dict(
    ranking: Sequence[RetrievedChunk],
    spans: Sequence[ResolvedSpan],
    min_coverage: float = 0.5,
) -> dict[str, bool]:
    return {str(k): chunk_hit(ranking, spans, k, min_coverage) for k in KS}
