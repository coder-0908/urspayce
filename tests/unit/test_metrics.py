from __future__ import annotations

from src.evaluation.abstention import abstention_outcome
from src.evaluation.evidence import ResolvedSpan
from src.evaluation.retrieval_metrics import (
    KS,
    chunk_hit,
    chunk_hit_dict,
    doc_hit,
    hit_dict,
    hit_rate,
    span_coverage,
    span_recall,
)
from src.evaluation.stats import bootstrap_ci, paired_bootstrap_diff, percentile
from src.models import Chunk, RetrievedChunk


def _rc(chunk_id: str, doc_id: str, start: int, end: int, rank: int) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        filename=f"{doc_id}.txt",
        page=1,
        chunk_index=0,
        text="x" * (end - start),
        char_start=start,
        char_end=end,
        token_count=10,
        truncated_by_embedder=False,
    )
    return RetrievedChunk(chunk=chunk, rank=rank, score=1.0, retriever="dense")


def test_span_coverage_and_chunk_hit_threshold() -> None:
    span = ResolvedSpan("a", 1, 100, 200, "quote")
    rc = _rc("a:1:0", "a", 120, 180, 1)
    assert span_coverage(rc.chunk, span) == 0.6
    assert chunk_hit([rc], [span], k=1, min_coverage=0.5) is True
    assert chunk_hit([rc], [span], k=1, min_coverage=0.7) is False
    wrong_page = ResolvedSpan("a", 2, 100, 200, "quote")
    assert span_coverage(rc.chunk, wrong_page) == 0.0


def test_doc_hit_and_monotonicity() -> None:
    ranking = [_rc("d1:1:0", "x", 0, 10, 1), _rc("d2:1:0", "d1", 0, 10, 2)]
    assert doc_hit(ranking, ["d1"], 1) is False
    assert doc_hit(ranking, ["d1"], 2) is True
    hits = hit_dict(ranking, ["d1"])
    assert hits == {"3": True, "5": True, "10": True}
    for k in KS:
        assert hit_dict(ranking, ["d1"])[str(k)] is True


def test_span_recall_averages_best_coverage() -> None:
    spans = [
        ResolvedSpan("a", 1, 0, 100, "one"),
        ResolvedSpan("a", 1, 200, 300, "two"),
    ]
    ranking = [_rc("a:1:0", "a", 0, 100, 1)]
    assert span_recall(ranking, spans, k=1) == 0.5


def test_hit_rate_handles_empty() -> None:
    assert hit_rate([]) is None
    assert hit_rate([True, False, True, True]) == 75.0
    assert chunk_hit_dict([], [], 0.5) == {"3": False, "5": False, "10": False}


def test_abstention_outcomes() -> None:
    assert abstention_outcome(True, False) == "correct_answer"
    assert abstention_outcome(True, True) == "over_abstain"
    assert abstention_outcome(False, True) == "correct_abstain"
    assert abstention_outcome(False, False) == "wrong_answer"


def test_stats_helpers() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([], 50) is None
    ci = bootstrap_ci([1.0, 1.0, 1.0], n=100, seed=0)
    assert ci == (1.0, 1.0)
    diff = paired_bootstrap_diff([1.0, 0.8], [0.5, 0.4], n=100, seed=0)
    assert diff["estimate"] is not None and diff["estimate"] > 0
