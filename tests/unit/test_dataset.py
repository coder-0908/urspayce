from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.errors import DatasetError, EvidenceResolutionError
from src.evaluation.dataset import EvalDataset, load_dataset, validate_dataset
from src.evaluation.evidence import EvidenceResolver
from src.models import Page
from src.utils.hashing import file_sha256


def _write_dataset(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "dataset_v1.0.0.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _base_payload() -> dict:
    return {
        "dataset_version": "1.0.0",
        "created_at": "2026-01-01",
        "questions": [
            {
                "id": "q-1",
                "question": "What is the token limit?",
                "category": "factoid",
                "answerable": True,
                "split": "test",
                "expected_answer": "512",
                "expected_doc_ids": ["doc1"],
                "evidence": [{"doc_id": "doc1", "page": 1, "quote": "hard limit of 512 tokens"}],
            },
            {
                "id": "q-2",
                "question": "What is missing?",
                "category": "unanswerable",
                "answerable": False,
                "split": "test",
                "expected_doc_ids": [],
                "evidence": [],
            },
        ],
    }


def test_load_dataset_and_validation_rules(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path, _base_payload())
    dataset = load_dataset(path)
    assert isinstance(dataset, EvalDataset)
    assert validate_dataset(dataset, known_doc_ids={"doc1"}, strict=False) == []
    strict_problems = validate_dataset(dataset, known_doc_ids={"doc1"}, strict=True)
    assert any("missing categories" in p for p in strict_problems)
    bad = _base_payload()
    bad["questions"][0]["evidence"] = []
    dataset_bad = EvalDataset.model_validate(bad)
    problems = validate_dataset(dataset_bad, strict=False)
    assert any("no evidence" in p for p in problems)


def test_load_dataset_rejects_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_evidence_resolver_resolves_offsets() -> None:
    page_text = "Intro text. The hard limit of 512 tokens applies here. Closing words."
    resolver = EvidenceResolver(pages_by_doc={"doc1": [Page("doc1", 1, page_text)]})
    dataset = EvalDataset.model_validate(_base_payload())
    spans = resolver.resolve_all(dataset)
    assert len(spans["q-1"]) == 1
    span = spans["q-1"][0]
    assert page_text[span.char_start : span.char_end] == "hard limit of 512 tokens"
    assert spans["q-2"] == []


def test_evidence_resolver_rejects_missing_and_ambiguous() -> None:
    resolver = EvidenceResolver(
        pages_by_doc={
            "doc1": [Page("doc1", 1, "repeat me repeat me and something else")]
        }
    )
    with pytest.raises(EvidenceResolutionError):
        resolver.resolve_item("doc1", 1, "not present")
    with pytest.raises(EvidenceResolutionError):
        resolver.resolve_item("doc1", 1, "repeat me")
    with pytest.raises(EvidenceResolutionError):
        resolver.resolve_item("doc1", 2, "repeat me")


def test_sample_dataset_validates_with_corpus(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    dataset_path = root / "data" / "evaluation" / "dataset_v1.0.0.json"
    dataset = load_dataset(dataset_path)
    known = set()
    for path in (root / "data" / "raw_documents" / "sample_corpus").iterdir():
        known.add(file_sha256(path)[:12])
    assert validate_dataset(dataset, known_doc_ids=known, strict=True) == []
