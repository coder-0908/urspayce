"""Evaluation dataset schema, loading, and validation (ARCHITECTURE §9.2)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src.errors import DatasetError
from src.utils.hashing import file_sha256

Category = Literal["factoid", "explanatory", "numerical", "multi_hop", "ambiguous", "unanswerable"]
CATEGORIES: tuple[str, ...] = (
    "factoid",
    "explanatory",
    "numerical",
    "multi_hop",
    "ambiguous",
    "unanswerable",
)


class EvidenceItem(BaseModel):
    doc_id: str
    page: int | None = None
    quote: str = Field(min_length=1, max_length=400)


class EvalQuestion(BaseModel):
    id: str
    question: str = Field(min_length=1)
    category: Category
    answerable: bool
    split: Literal["dev", "test"]
    expected_answer: str | None = None
    expected_doc_ids: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    notes: str | None = None


class EvalDataset(BaseModel):
    dataset_version: str
    corpus_manifest_sha256: str | None = None
    created_at: str | None = None
    questions: list[EvalQuestion]


def load_dataset(path: Path) -> EvalDataset:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(f"Dataset not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Dataset is not valid JSON: {exc}") from exc
    try:
        return EvalDataset.model_validate(raw)
    except ValidationError as exc:
        raise DatasetError(f"Dataset schema validation failed:\n{exc}") from exc


def dataset_hash(path: Path) -> str:
    return file_sha256(Path(path))


def validate_dataset(
    dataset: EvalDataset,
    known_doc_ids: Iterable[str] | None = None,
    *,
    strict: bool = True,
) -> list[str]:
    """Return a list of validation problems (empty = valid).

    Strict mode also enforces the v1.0.0 composition rules (all categories,
    >= 15 % unanswerable, dev <= 25 %, quote length <= 300 chars).
    """
    problems: list[str] = []
    known: set[str] | None = set(known_doc_ids) if known_doc_ids is not None else None
    seen_ids: set[str] = set()
    for q in dataset.questions:
        if q.id in seen_ids:
            problems.append(f"{q.id}: duplicate question id")
        seen_ids.add(q.id)
        if not q.question.strip():
            problems.append(f"{q.id}: empty question text")
        if q.answerable:
            if not q.evidence:
                problems.append(f"{q.id}: answerable question has no evidence")
            if not q.expected_doc_ids:
                problems.append(f"{q.id}: answerable question has no expected_doc_ids")
        else:
            if q.evidence:
                problems.append(f"{q.id}: unanswerable question must have empty evidence")
            if q.expected_doc_ids:
                problems.append(f"{q.id}: unanswerable question must have empty expected_doc_ids")
            if q.category != "unanswerable":
                problems.append(f"{q.id}: unanswerable question should use category 'unanswerable'")
        for item in q.evidence:
            if item.doc_id not in q.expected_doc_ids:
                problems.append(
                    f"{q.id}: evidence doc_id {item.doc_id} not listed in expected_doc_ids"
                )
            if strict and len(item.quote) > 300:
                problems.append(f"{q.id}: evidence quote longer than 300 characters")
            if known is not None and item.doc_id not in known:
                problems.append(f"{q.id}: evidence doc_id {item.doc_id} not in registry")
        for doc_id in q.expected_doc_ids:
            if known is not None and doc_id not in known:
                problems.append(f"{q.id}: expected doc_id {doc_id} not in registry")

    if not dataset.questions:
        problems.append("dataset has no questions")
        return problems

    if strict:
        present_categories = {q.category for q in dataset.questions}
        missing = [c for c in CATEGORIES if c not in present_categories]
        if missing:
            problems.append(f"missing categories: {', '.join(missing)}")
        n = len(dataset.questions)
        unanswerable = sum(1 for q in dataset.questions if not q.answerable)
        if unanswerable / n < 0.15:
            problems.append(
                f"unanswerable ratio {unanswerable}/{n} is below 15 %"
            )
        dev = sum(1 for q in dataset.questions if q.split == "dev")
        if dev / n > 0.25:
            problems.append(f"dev split ratio {dev}/{n} is above 25 %")
    return problems


def questions_for_split(dataset: EvalDataset, split: str | None) -> list[EvalQuestion]:
    if split is None:
        return list(dataset.questions)
    return [q for q in dataset.questions if q.split == split]
