"""Evidence quote resolution against processed page text (FLOW §4, DEC-013)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.errors import DatasetError, EvidenceResolutionError
from src.evaluation.dataset import EvalDataset, EvalQuestion
from src.models import Page
from src.utils.text import normalize


@dataclass(frozen=True)
class ResolvedSpan:
    doc_id: str
    page: int | None
    char_start: int
    char_end: int
    quote: str

    @property
    def length(self) -> int:
        return self.char_end - self.char_start


class EvidenceResolver:
    def __init__(
        self,
        processed_dir: Path | None = None,
        pages_by_doc: Mapping[str, list[Page]] | None = None,
    ) -> None:
        self._processed_dir = processed_dir
        self._pages_by_doc: dict[str, list[Page]] = dict(pages_by_doc or {})
        if self._processed_dir is not None:
            self._processed_dir = Path(self._processed_dir)

    def _pages(self, doc_id: str) -> list[Page]:
        if doc_id in self._pages_by_doc:
            return self._pages_by_doc[doc_id]
        if self._processed_dir is None:
            raise DatasetError(f"No processed text source configured for doc_id {doc_id}")
        path = self._processed_dir / f"{doc_id}.json"
        if not path.exists():
            raise DatasetError(f"Processed text not found for doc_id {doc_id}: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        pages = [
            Page(doc_id=doc_id, page=item.get("page"), text=str(item.get("text", "")))
            for item in payload.get("pages", [])
        ]
        self._pages_by_doc[doc_id] = pages
        return pages

    def resolve_item(self, doc_id: str, page: int | None, quote: str) -> ResolvedSpan:
        norm_quote = normalize(quote)
        if not norm_quote:
            raise EvidenceResolutionError(f"Empty evidence quote for doc_id {doc_id}")
        pages = self._pages(doc_id)
        if page is not None:
            candidates = [p for p in pages if p.page == page]
            if not candidates:
                raise EvidenceResolutionError(
                    f"Page {page} not found in processed text for doc_id {doc_id}"
                )
        else:
            candidates = list(pages)
        matches: list[tuple[Page, int]] = []
        for candidate in candidates:
            text = normalize(candidate.text)
            start = 0
            while True:
                pos = text.find(norm_quote, start)
                if pos == -1:
                    break
                matches.append((candidate, pos))
                start = pos + 1
        if not matches:
            raise EvidenceResolutionError(
                f"Quote not found for doc_id {doc_id} page {page}: {quote[:80]!r}"
            )
        if len(matches) > 1:
            raise EvidenceResolutionError(
                f"Quote is ambiguous ({len(matches)} matches) for doc_id {doc_id} "
                f"page {page}: {quote[:80]!r}"
            )
        match_page, start = matches[0]
        return ResolvedSpan(
            doc_id=doc_id,
            page=match_page.page,
            char_start=start,
            char_end=start + len(norm_quote),
            quote=quote,
        )

    def resolve(self, question: EvalQuestion) -> list[ResolvedSpan]:
        spans: list[ResolvedSpan] = []
        for item in question.evidence:
            spans.append(self.resolve_item(item.doc_id, item.page, item.quote))
        return spans

    def resolve_all(self, dataset: EvalDataset) -> dict[str, list[ResolvedSpan]]:
        resolved: dict[str, list[ResolvedSpan]] = {}
        failures: list[str] = []
        for question in dataset.questions:
            if not question.answerable:
                resolved[question.id] = []
                continue
            try:
                resolved[question.id] = self.resolve(question)
            except EvidenceResolutionError as exc:
                failures.append(f"{question.id}: {exc}")
        if failures:
            raise DatasetError(
                "Evidence quotes failed to resolve for questions:\n" + "\n".join(failures)
            )
        return resolved
