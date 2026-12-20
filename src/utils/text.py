"""Text normalisation and tokenisation helpers."""

from __future__ import annotations

import re
import unicodedata

_SOFT_HYPHEN = "\u00ad"
_LINE_HYPHEN_RE = re.compile(r"(?<=\w)-\s*\n\s*(?=\w)")
_INLINE_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WORD_SPAN_RE = re.compile(r"\S+")
_CITATION_RE = re.compile(r"\[S(\d+)\]")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def normalize(text: str) -> str:
    """Normalise extracted text while keeping paragraph structure.

    NFKC, de-hyphenate line breaks, drop NUL/control chars, collapse inline
    whitespace and excessive blank lines. Offsets are relative to this text.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "").replace(_SOFT_HYPHEN, "")
    text = "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C"
    )
    text = unicodedata.normalize("NFKC", text)
    text = _LINE_HYPHEN_RE.sub("", text)
    lines = [_INLINE_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def split_sentences_with_spans(text: str) -> list[tuple[int, int]]:
    """Return non-overlapping (start, end) spans for sentences in text."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.start()
        span = _trim_span(text, start, end)
        if span is not None:
            spans.append(span)
        start = match.end()
    span = _trim_span(text, start, len(text))
    if span is not None:
        spans.append(span)
    return spans


def split_words_with_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _WORD_SPAN_RE.finditer(text)]


def split_paragraph_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"\n\s*\n", text):
        span = _trim_span(text, start, match.start())
        if span is not None:
            spans.append(span)
        start = match.end()
    span = _trim_span(text, start, len(text))
    if span is not None:
        spans.append(span)
    return spans


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer, no stemming (DEC-008)."""
    return _TOKEN_RE.findall(text.lower())


def extract_citation_labels(text: str) -> list[str]:
    """Return citation labels like 'S1' found in an answer text, in order."""
    seen: list[str] = []
    for match in _CITATION_RE.finditer(text):
        label = f"S{match.group(1)}"
        if label not in seen:
            seen.append(label)
    return seen


def sanitize_filename(name: str) -> str:
    base = name.replace("\\", "/").split("/")[-1]
    safe = _SAFE_NAME_RE.sub("_", base).strip("._") or "file"
    return safe[:120]
