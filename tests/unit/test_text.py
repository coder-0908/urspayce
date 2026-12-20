from __future__ import annotations

from src.utils.text import (
    extract_citation_labels,
    normalize,
    sanitize_filename,
    tokenize_bm25,
)


def test_normalize_fixes_layout_noise() -> None:
    raw = "Retriev-\nal  text\x00 with\tspaces.\r\n\r\n\r\nNext paragraph.\n"
    out = normalize(raw)
    assert out == "Retrieval text with spaces.\n\nNext paragraph."
    assert "\x00" not in out


def test_normalize_nfkc_and_soft_hyphen() -> None:
    assert normalize("e\u0301\u00ad") == "\u00e9"


def test_tokenize_bm25_lowercases_and_splits() -> None:
    assert tokenize_bm25("Cooling-Loop 2.4 bar!") == ["cooling", "loop", "2", "4", "bar"]


def test_extract_citation_labels_dedupes_in_order() -> None:
    text = "A claim [S2] and another [S1], again [S2]."
    assert extract_citation_labels(text) == ["S2", "S1"]


def test_sanitize_filename_strips_traversal() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("a b:c?.md") == "a_b_c_.md"
