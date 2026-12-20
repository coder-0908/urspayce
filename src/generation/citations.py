"""Citation resolution and abstention message (FLOW §3.4, §7)."""

from __future__ import annotations

from src.models import Chunk, Citation

ABSTAIN_MESSAGE = (
    "The indexed documents do not contain enough information to answer this question."
)


def normalize_label(raw: object) -> str:
    text = str(raw).strip().upper().replace("[", "").replace("]", "")
    if text.isdigit():
        return f"S{text}"
    if text.startswith("S") and text[1:].isdigit():
        return text
    return str(raw).strip()


def resolve_citations(
    labels: list[object], label_map: dict[str, Chunk]
) -> tuple[list[Citation], list[str]]:
    """Map S# labels to chunk citations; unknown labels go to invalid_citations."""
    citations: list[Citation] = []
    invalid: list[str] = []
    seen: set[str] = set()
    for raw in labels:
        label = normalize_label(raw)
        if label in seen:
            continue
        seen.add(label)
        chunk = label_map.get(label)
        if chunk is None:
            invalid.append(label)
            continue
        citations.append(
            Citation(
                label=label,
                chunk_id=chunk.chunk_id,
                filename=chunk.filename,
                page=chunk.page,
                valid=True,
            )
        )
    return citations, invalid
