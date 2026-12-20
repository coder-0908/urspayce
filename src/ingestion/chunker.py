"""Token-aware, page-bounded recursive chunker (DEC-006)."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from src.config import ChunkConfig
from src.models import Chunk, Page
from src.utils.text import (
    split_paragraph_spans,
    split_sentences_with_spans,
    split_words_with_spans,
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class _Unit:
    start: int
    end: int
    tokens: int


class Chunker:
    def __init__(self, token_counter: Callable[[str], int], config: ChunkConfig) -> None:
        if config.chunk_size <= 0 or not 0 <= config.chunk_overlap < config.chunk_size:
            raise ValueError("Invalid ChunkConfig")
        self.token_counter = token_counter
        self.config = config

    def _count(self, text: str) -> int:
        return max(1, int(self.token_counter(text)))

    def _split_sentence_oversize(self, text: str, start: int, end: int) -> list[_Unit]:
        words = split_words_with_spans(text[start:end])
        units: list[_Unit] = []
        cur_start: int | None = None
        cur_end: int | None = None
        cur_tokens = 0
        for w_start, w_end in words:
            abs_start = start + w_start
            abs_end = start + w_end
            w_tokens = self._count(text[abs_start:abs_end])
            if cur_start is not None and cur_tokens + w_tokens > self.config.chunk_size:
                assert cur_end is not None
                units.append(_Unit(cur_start, cur_end, cur_tokens))
                cur_start = None
                cur_tokens = 0
            if cur_start is None:
                cur_start = abs_start
                cur_tokens = w_tokens
            else:
                cur_tokens += w_tokens
            cur_end = abs_end
        if cur_start is not None and cur_end is not None:
            units.append(_Unit(cur_start, cur_end, cur_tokens))
        return units

    def _page_units(self, text: str) -> list[_Unit]:
        units: list[_Unit] = []
        for p_start, p_end in split_paragraph_spans(text):
            paragraph = text[p_start:p_end]
            if self._count(paragraph) <= self.config.chunk_size:
                units.append(_Unit(p_start, p_end, self._count(paragraph)))
                continue
            for s_start, s_end in split_sentences_with_spans(paragraph):
                sentence = paragraph[s_start:s_end]
                abs_start = p_start + s_start
                abs_end = p_start + s_end
                if self._count(sentence) <= self.config.chunk_size:
                    units.append(_Unit(abs_start, abs_end, self._count(sentence)))
                else:
                    units.extend(self._split_sentence_oversize(text, abs_start, abs_end))
        return units

    def _section_for(self, text: str, pos: int) -> str:
        line_end = text.find("\n", pos)
        prefix = text if line_end == -1 else text[:line_end]
        heading = ""
        for line in prefix.split("\n"):
            match = _HEADING_RE.match(line.strip())
            if match:
                heading = match.group(2).strip()
        return heading

    def split(
        self,
        doc_id: str,
        filename: str,
        pages: list[Page],
        *,
        source_type: str = "txt",
        ingested_at: str = "",
        max_tokens: int | None = None,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        for page in pages:
            text = page.text
            if not text or not text.strip():
                continue
            units = self._page_units(text)
            if not units:
                continue
            page_number = page.page if page.page is not None else 0
            chunk_index = 0
            i = 0
            guard = 0
            while i < len(units):
                guard += 1
                if guard > len(units) * 4 + 16:
                    break  # safety net; progress is guaranteed below
                start_i = i
                total = 0
                end_i = i
                while end_i < len(units):
                    ut = units[end_i]
                    if end_i > start_i and total + ut.tokens > size:
                        break
                    total += ut.tokens
                    end_i += 1
                char_start = units[start_i].start
                char_end = units[end_i - 1].end
                chunk_text = text[char_start:char_end]
                if chunk_text.strip():
                    token_count = self._count(chunk_text)
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}:{page_number}:{chunk_index}",
                            doc_id=doc_id,
                            filename=filename,
                            page=page.page,
                            chunk_index=chunk_index,
                            text=chunk_text,
                            char_start=char_start,
                            char_end=char_end,
                            token_count=token_count,
                            truncated_by_embedder=(
                                max_tokens is not None and token_count > max_tokens
                            ),
                            section=self._section_for(text, char_start)
                            if source_type == "md"
                            else "",
                            source_type=source_type,
                            ingested_at=ingested_at,
                        )
                    )
                    chunk_index += 1
                if end_i >= len(units):
                    break
                # Overlap: start the next chunk with trailing units from this chunk.
                next_i = end_i
                acc = 0
                j = end_i - 1
                while j > start_i:
                    if acc + units[j].tokens > overlap:
                        break
                    acc += units[j].tokens
                    j -= 1
                next_i = j + 1
                if next_i <= start_i:
                    next_i = start_i + 1
                if next_i > end_i:
                    next_i = end_i
                i = next_i
        return chunks
