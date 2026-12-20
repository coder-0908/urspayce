"""Token counting helpers."""

from __future__ import annotations

import math
import re

_WORD_RE = re.compile(r"\w+|[^\w\s]")


def simple_token_count(text: str) -> int:
    """Deterministic fallback token counter (word/punctuation units)."""
    return len(_WORD_RE.findall(text))


def estimate_tokens(text: str) -> int:
    """Rough budget estimate for prompt-size guards (~4 chars per token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))
