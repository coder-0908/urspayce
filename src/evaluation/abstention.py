"""Abstention outcomes (FR-EVAL-06)."""

from __future__ import annotations


def abstention_outcome(answerable: bool, abstained: bool) -> str:
    if answerable:
        return "over_abstain" if abstained else "correct_answer"
    return "correct_abstain" if abstained else "wrong_answer"
