"""Optional RAGAS faithfulness cross-check (DEC-011). Imported lazily."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.errors import ConfigError


def ragas_faithfulness(
    question: str, contexts: Sequence[str], answer: str, llm: Any
) -> float:
    """Score one answer with RAGAS faithfulness; requires the optional ragas package."""
    try:
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.metrics import Faithfulness
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ConfigError(
            "ragas is not installed. Install requirements-optional.txt to use the cross-check."
        ) from exc
    sample = SingleTurnSample(
        user_input=question,
        retrieved_contexts=list(contexts),
        response=answer,
    )
    dataset = EvaluationDataset(samples=[sample])
    result = evaluate(dataset=dataset, metrics=[Faithfulness()], llm=llm)  # pragma: no cover
    try:
        return float(result["faithfulness"])
    except Exception as exc:  # pragma: no cover - ragas API variance
        raise ConfigError(f"Could not read RAGAS result: {exc}") from exc
