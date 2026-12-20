"""Aggregation and bootstrap statistics helpers (FR-EVAL-10)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear-interpolation percentile (p in 0..100)."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (p / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    weight = rank - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def bootstrap_ci(
    values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float] | None:
    """Percentile bootstrap confidence interval for the mean."""
    if not values:
        return None
    if len(values) == 1:
        return (float(values[0]), float(values[0]))
    rng = random.Random(seed)
    size = len(values)
    means: list[float] = []
    for _ in range(n):
        sample = [values[rng.randrange(size)] for _ in range(size)]
        means.append(sum(sample) / size)
    means.sort()
    lo_idx = max(0, int((alpha / 2) * n))
    hi_idx = min(n - 1, int((1 - alpha / 2) * n))
    return (means[lo_idx], means[hi_idx])


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0
) -> dict[str, float | None]:
    """Paired bootstrap of mean(a) - mean(b) for aligned samples."""
    if len(a) != len(b) or not a:
        return {"estimate": None, "ci_low": None, "ci_high": None}
    size = len(a)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n):
        sample = [diffs[rng.randrange(size)] for _ in range(size)]
        means.append(sum(sample) / size)
    means.sort()
    return {
        "estimate": sum(diffs) / size,
        "ci_low": means[max(0, int(0.025 * n))],
        "ci_high": means[min(n - 1, int(0.975 * n))],
    }
