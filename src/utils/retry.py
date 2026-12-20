"""Bounded exponential backoff with jitter (ARCHITECTURE §6, FLOW §8)."""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 1.0
    factor: float = 2.0
    jitter: float = 0.25
    max_delay: float = 30.0

    def delay_for(self, attempt: int, rng: random.Random | None = None) -> float:
        """Delay before retry number `attempt` (1-based)."""
        raw = min(self.max_delay, self.base_delay * (self.factor ** (attempt - 1)))
        r = rng or random
        spread = 1.0 + r.uniform(-self.jitter, self.jitter)
        return max(0.0, min(self.max_delay, raw * spread))


def retry_call(
    fn: Callable[[], T],
    policy: RetryPolicy,
    retry_on: Sequence[type[BaseException]],
    *,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Call fn, retrying on retry_on up to policy.max_attempts total attempts."""
    last_exc: BaseException | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except tuple(retry_on) as exc:
            last_exc = exc
            if attempt >= policy.max_attempts:
                raise
            retry_after = getattr(exc, "retry_after", None)
            if isinstance(retry_after, (int, float)) and retry_after >= 0:
                delay = min(float(retry_after), policy.max_delay)
            else:
                delay = policy.delay_for(attempt, rng)
            sleep(delay)
    assert last_exc is not None
    raise last_exc
