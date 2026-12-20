"""LLM client abstraction (ARCHITECTURE §6, DEC-005)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMRequest:
    prompt: str
    system: str | None = None
    temperature: float = 0.0
    max_output_tokens: int = 1024
    json_mode: bool = True
    prompt_version: str = ""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_s: float
    model: str
    cached: bool = False


class LLMClient(ABC):
    provider: str = "base"
    model: str = ""

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one request and return the normalised response."""
