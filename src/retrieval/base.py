"""Retriever interface (ARCHITECTURE §5)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import RetrievedChunk


class Retriever(ABC):
    name: str = "base"

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return up to k ranked chunks for the query."""
