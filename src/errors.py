"""Typed exception hierarchy (ARCHITECTURE §12)."""

from __future__ import annotations


class LabError(Exception):
    """Base class for all project errors."""


class ConfigError(LabError):
    """Invalid or inconsistent configuration."""


class IngestionError(LabError):
    """Base class for ingestion failures."""


class UnsupportedFormatError(IngestionError):
    """File type is not accepted."""


class FileTooLargeError(IngestionError):
    """File exceeds MAX_UPLOAD_MB."""


class CorruptDocumentError(IngestionError):
    """File is malformed, encrypted, or unreadable."""


class EmptyDocumentError(IngestionError):
    """Document has no extractable text."""


class VectorStoreError(LabError):
    """Vector store operation failed."""


class EmbeddingModelMismatchError(VectorStoreError):
    """Stored collection was built with a different embedding model or dimension."""


class RetrievalError(LabError):
    """Retrieval operation failed."""


class LLMError(LabError):
    """Base class for LLM provider errors."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMRateLimitError(LLMError):
    """Provider returned HTTP 429 or quota exhaustion."""


class LLMTimeoutError(LLMError):
    """Provider call timed out."""


class LLMServerError(LLMError):
    """Provider returned a transient 5xx error."""


class LLMAuthError(LLMError):
    """Authentication or permission failure (non-retryable)."""


class LLMResponseFormatError(LLMError):
    """The model response could not be parsed into the required schema."""


class DatasetError(LabError):
    """Evaluation dataset failed validation."""


class EvidenceResolutionError(LabError):
    """An evidence quote could not be resolved in the processed document text."""
