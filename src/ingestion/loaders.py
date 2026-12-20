"""Document loaders for PDF, TXT, and Markdown (FLOW §2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.errors import CorruptDocumentError, UnsupportedFormatError
from src.models import Page

ALLOWED_EXTENSIONS = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}


def detect_type(filename: str, head: bytes = b"") -> str:
    """Map a filename (and optional leading bytes) to pdf/txt/md."""
    suffix = Path(filename).suffix.lower()
    source_type = ALLOWED_EXTENSIONS.get(suffix)
    if source_type is None:
        raise UnsupportedFormatError(
            f"Unsupported file type {suffix or '(none)'} for {filename!r}. "
            "Allowed: .pdf, .txt, .md"
        )
    if source_type == "pdf" and head and not head.lstrip().startswith(b"%PDF"):
        raise CorruptDocumentError(f"{filename!r} does not look like a valid PDF (%PDF missing)")
    return source_type


def decode_text(data: bytes) -> str:
    """Decode text bytes: UTF-8 (with BOM), then cp1252, then latin-1."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CorruptDocumentError("Could not decode text file")


class Loader(ABC):
    @abstractmethod
    def load(self, path: Path, doc_id: str) -> list[Page]:
        """Return raw (un-normalised) pages with 1-based page numbers or None."""


class TextLoader(Loader):
    def load(self, path: Path, doc_id: str) -> list[Page]:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise CorruptDocumentError(f"Could not read {path.name}: {exc}") from exc
        return [Page(doc_id=doc_id, page=None, text=decode_text(data))]


class MarkdownLoader(Loader):
    def load(self, path: Path, doc_id: str) -> list[Page]:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise CorruptDocumentError(f"Could not read {path.name}: {exc}") from exc
        return [Page(doc_id=doc_id, page=None, text=decode_text(data))]


class PdfLoader(Loader):
    """Per-page extraction with PyMuPDF (block-sorted for reading order)."""

    def load(self, path: Path, doc_id: str) -> list[Page]:
        try:
            import pymupdf as fitz
        except ImportError:
            try:
                import fitz  # type: ignore[no-redef]
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise CorruptDocumentError(
                    "PyMuPDF is not installed; cannot read PDF files."
                ) from exc
        try:
            doc = fitz.open(path)
        except Exception as exc:
            raise CorruptDocumentError(f"Could not open PDF {path.name}: {exc}") from exc
        try:
            if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
                raise CorruptDocumentError(
                    f"PDF {path.name} is password-protected or encrypted"
                )
            pages: list[Page] = []
            for index in range(doc.page_count):
                try:
                    pdf_page = doc.load_page(index)
                    blocks = pdf_page.get_text("blocks")
                except Exception as exc:
                    raise CorruptDocumentError(
                        f"Could not extract page {index + 1} of {path.name}: {exc}"
                    ) from exc
                text_blocks = [b for b in blocks if len(b) >= 7 and not b[6]]
                text_blocks.sort(key=lambda b: (round(float(b[1])), float(b[0])))
                page_text = "\n".join(str(b[4]).strip() for b in text_blocks if str(b[4]).strip())
                pages.append(Page(doc_id=doc_id, page=index + 1, text=page_text))
            return pages
        finally:
            doc.close()


def load_document(path: Path, doc_id: str, source_type: str) -> list[Page]:
    loaders: dict[str, Loader] = {
        "pdf": PdfLoader(),
        "txt": TextLoader(),
        "md": MarkdownLoader(),
    }
    loader = loaders.get(source_type)
    if loader is None:
        raise UnsupportedFormatError(f"Unsupported source type: {source_type}")
    return loader.load(path, doc_id)
