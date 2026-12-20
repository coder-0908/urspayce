"""Ingestion service: extract, chunk, embed, store, register (FLOW §2)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.config import ChunkConfig, Paths, Settings, derive_collection_name
from src.embeddings.base import Embedder
from src.errors import (
    EmptyDocumentError,
    FileTooLargeError,
    IngestionError,
    LabError,
    VectorStoreError,
)
from src.ingestion.chunker import Chunker
from src.ingestion.loaders import detect_type, load_document
from src.ingestion.registry import DocumentRecord, DocumentRegistry
from src.models import Chunk, Inconsistency, IngestResult, Page
from src.retrieval.bm25 import invalidate_bm25
from src.retrieval.vector_store import VectorStore
from src.utils.hashing import doc_id_from_bytes, sha256_bytes
from src.utils.text import normalize, sanitize_filename

logger = logging.getLogger(__name__)


@dataclass
class ReindexReport:
    collection: str
    documents: int = 0
    reindexed: int = 0
    skipped: int = 0
    n_chunks: int = 0
    errors: list[str] = field(default_factory=list)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def save_processed_pages(
    path: Path, doc_id: str, filename: str, source_type: str, pages: list[Page]
) -> None:
    payload = {
        "doc_id": doc_id,
        "filename": filename,
        "source_type": source_type,
        "pages": [{"page": p.page, "text": p.text} for p in pages],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_processed_pages(path: Path) -> list[Page]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    doc_id = str(payload.get("doc_id", ""))
    return [
        Page(doc_id=doc_id, page=item.get("page"), text=str(item.get("text", "")))
        for item in payload.get("pages", [])
    ]


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        paths: Paths,
        embedder: Embedder,
        store: VectorStore,
        registry: DocumentRegistry,
    ) -> None:
        self.settings = settings
        self.paths = paths
        self.embedder = embedder
        self.store = store
        self.registry = registry
        self.embedding_model_key = settings.embedding_model

    # ------------------------------------------------------------------ ingest
    def ingest_file(
        self, path: Path, chunk_cfg: ChunkConfig, *, session_id: str = ""
    ) -> IngestResult:
        path = Path(path)
        if not path.is_file():
            raise IngestionError(f"File not found: {path}")
        size = path.stat().st_size
        max_bytes = int(self.settings.max_upload_mb * 1024 * 1024)
        if size > max_bytes:
            raise FileTooLargeError(
                f"{path.name!r} is {size / (1024 * 1024):.1f} MB; limit is "
                f"{self.settings.max_upload_mb:.1f} MB"
            )
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise IngestionError(f"Could not read {path.name}: {exc}") from exc
        result = self.ingest_bytes(
            data, path.name, chunk_cfg, source_path=path, session_id=session_id
        )
        return result

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        chunk_cfg: ChunkConfig,
        *,
        source_path: Path | None = None,
        session_id: str = "",
    ) -> IngestResult:
        max_bytes = int(self.settings.max_upload_mb * 1024 * 1024)
        if len(data) > max_bytes:
            raise FileTooLargeError(
                f"{filename!r} is {len(data) / (1024 * 1024):.1f} MB; limit is "
                f"{self.settings.max_upload_mb:.1f} MB"
            )
        safe_name = sanitize_filename(filename)
        source_type = detect_type(safe_name, data[:16])
        doc_id = doc_id_from_bytes(data)
        sha256 = sha256_bytes(data)
        if self.registry.exists(doc_id):
            return IngestResult(
                doc_id=doc_id,
                filename=safe_name,
                status="duplicate",
                message="already indexed",
            )

        raw_dir = self.paths.raw_documents
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / f"{doc_id}_{safe_name}"
        wrote_raw = False
        processed_path = self.paths.processed_documents / f"{doc_id}.json"
        collection = derive_collection_name(
            self.embedding_model_key, chunk_cfg.chunk_size, chunk_cfg.chunk_overlap
        )
        chunks_added = False
        try:
            if source_path is not None and source_path.resolve() == raw_path.resolve():
                pass
            else:
                raw_path.write_bytes(data)
                wrote_raw = True

            raw_pages = load_document(raw_path, doc_id, source_type)
            pages = [
                Page(doc_id=doc_id, page=p.page, text=normalize(p.text))
                for p in raw_pages
            ]
            pages = [p for p in pages if p.text.strip()]
            if not pages:
                raise EmptyDocumentError(
                    f"{safe_name!r} has no extractable text (OCR out of scope)"
                )

            ingested_at = _utc_now()
            save_processed_pages(processed_path, doc_id, safe_name, source_type, pages)

            chunker = Chunker(self.embedder.token_counter, chunk_cfg)
            chunks = chunker.split(
                doc_id,
                safe_name,
                pages,
                source_type=source_type,
                ingested_at=ingested_at,
                max_tokens=self.embedder.max_tokens,
            )
            if not chunks:
                raise EmptyDocumentError(
                    f"{safe_name!r} produced no chunks (no extractable text)"
                )

            embeddings = self._embed_chunks([c.text for c in chunks])
            self.store.ensure_collection(
                collection,
                self.embedding_model_key,
                self.embedder.dim,
                chunk_cfg.chunk_size,
                chunk_cfg.chunk_overlap,
            )
            try:
                self.store.add(collection, chunks, embeddings)
                chunks_added = True
            except Exception as exc:
                try:
                    self.store.delete(collection, doc_id)
                except LabError:
                    logger.error("Rollback failed for doc_id=%s", doc_id, exc_info=True)
                if isinstance(exc, LabError):
                    raise
                raise VectorStoreError(f"Could not store chunks for {safe_name}: {exc}") from exc

            record = DocumentRecord(
                doc_id=doc_id,
                filename=safe_name,
                sha256=sha256,
                source_type=source_type,
                n_pages=len(pages) if source_type == "pdf" else None,
                n_chars=sum(len(p.text) for p in pages),
                raw_path=str(raw_path),
                processed_path=str(processed_path),
                ingested_at=ingested_at,
                size_bytes=len(data),
                n_chunks=len(chunks),
                session_id=session_id,
            )
            self.registry.add(record, {collection: len(chunks)})
            invalidate_bm25(collection)
            return IngestResult(
                doc_id=doc_id,
                filename=safe_name,
                status="ok",
                n_pages=len(pages),
                n_chunks=len(chunks),
            )
        except Exception:
            # Roll back partial artefacts for this document.
            if chunks_added:
                try:
                    self.store.delete(collection, doc_id)
                except Exception:
                    logger.error("Chunk rollback failed for doc_id=%s", doc_id, exc_info=True)
            if processed_path.exists():
                try:
                    processed_path.unlink()
                except OSError:
                    pass
            if wrote_raw and raw_path.exists():
                try:
                    raw_path.unlink()
                except OSError:
                    pass
            raise

    def _embed_chunks(self, texts: list[str]) -> np.ndarray:
        try:
            return self.embedder.embed_documents(texts)
        except MemoryError:
            logger.warning("Embedding ran out of memory; retrying in smaller batches")
            parts: list[np.ndarray] = []
            for i in range(0, len(texts), 32):
                parts.append(self.embedder.embed_documents(texts[i : i + 32]))
            return np.vstack(parts) if parts else np.zeros((0, self.embedder.dim))

    def ingest_directory(
        self, root: Path, chunk_cfg: ChunkConfig, *, session_id: str = ""
    ) -> list[IngestResult]:
        root = Path(root)
        if not root.is_dir():
            raise IngestionError(f"Directory not found: {root}")
        results: list[IngestResult] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.name.startswith(".") or path.name.upper() == "MANIFEST.CSV":
                continue
            if path.suffix.lower() not in {".pdf", ".txt", ".md", ".markdown"}:
                results.append(
                    IngestResult(
                        doc_id="",
                        filename=path.name,
                        status="error",
                        message="Unsupported file type",
                        error_type="UnsupportedFormatError",
                    )
                )
                continue
            try:
                results.append(self.ingest_file(path, chunk_cfg, session_id=session_id))
            except LabError as exc:
                logger.warning("Skipping %s: %s", path.name, exc, extra={"file": path.name})
                results.append(
                    IngestResult(
                        doc_id="",
                        filename=path.name,
                        status="error",
                        message=str(exc),
                        error_type=type(exc).__name__,
                    )
                )
            except Exception as exc:  # defensive per-file boundary
                logger.error("Unexpected error on %s", path.name, exc_info=True)
                results.append(
                    IngestResult(
                        doc_id="",
                        filename=path.name,
                        status="error",
                        message=str(exc),
                        error_type=type(exc).__name__,
                    )
                )
        return results

    # ------------------------------------------------------------------ delete
    def delete_document(self, doc_id: str) -> None:
        record = self.registry.get(doc_id)
        if record is None:
            raise IngestionError(f"Unknown document id: {doc_id}")
        collections = self.registry.collections_for(doc_id)
        errors: list[str] = []
        for collection in collections:
            if self.store.exists(collection):
                try:
                    self.store.delete(collection, doc_id)
                    remaining = self.store.count(collection, doc_id)
                    if remaining != 0:
                        errors.append(
                            f"{collection}: {remaining} chunks still present after delete"
                        )
                    invalidate_bm25(collection)
                except LabError as exc:
                    errors.append(f"{collection}: {exc}")
        if errors:
            logger.error("Delete incomplete for %s: %s", doc_id, "; ".join(errors))
            raise VectorStoreError(
                "Document could not be fully removed from all collections: "
                + "; ".join(errors)
            )
        for file_path in (Path(record.processed_path), Path(record.raw_path)):
            try:
                if file_path.exists():
                    file_path.unlink()
            except OSError:
                logger.warning("Could not delete file %s", file_path)
        self.registry.delete(doc_id)

    # ----------------------------------------------------------------- reindex
    def reindex(self, chunk_cfg: ChunkConfig, *, replace: bool = False) -> ReindexReport:
        collection = derive_collection_name(
            self.embedding_model_key, chunk_cfg.chunk_size, chunk_cfg.chunk_overlap
        )
        report = ReindexReport(collection=collection)
        docs = self.registry.list_documents()
        report.documents = len(docs)
        chunker = Chunker(self.embedder.token_counter, chunk_cfg)
        for record in docs:
            processed_path = Path(record.processed_path)
            if not processed_path.exists():
                report.errors.append(f"{record.doc_id}: processed text missing")
                continue
            already = self.store.exists(collection) and self.store.count(collection, record.doc_id) > 0
            if already and not replace:
                report.skipped += 1
                continue
            try:
                pages = load_processed_pages(processed_path)
                chunks = chunker.split(
                    record.doc_id,
                    record.filename,
                    pages,
                    source_type=record.source_type,
                    ingested_at=_utc_now(),
                    max_tokens=self.embedder.max_tokens,
                )
                if not chunks:
                    report.errors.append(f"{record.doc_id}: no chunks produced")
                    continue
                self.store.ensure_collection(
                    collection,
                    self.embedding_model_key,
                    self.embedder.dim,
                    chunk_cfg.chunk_size,
                    chunk_cfg.chunk_overlap,
                )
                if already:
                    self.store.delete(collection, record.doc_id)
                embeddings = self._embed_chunks([c.text for c in chunks])
                self.store.add(collection, chunks, embeddings)
                self.registry.link_collection(record.doc_id, collection, len(chunks))
                report.reindexed += 1
                report.n_chunks += len(chunks)
            except LabError as exc:
                report.errors.append(f"{record.doc_id}: {exc}")
        invalidate_bm25(collection)
        return report

    # ----------------------------------------------------------- consistency
    def check_consistency(self) -> list[Inconsistency]:
        problems: list[Inconsistency] = []
        docs = {d.doc_id: d for d in self.registry.list_documents()}
        for record in docs.values():
            if not Path(record.processed_path).exists():
                problems.append(
                    Inconsistency(
                        kind="missing_processed_text",
                        detail=f"processed text missing for {record.filename}",
                        doc_id=record.doc_id,
                    )
                )
            for collection, _ in self.registry.collections_for(record.doc_id).items():
                if not self.store.exists(collection):
                    problems.append(
                        Inconsistency(
                            kind="missing_collection",
                            detail=f"collection {collection} missing (registered for {record.filename})",
                            doc_id=record.doc_id,
                            collection=collection,
                        )
                    )
                elif self.store.count(collection, record.doc_id) == 0:
                    problems.append(
                        Inconsistency(
                            kind="missing_chunks",
                            detail=f"no chunks for {record.filename} in {collection}",
                            doc_id=record.doc_id,
                            collection=collection,
                        )
                    )
        for info in self.store.list_collections():
            try:
                all_chunks: list[Chunk] = self.store.get_all(info.name)
            except LabError:
                continue
            orphan_ids: dict[str, int] = {}
            for chunk in all_chunks:
                if chunk.doc_id not in docs:
                    orphan_ids[chunk.doc_id] = orphan_ids.get(chunk.doc_id, 0) + 1
            for doc_id, count in orphan_ids.items():
                problems.append(
                    Inconsistency(
                        kind="orphan_chunks",
                        detail=f"{count} orphan chunks with unregistered doc_id {doc_id}",
                        doc_id=doc_id,
                        collection=info.name,
                    )
                )
        return problems
