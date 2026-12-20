"""MongoDB document registry (documents collection)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.storage.mongo import MongoStorage


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    filename: str
    sha256: str
    source_type: str
    n_pages: int | None
    n_chars: int | None
    raw_path: str
    processed_path: str
    ingested_at: str
    size_bytes: int | None = None
    n_chunks: int | None = None
    session_id: str = ""


class DocumentRegistry:
    def __init__(self, storage: MongoStorage) -> None:
        self.storage = storage
        self._collection = storage.documents

    def close(self) -> None:
        self.storage.close()

    def __enter__(self) -> DocumentRegistry:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def exists(self, doc_id: str) -> bool:
        return self._collection.find_one({"_id": doc_id}, {"_id": 1}) is not None

    def add(self, record: DocumentRecord, collections: dict[str, int]) -> None:
        links = [
            {"collection": str(name), "n_chunks": int(count)}
            for name, count in collections.items()
        ]
        n_chunks = record.n_chunks if record.n_chunks is not None else sum(
            int(count) for count in collections.values()
        )
        payload = {
            "_id": record.doc_id,
            "doc_id": record.doc_id,
            "session_id": record.session_id,
            "filename": record.filename,
            "sha256": record.sha256,
            "source_type": record.source_type,
            "size_bytes": record.size_bytes,
            "n_pages": record.n_pages,
            "n_chars": record.n_chars,
            "n_chunks": n_chunks,
            "raw_path": record.raw_path,
            "processed_path": record.processed_path,
            "ingested_at": record.ingested_at,
            "collections": links,
        }
        self._collection.replace_one({"_id": record.doc_id}, payload, upsert=True)

    def link_collection(self, doc_id: str, collection: str, n_chunks: int) -> None:
        links = self.collections_for(doc_id)
        links[collection] = int(n_chunks)
        payload_links = [
            {"collection": str(name), "n_chunks": int(count)}
            for name, count in links.items()
        ]
        total = sum(int(count) for count in links.values())
        self._collection.update_one(
            {"_id": doc_id},
            {"$set": {"collections": payload_links, "n_chunks": total}},
        )

    def get(self, doc_id: str) -> DocumentRecord | None:
        doc = self._collection.find_one({"_id": doc_id})
        return self._doc_to_record(doc) if doc else None

    def list_documents(self) -> list[DocumentRecord]:
        cursor = self._collection.find({}).sort([("filename", 1), ("_id", 1)])
        return [self._doc_to_record(doc) for doc in cursor]

    def collections_for(self, doc_id: str) -> dict[str, int]:
        doc = self._collection.find_one({"_id": doc_id}, {"collections": 1})
        if not doc:
            return {}
        links = doc.get("collections") or []
        return {
            str(link["collection"]): int(link["n_chunks"])
            for link in links
            if isinstance(link, dict) and "collection" in link
        }

    def all_collection_names(self) -> list[str]:
        names: set[str] = set()
        for doc in self._collection.find({}, {"collections": 1}):
            for link in doc.get("collections") or []:
                if isinstance(link, dict) and "collection" in link:
                    names.add(str(link["collection"]))
        return sorted(names)

    def delete(self, doc_id: str) -> None:
        self._collection.delete_one({"_id": doc_id})

    @staticmethod
    def _doc_to_record(doc: dict[str, Any]) -> DocumentRecord:
        links = doc.get("collections") or []
        n_chunks = doc.get("n_chunks")
        if n_chunks is None:
            n_chunks = sum(
                int(link.get("n_chunks", 0)) for link in links if isinstance(link, dict)
            )
        return DocumentRecord(
            doc_id=str(doc.get("doc_id") or doc.get("_id")),
            filename=str(doc.get("filename", "")),
            sha256=str(doc.get("sha256", "")),
            source_type=str(doc.get("source_type", "")),
            n_pages=int(doc["n_pages"]) if doc.get("n_pages") is not None else None,
            n_chars=int(doc["n_chars"]) if doc.get("n_chars") is not None else None,
            raw_path=str(doc.get("raw_path", "")),
            processed_path=str(doc.get("processed_path", "")),
            ingested_at=str(doc.get("ingested_at", "")),
            size_bytes=int(doc["size_bytes"]) if doc.get("size_bytes") is not None else None,
            n_chunks=int(n_chunks),
            session_id=str(doc.get("session_id", "")),
        )
