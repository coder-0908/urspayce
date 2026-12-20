"""RAG pipeline and application context (ARCHITECTURE §10)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from pymongo.errors import PyMongoError

from src.config import Paths, PipelineConfig, Settings, load_settings
from src.embeddings import build_embedder
from src.embeddings.base import Embedder
from src.errors import ConfigError, LabError
from src.generation import build_generator_client, build_judge_client
from src.generation.generator import Generator
from src.generation.llm_base import LLMClient
from src.ingestion.registry import DocumentRegistry
from src.ingestion.service import IngestionService
from src.models import Answer, RetrievedChunk
from src.retrieval.factory import build_retriever
from src.retrieval.vector_store import VectorStore
from src.storage.mongo import MongoStorage

logger = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    paths: Paths
    embedder: Embedder
    store: VectorStore
    registry: DocumentRegistry
    storage: MongoStorage
    llm: LLMClient
    judge: LLMClient
    ingestion: IngestionService

    def close(self) -> None:
        try:
            self.registry.close()
        except Exception:
            logger.debug("Registry close failed", exc_info=True)
        for client in (self.llm, self.judge):
            cache = getattr(client, "cache", None)
            if cache is not None:
                try:
                    cache.close()
                except Exception:
                    logger.debug("LLM cache close failed", exc_info=True)


def build_context(
    settings: Settings | None = None,
    paths: Paths | None = None,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    registry: DocumentRegistry | None = None,
    storage: MongoStorage | None = None,
    llm: LLMClient | None = None,
    judge: LLMClient | None = None,
) -> AppContext:
    settings = settings or load_settings()
    paths = paths or Paths()
    embedder = embedder or build_embedder(settings.embedding_model, settings.embedding_batch_size)
    if store is None:
        try:
            from src.retrieval.chroma_store import ChromaStore

            store = ChromaStore(paths.chroma_dir)
        except LabError:
            if settings.embedding_model.lower() not in {"hash", "offline-hash", "hashing"}:
                raise
            from src.retrieval.vector_store import InMemoryVectorStore

            logger.warning("chromadb unavailable; using in-memory vector store (offline hash mode)")
            store = InMemoryVectorStore()
    if storage is None and registry is not None:
        storage = registry.storage
    if storage is None:
        storage = MongoStorage(settings.mongodb_uri, settings.mongodb_db)
        if not settings.mongodb_uri.startswith("mongomock://"):
            try:
                storage.ping()
            except PyMongoError as exc:
                storage.close()
                raise ConfigError(
                    "MongoDB is not reachable with the configured MONGODB_URI. "
                    "Start a local MongoDB server (for example run mongod) or set "
                    "MONGODB_URI and MONGODB_DB in .env."
                ) from exc
    registry = registry or DocumentRegistry(storage)
    llm = llm or build_generator_client(settings, paths, storage)
    judge = judge or build_judge_client(settings, paths, storage)
    ingestion = IngestionService(settings, paths, embedder, store, registry)
    return AppContext(
        settings=settings,
        paths=paths,
        embedder=embedder,
        store=store,
        registry=registry,
        storage=storage,
        llm=llm,
        judge=judge,
        ingestion=ingestion,
    )


def default_pipeline_config(
    settings: Settings,
    *,
    strategy: str = "dense",
    top_k: int = 5,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    reranker: str | None = None,
) -> PipelineConfig:
    return PipelineConfig(
        embedding_model=settings.embedding_model,
        strategy=strategy,
        top_k=top_k,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        reranker=reranker,
    )


class RAGPipeline:
    def __init__(self, cfg: PipelineConfig, ctx: AppContext) -> None:
        if cfg.embedding_model != ctx.settings.embedding_model:
            raise ConfigError(
                f"Pipeline config embedding model {cfg.embedding_model!r} does not match "
                f"configured EMBEDDING_MODEL {ctx.settings.embedding_model!r}"
            )
        self.cfg = cfg
        self.ctx = ctx

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        retriever = build_retriever(self.cfg, self.ctx)
        return retriever.retrieve(question, k if k is not None else self.cfg.top_k)

    def answer_from_ranking(
        self,
        question: str,
        ranking: list[RetrievedChunk],
        *,
        retrieval_s: float = 0.0,
        top_k: int | None = None,
    ) -> Answer:
        k = top_k if top_k is not None else self.cfg.top_k
        selected = ranking[:k]
        generator = Generator(self.cfg, self.ctx.llm)
        answer = generator.generate(question, selected)
        answer.timings["retrieval"] = float(retrieval_s)
        answer.timings["total"] = float(retrieval_s + answer.timings.get("generation", 0.0))
        return answer

    def answer(self, question: str, *, session_id: str | None = None) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        if len(question) > 2000:
            raise ValueError("Question must be at most 2000 characters")
        asked_at = datetime.now(UTC)
        start = time.perf_counter()
        ranking = self.retrieve(question)
        retrieval_s = time.perf_counter() - start
        answer = self.answer_from_ranking(question, ranking, retrieval_s=retrieval_s)
        if session_id:
            self.ctx.storage.record_query(
                session_id,
                question,
                answer,
                config=self.cfg.to_dict(),
                provider=self.ctx.settings.llm_provider,
                model=self.ctx.settings.llm_model,
                asked_at=asked_at,
                answered_at=datetime.now(UTC),
            )
        return answer
