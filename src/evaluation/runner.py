"""Evaluation runner: run the pipeline over a dataset and write artefacts (FLOW §4)."""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import PipelineConfig
from src.errors import ConfigError, DatasetError, LabError
from src.evaluation.abstention import abstention_outcome
from src.evaluation.dataset import (
    EvalDataset,
    EvalQuestion,
    dataset_hash,
    questions_for_split,
    validate_dataset,
)
from src.evaluation.evidence import EvidenceResolver, ResolvedSpan
from src.evaluation.faithfulness import FaithfulnessJudge
from src.evaluation.retrieval_metrics import (
    KS,
    chunk_hit_dict,
    hit_dict,
    hit_rate,
    span_recall,
)
from src.evaluation.stats import mean_or_none, percentile
from src.generation.llm_base import LLMClient
from src.pipeline import AppContext, RAGPipeline
from src.retrieval.factory import build_retriever
from src.utils.hashing import hash_json

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def make_run_id(cfg: PipelineConfig, dataset_sha256: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", cfg.name).strip("-") or "run"
    return f"{safe_name}-{cfg.config_hash[:8]}-{dataset_sha256[:8]}"


def _git_info(root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if commit.returncode != 0:
            return None, None
        return commit.stdout.strip() or None, bool(status.stdout.strip())
    except Exception:
        return None, None


def _library_versions() -> dict[str, str | None]:
    from importlib import metadata

    packages = [
        "chromadb",
        "sentence-transformers",
        "rank-bm25",
        "pymupdf",
        "pydantic",
        "google-genai",
        "pandas",
        "numpy",
        "streamlit",
    ]
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _cache_stats(client: LLMClient) -> tuple[int, int]:
    hits = int(getattr(client, "hits", 0) or 0)
    misses = int(getattr(client, "misses", 0) or 0)
    return hits, misses


class EvaluationRunner:
    def __init__(self, ctx: AppContext, judge_client: LLMClient | None = None) -> None:
        self.ctx = ctx
        self.judge_client = judge_client or ctx.judge

    def run(
        self,
        cfg: PipelineConfig,
        dataset: EvalDataset,
        *,
        split: str | None = None,
        dataset_path: Path | None = None,
        run_id: str | None = None,
        experiment: str | None = None,
        strict_validation: bool = False,
    ) -> Path:
        if cfg.embedding_model != self.ctx.settings.embedding_model:
            raise ConfigError(
                f"Config embedding model {cfg.embedding_model!r} != configured "
                f"EMBEDDING_MODEL {self.ctx.settings.embedding_model!r}"
            )
        known_ids = {record.doc_id for record in self.ctx.registry.list_documents()}
        problems = validate_dataset(dataset, known_doc_ids=known_ids, strict=strict_validation)
        if problems:
            raise DatasetError("Dataset validation failed:\n" + "\n".join(problems))

        resolver = EvidenceResolver(processed_dir=self.ctx.paths.processed_documents)
        spans_by_qid = resolver.resolve_all(dataset)

        self._ensure_collection(cfg)

        questions = questions_for_split(dataset, split)
        if not questions:
            raise DatasetError(f"No questions for split {split!r}")

        ds_sha = dataset_hash(dataset_path) if dataset_path else hash_json(dataset.model_dump())
        run_id = run_id or make_run_id(cfg, ds_sha)
        run_dir = self.ctx.paths.results / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        config_payload = cfg.to_dict()
        config_payload["config_hash"] = cfg.config_hash
        config_payload["collection"] = cfg.collection_name
        write_json_atomic(run_dir / "config.json", config_payload)

        started_at = _utc_now()
        queries_path = run_dir / "queries.jsonl"
        existing_records: list[dict[str, Any]] = []
        existing_ids: set[str] = set()
        if queries_path.exists():
            for line in queries_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and "question_id" in rec:
                    existing_records.append(rec)
                    existing_ids.add(str(rec["question_id"]))

        retriever = build_retriever(cfg, self.ctx)
        pipeline = RAGPipeline(cfg, self.ctx)
        judge = FaithfulnessJudge(cfg, self.judge_client)
        hits_before, misses_before = _cache_stats(self.ctx.llm)
        judge_hits_before, judge_misses_before = _cache_stats(self.judge_client)

        for question in questions:
            if question.id in existing_ids:
                continue
            record = self._evaluate_question(
                question, spans_by_qid.get(question.id, []), cfg, retriever, pipeline, judge
            )
            with queries_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                fh.flush()

        all_records = existing_records + [
            json.loads(line)
            for line in queries_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # De-duplicate by question_id, keeping the latest record.
        by_id: dict[str, dict[str, Any]] = {}
        for rec in all_records:
            by_id[str(rec["question_id"])] = rec
        filtered_records = [by_id[q.id] for q in questions if q.id in by_id]

        summary = self._summarize(filtered_records, cfg, split)
        write_json_atomic(run_dir / "summary.json", summary)

        hits_after, misses_after = _cache_stats(self.ctx.llm)
        judge_hits_after, judge_misses_after = _cache_stats(self.judge_client)
        hits = (hits_after - hits_before) + (judge_hits_after - judge_hits_before)
        misses = (misses_after - misses_before) + (judge_misses_after - judge_misses_before)
        total_calls = hits + misses
        git_commit, git_dirty = _git_info(self.ctx.paths.root)
        metadata: dict[str, Any] = {
            "run_id": run_id,
            "experiment": experiment,
            "split": split,
            "config_hash": cfg.config_hash,
            "collection": cfg.collection_name,
            "collection_chunks": self.ctx.store.count(cfg.collection_name),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "dataset_version": dataset.dataset_version,
            "dataset_sha256": ds_sha,
            "corpus_manifest_sha256": dataset.corpus_manifest_sha256,
            "generator": {
                "provider": self.ctx.settings.llm_provider,
                "model": self.ctx.settings.llm_model,
            },
            "judge": {
                "provider": self.ctx.settings.judge_provider,
                "model": self.ctx.settings.judge_model,
            },
            "prompt_versions": {
                "gen": cfg.prompt_version,
                "judge": cfg.judge_prompt_version,
            },
            "embedder_id": self.ctx.settings.embedding_model,
            "library_versions": _library_versions(),
            "started_at": started_at,
            "finished_at": _utc_now(),
            "cache_hit_rate": round(hits / total_calls, 4) if total_calls else None,
        }
        write_json_atomic(run_dir / "metadata.json", metadata)
        return run_dir

    def _ensure_collection(self, cfg: PipelineConfig) -> None:
        collection = cfg.collection_name
        if self.ctx.store.exists(collection) and self.ctx.store.count(collection) > 0:
            return
        logger.info("Building collection %s from processed documents", collection)
        report = self.ctx.ingestion.reindex(cfg.chunk_config)
        if not self.ctx.store.exists(collection) or self.ctx.store.count(collection) == 0:
            detail = "; ".join(report.errors) if report.errors else "no processed documents"
            raise ConfigError(
                f"Collection {collection!r} does not exist and could not be built from "
                f"processed documents ({detail}). Ingest documents first."
            )

    def _evaluate_question(
        self,
        question: EvalQuestion,
        spans: list[ResolvedSpan],
        cfg: PipelineConfig,
        retriever: Any,
        pipeline: RAGPipeline,
        judge: FaithfulnessJudge,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "question_id": question.id,
            "question": question.question,
            "answerable": question.answerable,
            "category": question.category,
            "split": question.split,
            "ranking": [],
            "doc_hit": {str(k): None for k in KS},
            "chunk_hit": {str(k): None for k in KS},
            "span_recall_at_k": None,
            "answer": None,
            "faithfulness": {"score": None, "n_claims": 0, "claims": []},
            "abstention_outcome": None,
            "latency_s": {"retrieval": 0.0, "generation": 0.0, "judge": 0.0},
            "tokens": {
                "gen_prompt": None,
                "gen_completion": None,
                "judge_prompt": None,
                "judge_completion": None,
            },
            "error": None,
        }

        import time

        start = time.perf_counter()
        try:
            ranking = retriever.retrieve(question.question, 10)
        except LabError as exc:
            record["latency_s"]["retrieval"] = round(time.perf_counter() - start, 4)
            record["error"] = {
                "stage": "retrieval",
                "type": type(exc).__name__,
                "message": str(exc),
            }
            return record
        retrieval_s = time.perf_counter() - start
        record["latency_s"]["retrieval"] = round(retrieval_s, 4)
        record["ranking"] = [
            {
                "rank": item.rank,
                "chunk_id": item.chunk.chunk_id,
                "doc_id": item.chunk.doc_id,
                "filename": item.chunk.filename,
                "page": item.chunk.page,
                "score": float(item.score),
                "retriever": item.retriever,
                "components": item.components,
            }
            for item in ranking
        ]

        if question.answerable:
            record["doc_hit"] = hit_dict(ranking, question.expected_doc_ids)
            record["chunk_hit"] = chunk_hit_dict(ranking, spans, cfg.min_evidence_coverage)
            record["span_recall_at_k"] = round(span_recall(ranking, spans, cfg.top_k), 4)

        try:
            answer = pipeline.answer_from_ranking(
                question.question, ranking, retrieval_s=retrieval_s, top_k=cfg.top_k
            )
        except LabError as exc:
            record["error"] = {
                "stage": "generation",
                "type": type(exc).__name__,
                "message": str(exc),
            }
            return record
        except Exception as exc:  # defensive per-query boundary
            logger.error("Unexpected generation error on %s", question.id, exc_info=True)
            record["error"] = {
                "stage": "generation",
                "type": type(exc).__name__,
                "message": str(exc),
            }
            return record

        record["answer"] = {
            "text": answer.text,
            "abstained": answer.abstained,
            "citations": [
                {
                    "label": c.label,
                    "chunk_id": c.chunk_id,
                    "filename": c.filename,
                    "page": c.page,
                }
                for c in answer.citations
            ],
            "invalid_citations": list(answer.invalid_citations),
            "context_truncated": answer.context_truncated,
        }
        record["latency_s"]["generation"] = round(answer.timings.get("generation", 0.0), 4)
        record["tokens"]["gen_prompt"] = answer.tokens.get("gen_prompt")
        record["tokens"]["gen_completion"] = answer.tokens.get("gen_completion")
        record["abstention_outcome"] = abstention_outcome(question.answerable, answer.abstained)

        if not answer.abstained:
            try:
                result = judge.score(
                    question.question, [r.chunk for r in answer.retrieved], answer.text
                )
                record["faithfulness"] = {
                    "score": result.score,
                    "n_claims": result.n_claims,
                    "claims": result.claims,
                }
                record["latency_s"]["judge"] = round(result.latency_s, 4)
                record["tokens"]["judge_prompt"] = result.prompt_tokens
                record["tokens"]["judge_completion"] = result.completion_tokens
            except LabError as exc:
                record["judge_error"] = {"type": type(exc).__name__, "message": str(exc)}
            except Exception as exc:  # defensive per-query boundary
                logger.error("Unexpected judge error on %s", question.id, exc_info=True)
                record["judge_error"] = {"type": type(exc).__name__, "message": str(exc)}
        return record

    def _summarize(
        self, records: list[dict[str, Any]], cfg: PipelineConfig, split: str | None
    ) -> dict[str, Any]:
        answerable = [r for r in records if r["answerable"]]
        unanswerable = [r for r in records if not r["answerable"]]
        errors = [r for r in records if r["error"] is not None]

        def hit_rates(key: str) -> dict[str, float | None]:
            return {
                str(k): hit_rate(
                    [
                        bool(r[key][str(k)])
                        for r in answerable
                        if r.get(key, {}).get(str(k)) is not None
                    ]
                )
                for k in KS
            }

        scores = [
            float(r["faithfulness"]["score"])
            for r in records
            if r["faithfulness"]["score"] is not None
        ]
        answered_not_abstained = [
            r
            for r in records
            if r["answer"] is not None and not r["answer"]["abstained"]
        ]
        excluded_from_faithfulness = sum(
            1 for r in answered_not_abstained if r["faithfulness"]["score"] is None
        )
        unanswerable_ok = [r for r in unanswerable if r["error"] is None]
        accuracy_on_unanswerable = hit_rate(
            [r["abstention_outcome"] == "correct_abstain" for r in unanswerable_ok]
        )
        answerable_ok = [r for r in answerable if r["error"] is None]
        over_abstention_rate = hit_rate(
            [r["abstention_outcome"] == "over_abstain" for r in answerable_ok]
        )

        def latency_lists(stage: str) -> list[float]:
            return [
                float(r["latency_s"][stage])
                for r in records
                if float(r["latency_s"].get(stage, 0.0) or 0.0) > 0.0
            ]

        latency: dict[str, dict[str, float | None]] = {}
        for stage in ("retrieval", "generation", "judge"):
            values = latency_lists(stage)
            p50 = percentile(values, 50)
            p95 = percentile(values, 95)
            latency[stage] = {
                "p50": round(p50, 4) if p50 is not None else None,
                "p95": round(p95, 4) if p95 is not None else None,
            }

        token_keys = ("gen_prompt", "gen_completion", "judge_prompt", "judge_completion")
        tokens: dict[str, int | None] = {}
        for key in token_keys:
            vals = [r["tokens"][key] for r in records if r["tokens"].get(key) is not None]
            tokens[key] = int(sum(vals)) if vals else None

        settings = self.ctx.settings
        estimated_cost: float | None = None
        if settings.price_input_usd_per_mtok is not None or settings.price_output_usd_per_mtok is not None:
            in_tokens = (tokens["gen_prompt"] or 0) + (tokens["judge_prompt"] or 0)
            out_tokens = (tokens["gen_completion"] or 0) + (tokens["judge_completion"] or 0)
            if in_tokens or out_tokens:
                estimated_cost = round(
                    in_tokens / 1_000_000 * (settings.price_input_usd_per_mtok or 0.0)
                    + out_tokens / 1_000_000 * (settings.price_output_usd_per_mtok or 0.0),
                    6,
                )

        span_recalls = [
            float(r["span_recall_at_k"])
            for r in answerable
            if r.get("span_recall_at_k") is not None
        ]
        span_mean = mean_or_none(span_recalls)

        return {
            "run_config_hash": cfg.config_hash,
            "config_name": cfg.name,
            "split": split,
            "n_questions": len(records),
            "n_answerable": len(answerable),
            "n_unanswerable": len(unanswerable),
            "n_errors": len(errors),
            "n_excluded_from_faithfulness": excluded_from_faithfulness,
            "hit_rate": {"doc": hit_rates("doc_hit"), "chunk": hit_rates("chunk_hit")},
            "span_recall": round(span_mean, 4) if span_mean is not None else None,
            "faithfulness": {
                "mean": round(sum(scores) / len(scores), 4) if scores else None,
                "n": len(scores),
            },
            "abstention": {
                "accuracy_on_unanswerable": accuracy_on_unanswerable,
                "over_abstention_rate": over_abstention_rate,
            },
            "latency": latency,
            "tokens": tokens,
            "estimated_cost_usd": estimated_cost,
        }
