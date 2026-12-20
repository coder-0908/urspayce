"""Command-line interface: python -m src.cli <command> ..."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from src.config import (
    ChunkConfig,
    Paths,
    Settings,
    load_experiment_config,
    load_settings,
)
from src.errors import ConfigError, LabError
from src.evaluation.calibration import compare_with_human_labels
from src.evaluation.dataset import dataset_hash, load_dataset, validate_dataset
from src.evaluation.evidence import EvidenceResolver
from src.evaluation.faithfulness import FaithfulnessJudge
from src.evaluation.runner import EvaluationRunner
from src.experiments.report import ReportBuilder
from src.experiments.runner import ExperimentRunner
from src.models import Chunk
from src.pipeline import RAGPipeline, build_context, default_pipeline_config
from src.storage.mongo import new_session_id
from src.utils.logging import setup_logging


def _default_dataset_path(paths: Paths) -> Path:
    candidates = sorted(paths.evaluation_dir.glob("dataset_v*.json"))
    if not candidates:
        raise ConfigError(
            f"No dataset_v*.json found in {paths.evaluation_dir}. "
            "Create data/evaluation/dataset_v1.0.0.json first."
        )
    return candidates[-1]


def _print_result(result: object) -> None:
    status = getattr(result, "status", "")
    filename = getattr(result, "filename", "")
    message = getattr(result, "message", "")
    n_pages = getattr(result, "n_pages", 0)
    n_chunks = getattr(result, "n_chunks", 0)
    error_type = getattr(result, "error_type", None)
    if status == "ok":
        print(f"  ok         {filename}  (pages={n_pages}, chunks={n_chunks})")
    elif status == "duplicate":
        print(f"  duplicate  {filename}  (already indexed)")
    else:
        label = error_type or "error"
        print(f"  {label}: {filename} — {message}")


def cmd_ingest(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    ctx = build_context(settings, paths)
    try:
        chunk_cfg = ChunkConfig(args.chunk_size, args.chunk_overlap)
        session_id = ctx.storage.start_session(new_session_id())
        target = Path(args.path)
        if target.is_dir():
            results = ctx.ingestion.ingest_directory(
                target, chunk_cfg, session_id=session_id
            )
        else:
            try:
                results = [
                    ctx.ingestion.ingest_file(target, chunk_cfg, session_id=session_id)
                ]
            except LabError as exc:
                print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 1
        for result in results:
            _print_result(result)
        ok = sum(1 for r in results if r.status == "ok")
        dup = sum(1 for r in results if r.status == "duplicate")
        err = sum(1 for r in results if r.status == "error")
        print(f"Done: {ok} indexed, {dup} duplicates, {err} errors")
        return 0
    finally:
        ctx.close()


def cmd_list_docs(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    ctx = build_context(settings, paths)
    try:
        docs = ctx.registry.list_documents()
        if not docs:
            print("No documents indexed yet.")
            return 0
        print(f"{'doc_id':14} {'filename':32} {'type':5} {'pages':6} {'chars':8} collections")
        for d in docs:
            collections = ctx.registry.collections_for(d.doc_id)
            coll_text = ", ".join(f"{c} ({n})" for c, n in collections.items()) or "-"
            print(
                f"{d.doc_id:14} {d.filename[:32]:32} {d.source_type:5} "
                f"{str(d.n_pages if d.n_pages is not None else '-'):6} "
                f"{str(d.n_chars if d.n_chars is not None else '-'):8} {coll_text}"
            )
        problems = ctx.ingestion.check_consistency()
        if problems:
            print(f"\nConsistency warnings: {len(problems)}")
            for p in problems:
                print(f"  - [{p.kind}] {p.detail}")
        return 0
    finally:
        ctx.close()


def cmd_delete_doc(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    ctx = build_context(settings, paths)
    try:
        ctx.ingestion.delete_document(args.doc_id)
        print(f"Deleted document {args.doc_id} from all collections and the registry.")
        return 0
    finally:
        ctx.close()


def cmd_reindex(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    ctx = build_context(settings, paths)
    try:
        chunk_cfg = ChunkConfig(args.chunk_size, args.chunk_overlap)
        report = ctx.ingestion.reindex(chunk_cfg, replace=args.replace)
        print(
            f"Reindex -> {report.collection}: documents={report.documents}, "
            f"reindexed={report.reindexed}, skipped={report.skipped}, chunks={report.n_chunks}"
        )
        for err in report.errors:
            print(f"  error: {err}")
        return 1 if report.errors else 0
    finally:
        ctx.close()


def cmd_query(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    ctx = build_context(settings, paths)
    try:
        cfg = default_pipeline_config(
            settings,
            strategy=args.strategy,
            top_k=args.top_k,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            reranker=args.reranker,
        )
        pipeline = RAGPipeline(cfg, ctx)
        session_id = ctx.storage.start_session(new_session_id())
        answer = pipeline.answer(args.question, session_id=session_id)
        print(f"Answer:    {answer.text}")
        if answer.citations:
            parts = []
            for c in answer.citations:
                page = f"p.{c.page}" if c.page is not None else "p.-"
                parts.append(f"{c.label} {c.filename}, {page}")
            print("Sources:   " + "   ".join(parts))
        if answer.invalid_citations:
            print("Invalid citations dropped: " + ", ".join(answer.invalid_citations))
        print(f"Retrieved: {len(answer.retrieved)} chunks")
        for item in answer.retrieved:
            components = ", ".join(
                f"{k}={v:.4g}" for k, v in item.components.items() if isinstance(v, (int, float))
            )
            page_text = f"p.{item.chunk.page}" if item.chunk.page is not None else "p.-"
            print(
                f"  {item.rank:2}. {item.chunk.filename} {page_text} "
                f"score={item.score:.4f} [{components or item.retriever}]"
            )
        timing = ", ".join(f"{k}={v:.3f}s" for k, v in answer.timings.items())
        print(f"Timings:   {timing}")
        return 0
    except (LabError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        ctx.close()


def cmd_dataset_validate(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    ctx = build_context(settings, paths)
    try:
        dataset_path = Path(args.path)
        dataset = load_dataset(dataset_path)
        known = {d.doc_id for d in ctx.registry.list_documents()}
        problems = validate_dataset(dataset, known_doc_ids=known, strict=True)
        resolver = EvidenceResolver(processed_dir=paths.processed_documents)
        try:
            resolver.resolve_all(dataset)
        except LabError as exc:
            problems.append(str(exc))
        if problems:
            print(f"Dataset validation FAILED ({len(problems)} problems):")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print(
            f"Dataset OK: version={dataset.dataset_version}, "
            f"questions={len(dataset.questions)}, sha256={dataset_hash(dataset_path)}"
        )
        return 0
    except LabError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        ctx.close()


def _load_eval_inputs(
    args: argparse.Namespace, settings: Settings, paths: Paths
) -> tuple[Settings, Paths]:
    if getattr(args, "no_cache", False):
        settings = replace(settings, llm_cache_enabled=False)
    return settings, paths


def cmd_eval(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    settings, paths = _load_eval_inputs(args, settings, paths)
    ctx = build_context(settings, paths)
    try:
        exp = load_experiment_config(Path(args.config), settings)
        cfg = exp.baseline
        dataset_path = Path(args.dataset) if args.dataset else _default_dataset_path(paths)
        dataset = load_dataset(dataset_path)
        runner = EvaluationRunner(ctx)
        run_dir = runner.run(
            cfg,
            dataset,
            split=args.split,
            dataset_path=dataset_path,
            run_id=args.run_id,
        )
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        print(f"Run directory: {run_dir}")
        print(
            f"Questions: {summary['n_questions']} "
            f"(answerable={summary['n_answerable']}, unanswerable={summary['n_unanswerable']}, "
            f"errors={summary['n_errors']})"
        )
        print(f"Hit-Rate (doc):   {summary['hit_rate']['doc']}")
        print(f"Hit-Rate (chunk): {summary['hit_rate']['chunk']}")
        print(
            f"Faithfulness: {summary['faithfulness']['mean']} "
            f"(n={summary['faithfulness']['n']})"
        )
        print(f"Abstention: {summary['abstention']}")
        return 0
    except LabError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        ctx.close()


def cmd_experiment(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    settings, paths = _load_eval_inputs(args, settings, paths)
    ctx = build_context(settings, paths)
    try:
        exp = load_experiment_config(Path(args.config), settings)
        dataset_path = Path(args.dataset) if args.dataset else _default_dataset_path(paths)
        dataset = load_dataset(dataset_path)
        runner = ExperimentRunner(ctx)
        run_dirs = runner.run(exp, dataset, dataset_path=dataset_path, split=args.split)
        print(f"Experiment {exp.name}: {len(run_dirs)} run(s)")
        for run_dir in run_dirs:
            print(f"  {run_dir}")
        return 0
    except LabError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        ctx.close()


def cmd_report(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    try:
        out_dir = ReportBuilder(paths).build(args.experiment)
        print(f"Report written to: {out_dir}")
        return 0
    except LabError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def cmd_judge_calibrate(args: argparse.Namespace, settings: Settings, paths: Paths) -> int:
    ctx = build_context(settings, paths)
    try:
        calibration_path = Path(args.path)
        if not calibration_path.exists():
            raise ConfigError(f"Calibration file not found: {calibration_path}")
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        samples = payload.get("samples", [])
        if not samples:
            raise ConfigError("Calibration file has no samples")
        cfg = default_pipeline_config(settings)
        judge = FaithfulnessJudge(cfg, ctx.judge)
        human_labels: list[str] = []
        judged_faithful: list[bool] = []
        details: list[dict[str, object]] = []
        for sample in samples:
            chunks: list[Chunk] = []
            for index, item in enumerate(sample.get("chunks", [])):
                chunks.append(
                    Chunk(
                        chunk_id=str(item.get("chunk_id", f"cal-{index}")),
                        doc_id=str(item.get("doc_id", "calibration")),
                        filename=str(item.get("filename", "calibration")),
                        page=item.get("page"),
                        chunk_index=index,
                        text=str(item.get("text", "")),
                        char_start=0,
                        char_end=len(str(item.get("text", ""))),
                        token_count=max(1, len(str(item.get("text", "")).split())),
                        truncated_by_embedder=False,
                    )
                )
            result = judge.score(
                str(sample.get("question", "")),
                chunks,
                str(sample.get("answer", "")),
            )
            verdict = result.score is not None and result.score >= 0.5
            human = str(sample.get("human_label", "")).strip().lower()
            human_labels.append(human)
            judged_faithful.append(verdict)
            details.append(
                {
                    "id": sample.get("id"),
                    "human_label": human,
                    "judge_score": result.score,
                    "judge_faithful": verdict,
                    "n_claims": result.n_claims,
                    "agreement": (human == "faithful") == verdict,
                }
            )
        report = compare_with_human_labels(human_labels, judged_faithful)
        report["details"] = details
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Calibration report written to {out_path}")
        print(
            f"n={report['n']} raw_agreement={report['raw_agreement']} "
            f"confusion={report['confusion']}"
        )
        return 0
    except (LabError, json.JSONDecodeError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        ctx.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="RAG Answer Quality Lab command line interface",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="ingest a file or directory of .pdf/.txt/.md files")
    p.add_argument("--path", required=True)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--chunk-overlap", type=int, default=50)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("list-docs", help="list indexed documents")
    p.set_defaults(func=cmd_list_docs)

    p = sub.add_parser("delete-doc", help="delete one document from all stores")
    p.add_argument("--doc-id", required=True)
    p.set_defaults(func=cmd_delete_doc)

    p = sub.add_parser("reindex", help="rebuild chunks/embeddings with a new chunk config")
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--chunk-overlap", type=int, default=50)
    p.add_argument("--replace", action="store_true")
    p.set_defaults(func=cmd_reindex)

    p = sub.add_parser("query", help="ask one question")
    p.add_argument("question")
    p.add_argument("--strategy", choices=("dense", "bm25", "hybrid"), default="dense")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--chunk-overlap", type=int, default=50)
    p.add_argument("--reranker", default=None)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("dataset-validate", help="validate an evaluation dataset")
    p.add_argument("--path", required=True)
    p.set_defaults(func=cmd_dataset_validate)

    p = sub.add_parser("eval", help="run the evaluation on a config")
    p.add_argument("--config", required=True)
    p.add_argument("--split", choices=("dev", "test"), default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("experiment", help="run all configurations in an experiment")
    p.add_argument("--config", required=True)
    p.add_argument("--split", choices=("dev", "test"), default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("report", help="build comparison tables/charts from stored runs")
    p.add_argument("--experiment", required=True)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("judge-calibrate", help="compare judge verdicts to human labels")
    p.add_argument("--path", default="data/evaluation/judge_calibration.json")
    p.add_argument("--out", default="data/evaluation/judge_calibration_report.json")
    p.set_defaults(func=cmd_judge_calibrate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"error: ConfigError: {exc}", file=sys.stderr)
        return 1
    setup_logging(settings.log_level, Paths().logs / "app.log")
    paths = Paths()
    try:
        return int(args.func(args, settings, paths))
    except LabError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
