from __future__ import annotations

import csv
import json
from pathlib import Path

from src.config import ChunkConfig, ExperimentConfig, PipelineConfig
from src.evaluation.dataset import load_dataset
from src.evaluation.runner import EvaluationRunner
from src.experiments.report import ReportBuilder
from src.experiments.runner import ExperimentRunner

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "data" / "raw_documents" / "sample_corpus"
DATASET_PATH = ROOT / "data" / "evaluation" / "dataset_v1.0.0.json"


def _cfg(name: str = "baseline", **overrides) -> PipelineConfig:
    data = {
        "name": name,
        "embedding_model": "hash",
        "chunk_size": 200,
        "chunk_overlap": 20,
        "strategy": "hybrid",
        "top_k": 5,
    }
    data.update(overrides)
    return PipelineConfig(**data)


def _prepare(ctx):
    ctx.ingestion.ingest_directory(SAMPLE_DIR, ChunkConfig(200, 20))
    return load_dataset(DATASET_PATH)


def test_evaluation_run_writes_artefacts_and_reproduces(ctx) -> None:
    dataset = _prepare(ctx)
    runner = EvaluationRunner(ctx)
    run_dir = runner.run(_cfg(), dataset, dataset_path=DATASET_PATH, run_id="test-run")
    for filename in ("config.json", "metadata.json", "queries.jsonl", "summary.json"):
        assert (run_dir / filename).exists(), filename

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_questions"] == 12
    assert summary["n_answerable"] == 10
    assert summary["n_unanswerable"] == 2
    assert summary["n_errors"] == 0
    doc_hits = [summary["hit_rate"]["doc"][k] for k in ("3", "5", "10")]
    chunk_hits = [summary["hit_rate"]["chunk"][k] for k in ("3", "5", "10")]
    assert all(v is not None for v in doc_hits + chunk_hits)
    assert doc_hits[0] <= doc_hits[1] <= doc_hits[2]
    assert chunk_hits[0] <= chunk_hits[1] <= chunk_hits[2]
    assert doc_hits[2] >= chunk_hits[2]
    assert summary["faithfulness"]["n"] > 0
    assert summary["faithfulness"]["mean"] == 1.0
    assert summary["abstention"]["accuracy_on_unanswerable"] is not None

    records = [
        json.loads(line)
        for line in (run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 12
    first = records[0]
    for key in (
        "question_id",
        "answerable",
        "category",
        "split",
        "ranking",
        "doc_hit",
        "chunk_hit",
        "faithfulness",
        "abstention_outcome",
        "latency_s",
        "tokens",
        "error",
    ):
        assert key in first
    assert len(first["ranking"]) <= 10

    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["dataset_version"] == "1.0.0"
    assert metadata["embedder_id"] == "hash"
    assert metadata["prompt_versions"] == {"gen": "gen-v1", "judge": "judge-v1"}

    # Re-run with the same run id resumes from stored records and gives identical metrics.
    run_dir2 = runner.run(_cfg(), dataset, dataset_path=DATASET_PATH, run_id="test-run")
    assert run_dir2 == run_dir
    records2 = [
        json.loads(line)
        for line in (run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records2) == 12
    summary2 = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary2 == summary


def test_generation_errors_are_recorded_without_aborting(make_ctx) -> None:
    ctx = make_ctx(responses=["not json"] * 100)
    dataset = _prepare(ctx)
    runner = EvaluationRunner(ctx)
    run_dir = runner.run(_cfg(), dataset, dataset_path=DATASET_PATH, run_id="failing-run")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_questions"] == 12
    assert summary["n_errors"] == 12
    records = [
        json.loads(line)
        for line in (run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(r["error"]["stage"] == "generation" for r in records)
    assert all(r["error"]["type"] == "LLMResponseFormatError" for r in records)


def test_experiment_runner_reuses_runs_and_builds_report(ctx) -> None:
    dataset = _prepare(ctx)
    exp = ExperimentConfig(
        name="mini_exp",
        description="two configs",
        kind="ofat",
        baseline=_cfg(name="mini_exp__base"),
        variants=({"top_k": 3},),
    )
    runner = ExperimentRunner(ctx)
    first_dirs = runner.run(exp, dataset, dataset_path=DATASET_PATH, split="dev")
    assert len(first_dirs) == 2
    assert len({d.name for d in first_dirs}) == 2
    for run_dir in first_dirs:
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        assert metadata["experiment"] == "mini_exp"
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["n_questions"] == 2
    second_dirs = runner.run(exp, dataset, dataset_path=DATASET_PATH, split="dev")
    assert [d.name for d in second_dirs] == [d.name for d in first_dirs]

    report_dir = ReportBuilder(ctx.paths).build("mini_exp")
    csv_path = report_dir / "comparison.csv"
    assert csv_path.exists()
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert (report_dir / "report.md").exists()
    assert (report_dir / "hit_rate.html").exists()
