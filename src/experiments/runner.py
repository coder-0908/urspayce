"""Experiment runner: reuse stored runs, execute missing configurations."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from src.config import ExperimentConfig
from src.evaluation.dataset import EvalDataset, dataset_hash
from src.evaluation.runner import EvaluationRunner
from src.experiments.grid import expand
from src.pipeline import AppContext
from src.utils.hashing import hash_json

logger = logging.getLogger(__name__)


def _find_existing_run(
    results_dir: Path,
    config_hash: str,
    dataset_sha: str,
    split: str | None,
    prompt_version: str,
    judge_prompt_version: str,
) -> Path | None:
    if not results_dir.is_dir():
        return None
    for run_dir in sorted(results_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        summary_path = run_dir / "summary.json"
        config_path = run_dir / "config.json"
        metadata_path = run_dir / "metadata.json"
        if not (summary_path.exists() and config_path.exists() and metadata_path.exists()):
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(config.get("config_hash")) != config_hash:
            continue
        if str(metadata.get("dataset_sha256")) != dataset_sha:
            continue
        if metadata.get("split") != split:
            continue
        prompts = metadata.get("prompt_versions") or {}
        if prompts.get("gen") != prompt_version or prompts.get("judge") != judge_prompt_version:
            continue
        return run_dir
    return None


class ExperimentRunner:
    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx

    def run(
        self,
        exp: ExperimentConfig,
        dataset: EvalDataset,
        *,
        dataset_path: Path | None = None,
        split: str | None = None,
        strict_validation: bool = False,
    ) -> list[Path]:
        ds_sha = dataset_hash(dataset_path) if dataset_path else hash_json(dataset.model_dump())
        configs = expand(exp)
        runner = EvaluationRunner(self.ctx)
        run_dirs: list[Path] = []
        for cfg in configs:
            existing = _find_existing_run(
                self.ctx.paths.results,
                cfg.config_hash,
                ds_sha,
                split,
                cfg.prompt_version,
                cfg.judge_prompt_version,
            )
            if existing is not None:
                logger.info("Reusing stored run %s for %s", existing.name, cfg.name)
                run_dirs.append(existing)
                continue
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", cfg.name).strip("-") or "run"
            run_id = f"{safe_name}-{cfg.config_hash[:8]}-{ds_sha[:8]}"
            logger.info("Running experiment config %s (run_id=%s)", cfg.name, run_id)
            run_dir = runner.run(
                cfg,
                dataset,
                split=split,
                dataset_path=dataset_path,
                run_id=run_id,
                experiment=exp.name,
                strict_validation=strict_validation,
            )
            run_dirs.append(run_dir)
        return run_dirs
