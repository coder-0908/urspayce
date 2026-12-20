"""Experiment expansion and deduplication (FR-EXP-01..06)."""

from __future__ import annotations

from src.config import ExperimentConfig, PipelineConfig


def expand(experiment: ExperimentConfig) -> list[PipelineConfig]:
    """Expand an experiment into deduplicated PipelineConfigs (baseline first)."""
    baseline = experiment.baseline
    candidates: list[PipelineConfig] = [baseline]
    for index, variant in enumerate(experiment.variants, start=1):
        label = ", ".join(f"{k}={v}" for k, v in variant.items() if v is not None) or f"variant{index}"
        name = f"{experiment.name}__{label}"
        candidates.append(baseline.with_overrides(name=name, **variant))
    seen: set[str] = set()
    unique: list[PipelineConfig] = []
    for cfg in candidates:
        digest = cfg.config_hash
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(cfg)
    return unique
