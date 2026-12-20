"""Configuration: environment settings, pipeline/experiment configs, paths (DEC-018)."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.errors import ConfigError
from src.utils.hashing import hash_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VALID_STRATEGIES = ("dense", "bm25", "hybrid")


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT

    @property
    def raw_documents(self) -> Path:
        return self.root / "data" / "raw_documents"

    @property
    def processed_documents(self) -> Path:
        return self.root / "data" / "processed_documents"

    @property
    def evaluation_dir(self) -> Path:
        return self.root / "data" / "evaluation"

    @property
    def vectorstore(self) -> Path:
        return self.root / "vectorstore"

    @property
    def chroma_dir(self) -> Path:
        return self.vectorstore / "chroma"

    @property
    def experiments_configs(self) -> Path:
        return self.root / "experiments" / "configs"

    @property
    def results(self) -> Path:
        return self.root / "experiments" / "results"

    @property
    def reports(self) -> Path:
        return self.results / "reports"

    @property
    def logs(self) -> Path:
        return self.root / "logs"


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    mistral_api_key: str = ""
    judge_provider: str = "gemini"
    judge_model: str = "gemini-2.5-flash"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_batch_size: int = 32
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 4
    llm_cache_enabled: bool = True
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "urspayce"
    max_upload_mb: float = 25.0
    max_run_cost_usd: float | None = None
    log_level: str = "INFO"
    price_input_usd_per_mtok: float | None = None
    price_output_usd_per_mtok: float | None = None


def _parse_bool(raw: str, default: bool) -> bool:
    if raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_optional_float(raw: str | None, name: str) -> float | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    if env is None:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        env = os.environ

    def get(name: str, default: str = "") -> str:
        return env.get(name, default)

    llm_provider = get("LLM_PROVIDER", "gemini").lower()
    judge_provider = get("JUDGE_PROVIDER", llm_provider).lower()
    default_llm_model = (
        "mistral-small-latest" if llm_provider == "mistral" else "gemini-2.5-flash"
    )
    default_judge_model = (
        "mistral-small-latest" if judge_provider == "mistral" else "gemini-2.5-flash"
    )
    try:
        return Settings(
            llm_provider=llm_provider,
            llm_model=get("LLM_MODEL", "") or default_llm_model,
            gemini_api_key=get("GEMINI_API_KEY"),
            mistral_api_key=get("MISTRAL_API_KEY"),
            judge_provider=judge_provider,
            judge_model=get("JUDGE_MODEL", "") or default_judge_model,
            embedding_model=get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            embedding_batch_size=int(get("EMBEDDING_BATCH_SIZE", "32") or 32),
            llm_timeout_s=float(get("LLM_TIMEOUT_S", "30") or 30),
            llm_max_retries=int(get("LLM_MAX_RETRIES", "4") or 4),
            llm_cache_enabled=_parse_bool(get("LLM_CACHE_ENABLED", "true"), True),
            mongodb_uri=get("MONGODB_URI", "") or "mongodb://localhost:27017",
            mongodb_db=get("MONGODB_DB", "") or "urspayce",
            max_upload_mb=float(get("MAX_UPLOAD_MB", "25") or 25),
            max_run_cost_usd=_parse_optional_float(env.get("MAX_RUN_COST_USD"), "MAX_RUN_COST_USD"),
            log_level=get("LOG_LEVEL", "INFO").upper(),
            price_input_usd_per_mtok=_parse_optional_float(
                env.get("PRICE_INPUT_USD_PER_MTOK"), "PRICE_INPUT_USD_PER_MTOK"
            ),
            price_output_usd_per_mtok=_parse_optional_float(
                env.get("PRICE_OUTPUT_USD_PER_MTOK"), "PRICE_OUTPUT_USD_PER_MTOK"
            ),
        )
    except ValueError as exc:
        raise ConfigError(f"Invalid numeric setting in environment: {exc}") from exc


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int = 500
    chunk_overlap: int = 50

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ConfigError("chunk_size must be > 0")
        if self.chunk_overlap < 0:
            raise ConfigError("chunk_overlap must be >= 0")
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError("chunk_overlap must be smaller than chunk_size")


def derive_embedder_slug(model_id: str) -> str:
    tail = model_id.rstrip("/").split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9]+", "-", tail).strip("-")
    return slug or "embedder"


def derive_collection_name(embedding_model: str, chunk_size: int, chunk_overlap: int) -> str:
    slug = derive_embedder_slug(embedding_model)
    return f"chunks__{slug}__cs{chunk_size}_ov{chunk_overlap}"


@dataclass(frozen=True)
class PipelineConfig:
    name: str = "baseline"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = 500
    chunk_overlap: int = 50
    strategy: str = "dense"
    top_k: int = 5
    reranker: str | None = None
    candidate_pool: int = 30
    rrf_k: int = 60
    min_evidence_coverage: float = 0.5
    temperature: float = 0.0
    max_output_tokens: int = 1024
    prompt_version: str = "gen-v1"
    judge_prompt_version: str = "judge-v1"

    def __post_init__(self) -> None:
        if self.strategy not in VALID_STRATEGIES:
            raise ConfigError(f"strategy must be one of {VALID_STRATEGIES}, got {self.strategy!r}")
        if not 1 <= self.top_k <= 20:
            raise ConfigError("top_k must be between 1 and 20")
        if self.chunk_size <= 0 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError("chunk config must satisfy chunk_size > 0 and 0 <= overlap < size")
        if self.candidate_pool < self.top_k:
            raise ConfigError("candidate_pool must be >= top_k")
        if self.rrf_k <= 0:
            raise ConfigError("rrf_k must be > 0")
        if not 0 < self.min_evidence_coverage <= 1:
            raise ConfigError("min_evidence_coverage must be in (0, 1]")

    @property
    def chunk_config(self) -> ChunkConfig:
        return ChunkConfig(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)

    @property
    def embedder_slug(self) -> str:
        return derive_embedder_slug(self.embedding_model)

    @property
    def collection_name(self) -> str:
        return derive_collection_name(self.embedding_model, self.chunk_size, self.chunk_overlap)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def config_hash(self) -> str:
        payload = asdict(self)
        payload.pop("name", None)
        return hash_json(payload)

    def with_overrides(self, **overrides: Any) -> PipelineConfig:
        cleaned = {k: v for k, v in overrides.items() if v is not None}
        if "reranker" in cleaned and cleaned["reranker"] in ("", "none", "None"):
            cleaned["reranker"] = None
        return replace(self, **cleaned)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    kind: str
    baseline: PipelineConfig
    variants: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    targets: tuple[str, ...] = field(default_factory=tuple)


def _build_pipeline_config(table: Mapping[str, Any], settings: Settings, name: str) -> PipelineConfig:
    allowed = set(PipelineConfig.__dataclass_fields__)
    data: dict[str, Any] = {"name": name, "embedding_model": settings.embedding_model}
    for key, value in table.items():
        if key not in allowed:
            raise ConfigError(f"Unknown pipeline config key: {key!r}")
        if key == "reranker" and value in ("", "none"):
            value = None
        data[key] = value
    try:
        return PipelineConfig(**data)
    except TypeError as exc:
        raise ConfigError(str(exc)) from exc


def load_experiment_config(path: Path, settings: Settings | None = None) -> ExperimentConfig:
    settings = settings or load_settings()
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"Experiment config not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc
    name = str(raw.get("name") or path.stem)
    description = str(raw.get("description", ""))
    kind = str(raw.get("kind", "ofat"))
    baseline_table = raw.get("baseline", {})
    if not isinstance(baseline_table, dict):
        raise ConfigError("'baseline' must be a table")
    baseline = _build_pipeline_config(baseline_table, settings, name=f"{name}__baseline")
    variants_raw = raw.get("variants", [])
    if not isinstance(variants_raw, list):
        raise ConfigError("'variants' must be an array of tables")
    variants: list[dict[str, Any]] = []
    for item in variants_raw:
        if not isinstance(item, dict):
            raise ConfigError("Each variant must be a table")
        cleaned = {k: (None if k == "reranker" and v in ("", "none") else v) for k, v in item.items()}
        unknown = set(cleaned) - set(PipelineConfig.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"Unknown variant keys: {sorted(unknown)}")
        variants.append(cleaned)
    targets_raw = raw.get("targets", [])
    targets = tuple(str(t) for t in targets_raw) if isinstance(targets_raw, list) else ()
    return ExperimentConfig(
        name=name,
        description=description,
        kind=kind,
        baseline=baseline,
        variants=tuple(variants),
        targets=targets,
    )
