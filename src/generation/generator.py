"""Grounded answer generator with JSON validation and citation mapping."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src.config import PipelineConfig
from src.errors import LLMResponseFormatError
from src.generation.citations import ABSTAIN_MESSAGE, resolve_citations
from src.generation.llm_base import LLMClient, LLMRequest
from src.generation.prompts import REPAIR_INSTRUCTION, build_rag_prompt
from src.models import Answer, Chunk, RetrievedChunk
from src.utils.text import extract_citation_labels

logger = logging.getLogger(__name__)


class ParsedGeneration(BaseModel):
    answer: str
    sufficient_context: bool = True
    citations: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    text: str
    verdict: Literal["supported", "unsupported", "contradicted"]


class JudgeOutput(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


def parse_json_object(text: str) -> dict[str, object]:
    """Tolerant JSON extraction: strip code fences and surrounding prose."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise ValueError("No JSON object found in response")


class Generator:
    def __init__(
        self,
        cfg: PipelineConfig,
        client: LLMClient,
        *,
        max_context_tokens: int = 8000,
    ) -> None:
        self.cfg = cfg
        self.client = client
        self.max_context_tokens = max_context_tokens

    def _truncate_chunks(
        self, question: str, chunks: list[Chunk]
    ) -> tuple[list[Chunk], bool]:
        from src.utils.tokens import estimate_tokens

        kept = list(chunks)
        truncated = False
        while kept and estimate_tokens(build_rag_prompt(question, kept).prompt) > self.max_context_tokens:
            kept.pop()  # drop lowest-ranked chunk
            truncated = True
        if truncated:
            logger.warning(
                "Prompt exceeded context budget; dropped lowest-ranked chunks",
                extra={"component": "generator", "kept": len(kept)},
            )
        return kept, truncated

    def _parse(self, text: str) -> ParsedGeneration:
        raw = parse_json_object(text)
        return ParsedGeneration.model_validate(raw)

    def generate(self, question: str, retrieved: list[RetrievedChunk]) -> Answer:
        config_hash = self.cfg.config_hash
        if not retrieved:
            return Answer(
                question=question,
                text=ABSTAIN_MESSAGE,
                abstained=True,
                citations=[],
                retrieved=[],
                invalid_citations=[],
                timings={"generation": 0.0},
                tokens={"gen_prompt": None, "gen_completion": None},
                config_hash=config_hash,
            )
        chunks = [r.chunk for r in retrieved]
        chunks, truncated = self._truncate_chunks(question, chunks)
        # Rebuild retrieved list to match chunks actually shown to the model.
        kept_ids = {c.chunk_id for c in chunks}
        shown = [r for r in retrieved if r.chunk.chunk_id in kept_ids]
        bundle = build_rag_prompt(question, chunks)

        start = time.perf_counter()
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        parsed: ParsedGeneration | None = None
        last_error = ""
        prompt = bundle.prompt

        for attempt in range(2):  # initial call + one repair retry
            request = LLMRequest(
                prompt=prompt,
                system=bundle.system,
                temperature=self.cfg.temperature,
                max_output_tokens=self.cfg.max_output_tokens,
                json_mode=True,
                prompt_version=self.cfg.prompt_version,
            )
            response = self.client.complete(request)
            prompt_tokens = (prompt_tokens or 0) + (response.prompt_tokens or 0)
            completion_tokens = (completion_tokens or 0) + (response.completion_tokens or 0)
            try:
                parsed = self._parse(response.text)
                break
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)
                logger.warning(
                    "LLM response failed validation (attempt %d): %s",
                    attempt + 1,
                    exc,
                )
                if attempt == 0:
                    prompt = bundle.prompt + REPAIR_INSTRUCTION
        elapsed = time.perf_counter() - start
        if parsed is None:
            raise LLMResponseFormatError(
                f"Model did not return valid JSON after one repair retry: {last_error}"
            )

        if not parsed.sufficient_context or not parsed.answer.strip():
            return Answer(
                question=question,
                text=ABSTAIN_MESSAGE,
                abstained=True,
                citations=[],
                retrieved=shown,
                invalid_citations=[],
                timings={"generation": elapsed},
                tokens={"gen_prompt": prompt_tokens, "gen_completion": completion_tokens},
                config_hash=config_hash,
                context_truncated=truncated,
            )

        labels: list[object] = list(parsed.citations)
        for label in extract_citation_labels(parsed.answer):
            if label not in labels:
                labels.append(label)
        citations, invalid = resolve_citations(labels, bundle.label_map)
        return Answer(
            question=question,
            text=parsed.answer.strip(),
            abstained=False,
            citations=citations,
            retrieved=shown,
            invalid_citations=invalid,
            timings={"generation": elapsed},
            tokens={"gen_prompt": prompt_tokens, "gen_completion": completion_tokens},
            config_hash=config_hash,
            context_truncated=truncated,
        )
