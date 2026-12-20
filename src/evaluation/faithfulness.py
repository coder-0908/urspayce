"""Custom LLM-as-judge faithfulness scoring (DEC-012)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from src.config import PipelineConfig
from src.errors import LLMResponseFormatError
from src.generation.generator import JudgeOutput, parse_json_object
from src.generation.llm_base import LLMClient, LLMRequest
from src.generation.prompts import JUDGE_SYSTEM_PROMPT, build_judge_prompt
from src.models import Chunk


@dataclass
class FaithfulnessResult:
    score: float | None
    n_claims: int
    claims: list[dict[str, str]] = field(default_factory=list)
    latency_s: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool = False


class FaithfulnessJudge:
    def __init__(self, cfg: PipelineConfig, client: LLMClient) -> None:
        self.cfg = cfg
        self.client = client

    def score(self, question: str, chunks: list[Chunk], answer: str) -> FaithfulnessResult:
        prompt = build_judge_prompt(question, chunks, answer)
        request = LLMRequest(
            prompt=prompt,
            system=JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=1024,
            json_mode=True,
            prompt_version=self.cfg.judge_prompt_version,
        )
        start = time.perf_counter()
        response = self.client.complete(request)
        elapsed = time.perf_counter() - start
        try:
            parsed = JudgeOutput.model_validate(parse_json_object(response.text))
        except (ValueError, ValidationError) as exc:
            raise LLMResponseFormatError(f"Judge returned invalid JSON: {exc}") from exc
        claims = [
            {"text": claim.text, "verdict": claim.verdict}
            for claim in parsed.claims
        ]
        n_claims = len(claims)
        if n_claims == 0:
            score: float | None = None
        else:
            supported = sum(1 for c in claims if c["verdict"] == "supported")
            score = supported / n_claims
        return FaithfulnessResult(
            score=score,
            n_claims=n_claims,
            claims=claims,
            latency_s=elapsed,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cached=response.cached,
        )
