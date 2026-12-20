"""Deterministic fake LLM client for tests and offline demos (C-BIZ-5)."""

from __future__ import annotations

import json
import re
import time

from src.generation.llm_base import LLMClient, LLMRequest, LLMResponse

_SOURCE_RE = re.compile(r'<source id="(S\d+)">\n?(.*?)\n?</source>', re.DOTALL)
_JUDGE_MARKER = "atomic factual claims"


class FakeLLMClient(LLMClient):
    """Returns canned responses in order when provided; otherwise deterministic output."""

    provider = "fake"

    def __init__(
        self,
        model: str = "fake-model",
        responses: list[str] | None = None,
        *,
        fail_times: int = 0,
    ) -> None:
        self.model = model
        self._responses = list(responses or [])
        self._fail_times = fail_times
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        start = time.perf_counter()
        if self._fail_times > 0:
            self._fail_times -= 1
            from src.errors import LLMRateLimitError

            raise LLMRateLimitError("fake rate limit (429)", retry_after=0.0)
        if self._responses:
            text = self._responses.pop(0)
        elif _JUDGE_MARKER in (request.system or "").lower() or request.prompt_version.startswith("judge"):
            text = self._judge_response(request.prompt)
        else:
            text = self._generation_response(request.prompt)
        elapsed = max(1e-6, time.perf_counter() - start)
        return LLMResponse(
            text=text,
            prompt_tokens=max(1, len(request.prompt) // 4),
            completion_tokens=max(1, len(text) // 4),
            latency_s=elapsed,
            model=self.model,
            cached=False,
        )

    @staticmethod
    def _generation_response(prompt: str) -> str:
        sources = _SOURCE_RE.findall(prompt)
        question_match = re.search(r"Question:\s*(.+?)(?:\n|$)", prompt)
        question = question_match.group(1).strip() if question_match else ""
        if not sources or "unanswerable-no-sources" in question.lower():
            return json.dumps(
                {
                    "answer": "The indexed documents do not contain enough information.",
                    "sufficient_context": False,
                    "citations": [],
                }
            )
        first_label, first_text = sources[0]
        sentence = re.split(r"(?<=[.!?])\s+", first_text.strip())[0][:220].strip()
        return json.dumps(
            {
                "answer": f"Based on the provided sources: {sentence} [{first_label}]",
                "sufficient_context": True,
                "citations": [first_label],
            }
        )

    @staticmethod
    def _judge_response(prompt: str) -> str:
        answer_match = re.search(r"<answer>\n?(.*?)\n?</answer>", prompt, re.DOTALL)
        answer = answer_match.group(1).strip() if answer_match else prompt[:200]
        cleaned = re.sub(r"\[S\d+\]", "", answer)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        claims = [
            {"text": sentence[:200], "verdict": "supported"} for sentence in sentences[:5]
        ]
        if not claims:
            claims = [{"text": cleaned[:200] or "answer", "verdict": "supported"}]
        return json.dumps({"claims": claims})
