"""LLM clients. Uses the OpenAI-compatible /chat/completions API over httpx, so one client
covers OpenAI, Azure OpenAI (via a compatible gateway), Ollama, vLLM and LM Studio
without pulling in vendor SDKs."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from app.config import Settings


@dataclass
class LLMResult:
    text: str
    usage: dict = field(default_factory=dict)


class LLM(Protocol):
    def complete(self, system: str, user: str) -> LLMResult: ...


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0,
                 timeout_s: float = 60.0, max_retries: int = 3):
        self._model, self._temperature, self._retries = model, temperature, max_retries
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s,
                                    headers={"Authorization": f"Bearer {api_key}"})

    def complete(self, system: str, user: str) -> LLMResult:
        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        for attempt in range(self._retries):
            try:
                resp = self._client.post("/chat/completions", json=payload)
                # Retry only on rate limits and server errors; 4xx means our request is wrong.
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError("retryable", request=resp.request, response=resp)
                resp.raise_for_status()
                body = resp.json()
                return LLMResult(body["choices"][0]["message"]["content"], body.get("usage", {}))
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == self._retries - 1:
                    raise
                time.sleep(2 ** attempt)  # exponential backoff: 1s, 2s, ...
        raise RuntimeError("unreachable")


class FakeLLM:
    """Extractive stand-in for tests and offline demos: from each of the top two context
    blocks it picks the sentence sharing the most words with the question, and cites it.
    Lets the full pipeline, citation checks and eval run without an API key. Real LLM
    numbers come from `python -m eval.run_eval --llm real`."""

    def complete(self, system: str, user: str) -> LLMResult:
        from app.text import tokenize

        question = user.rsplit("\nQuestion:", 1)[-1]
        q_terms = set(tokenize(question))
        blocks = re.findall(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\] \(source|\nQuestion:|\Z)",
                            user, re.S)
        if not blocks:
            return LLMResult("I could not find this in the provided documents.")
        parts = []
        for ref, body in blocks[:2]:
            body_lines = [ln for ln in body.strip().splitlines() if not ln.startswith("[")]
            text = " ".join(ln.strip().lstrip("-").strip() for ln in body_lines)
            sentences = [x for x in re.split(r"(?<=[.!?])\s+", text) if x]
            if not sentences:
                continue
            best = max(sentences, key=lambda x: len(q_terms & set(tokenize(x))))
            parts.append(f"{best} [{ref}]")
        return LLMResult(" ".join(parts), {"prompt_tokens": len(user) // 4})


def build_llm(s: Settings) -> LLM:
    if s.llm_provider == "fake":
        return FakeLLM()
    return OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_temperature,
                               s.llm_timeout_s, max(1, s.llm_max_retries))
