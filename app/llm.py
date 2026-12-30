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

    MAX_SENTENCES = 3

    def complete(self, system: str, user: str) -> LLMResult:
        from app.text import tokenize

        question = user.rsplit("\nQuestion:", 1)[-1]
        q_terms = set(tokenize(question))
        blocks = re.findall(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\] \(source|\nQuestion:|\Z)",
                            user, re.S)
        if not blocks:
            return LLMResult("I could not find this in the provided documents.")
        scored = []  # (score, block order, sentence order, ref, sentence)
        for b, (ref, body) in enumerate(blocks[:3]):
            for i, sent in enumerate(_prose_sentences(body)):
                overlap = len(q_terms & set(tokenize(sent)))
                if overlap:
                    # Earlier (better-ranked) blocks win ties; a mild length penalty stops one
                    # long run-on line from beating a precise sentence.
                    scored.append((overlap - 0.3 * b - len(sent) / 1000, b, i, ref, sent))
        if not scored:
            return LLMResult("I could not find this in the provided documents.")
        best, seen = [], set()
        for item in sorted(scored, reverse=True):  # overlapping chunks repeat sentences
            if item[4] not in seen:
                seen.add(item[4])
                best.append(item)
            if len(best) == self.MAX_SENTENCES:
                break
        best.sort(key=lambda x: (x[1], x[2]))  # read in document order
        answer = " ".join(f"{sent} [{ref}]" for _, _, _, ref, sent in best)
        return LLMResult(answer, {"prompt_tokens": len(user) // 4})


_CODE_LINE = re.compile(
    r"^\s*(assert|def|class|import|from|return|for|while|if|elif|else|try|except|finally|with|print|"
    r"async|await|yield|raise|@|#|>>>)\b|[=]{1,2}|\w+\(.*\)\s*$|^[\]\[{}(),:;]+$"
)


def _prose_sentences(body: str) -> list[str]:
    """Sentences of natural-language text in a context block. Lines that look like code, and
    heading lines (short, or ending with '?'), are skipped: an extractive answer should quote
    the explanation, not the snippet or the question it came from."""
    lines = []
    for ln in body.strip().splitlines():
        ln = ln.strip().lstrip("-").strip()
        if not ln or ln.startswith("[") or _CODE_LINE.search(ln):
            continue
        lines.append(ln)
    text = " ".join(lines)
    out = []
    for sent in re.split(r"(?<=[.!])\s+(?=[A-Z(\"'])", text):
        sent = sent.strip()
        if "?" in sent:  # drop a question heading glued to the start of the sentence
            sent = sent.rsplit("?", 1)[-1].strip()
        if len(sent.split()) >= 4 and sent[-1:] in ".!)":
            out.append(sent)
    return out


def build_llm(s: Settings) -> LLM:
    if s.llm_provider == "fake":
        return FakeLLM()
    return OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_temperature,
                               s.llm_timeout_s, max(1, s.llm_max_retries))
