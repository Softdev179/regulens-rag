"""Embedding providers. All return L2-normalised float32 matrices so that a dot product
equals cosine similarity."""
from __future__ import annotations

import hashlib
from typing import Protocol

import httpx
import numpy as np

from app.config import Settings
from app.text import tokenize


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    """Deterministic, dependency-free embedder (feature hashing of words + word bigrams +
    character trigrams). Not semantic like a neural model, but good enough to run the whole
    pipeline, the tests and CI offline. Swap for a real model with EMBED_PROVIDER."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = tokenize(text)
        feats = [(f"w:{w}", 1.0) for w in words]
        feats += [(f"b:{a}_{b}", 0.7) for a, b in zip(words, words[1:])]
        for w in words:
            padded = f"#{w}#"
            feats += [(f"c:{padded[i:i + 3]}", 0.3) for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, weight in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                sign = 1.0 if (h >> 63) & 1 else -1.0  # signed hashing reduces collision bias
                out[row, h % self.dim] += sign * weight
        return _normalise(out)


class OpenAICompatibleEmbedder:
    """Calls POST {base_url}/embeddings. Works with OpenAI, Ollama (/v1), vLLM, LM Studio."""

    def __init__(self, base_url: str, api_key: str, model: str, dim: int, batch_size: int = 64,
                 timeout_s: float = 60.0):
        self.dim = dim
        self._model = model
        self._batch = batch_size
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s,
                                    headers={"Authorization": f"Bearer {api_key}"})

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            resp = self._client.post("/embeddings",
                                     json={"model": self._model, "input": texts[i:i + self._batch]})
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            vectors.extend(d["embedding"] for d in data)
        m = np.asarray(vectors, dtype=np.float32)
        if m.shape[1] != self.dim:
            raise ValueError(f"Embedding dim {m.shape[1]} != EMBED_DIM {self.dim}; fix the config")
        return _normalise(m)


class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.asarray(self._model.encode(texts, batch_size=32)))


def build_embedder(s: Settings) -> Embedder:
    if s.embed_provider == "hashing":
        return HashingEmbedder(s.embed_dim)
    if s.embed_provider == "sentence_transformers":
        return SentenceTransformerEmbedder(s.embed_model)
    return OpenAICompatibleEmbedder(s.embed_base_url or s.llm_base_url, s.llm_api_key,
                                    s.embed_model, s.embed_dim)
