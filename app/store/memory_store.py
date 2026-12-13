"""In-process store: numpy matrix for dense search, BM25 (Okapi) for sparse search.
Ideal for tests, the eval harness, and corpora up to ~100k chunks."""
from __future__ import annotations

import threading

import numpy as np
from rank_bm25 import BM25Okapi

from app.models import Chunk, ScoredChunk
from app.text import tokenize


class InMemoryStore:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._ids: dict[str, int] = {}
        self._matrix: np.ndarray | None = None
        self._bm25: BM25Okapi | None = None
        self._lock = threading.Lock()

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        with self._lock:
            for chunk, vec in zip(chunks, vectors):
                if chunk.id in self._ids:  # upsert: re-ingesting a doc replaces its chunks
                    i = self._ids[chunk.id]
                    self._chunks[i] = chunk
                    self._matrix[i] = vec
                    continue
                self._ids[chunk.id] = len(self._chunks)
                self._chunks.append(chunk)
                v = vec[None, :].astype(np.float32)
                self._matrix = v if self._matrix is None else np.vstack([self._matrix, v])
            # BM25 statistics (IDF, avg doc length) depend on the whole corpus -> rebuild.
            self._bm25 = BM25Okapi([tokenize(c.text) for c in self._chunks])

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[ScoredChunk]:
        if self._matrix is None:
            return []
        scores = self._matrix @ query_vec.astype(np.float32)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]  # O(n) selection, then sort only k
        top = top[np.argsort(-scores[top])]
        return [ScoredChunk(self._chunks[i], float(scores[i]), "dense") for i in top]

    def sparse_search(self, query: str, k: int) -> list[ScoredChunk]:
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores)[:k]
        return [ScoredChunk(self._chunks[i], float(scores[i]), "sparse")
                for i in order if scores[i] > 0]

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        with self._lock:
            self._chunks, self._ids, self._matrix, self._bm25 = [], {}, None, None
