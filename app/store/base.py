from typing import Protocol

import numpy as np

from app.models import Chunk, ScoredChunk


class VectorStore(Protocol):
    """Both search methods return results sorted best-first."""

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[ScoredChunk]: ...

    def sparse_search(self, query: str, k: int) -> list[ScoredChunk]: ...

    def count(self) -> int: ...

    def clear(self) -> None: ...
