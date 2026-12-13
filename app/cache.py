"""Semantic cache: if a new question's embedding is almost identical to a previously
answered one (cosine >= threshold), return the stored answer and skip the LLM call.

Cuts cost and latency for the repetitive questions typical of an internal help desk.
The threshold is deliberately high (0.97): a false cache hit returns an answer to a
*different* question, which is worse than paying for an extra LLM call.
The cache must be cleared whenever the corpus changes, or it can serve stale answers.
"""
from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np


class SemanticCache:
    def __init__(self, threshold: float = 0.97, max_entries: int = 1000):
        self.threshold, self.max_entries = threshold, max_entries
        self._entries: OrderedDict[str, tuple[np.ndarray, object]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, vec: np.ndarray):
        with self._lock:
            best_key, best_sim = None, -1.0
            for key, (v, _) in self._entries.items():
                sim = float(v @ vec)
                if sim > best_sim:
                    best_key, best_sim = key, sim
            if best_key is not None and best_sim >= self.threshold:
                self._entries.move_to_end(best_key)  # LRU bookkeeping
                self.hits += 1
                return self._entries[best_key][1]
            self.misses += 1
            return None

    def put(self, key: str, vec: np.ndarray, value) -> None:
        with self._lock:
            self._entries[key] = (vec, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)  # evict least recently used

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
