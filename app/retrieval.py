"""Hybrid retrieval with Reciprocal Rank Fusion, followed by reranking.

Why hybrid? Dense vectors capture meaning ("customer identity checks" ~ "KYC"), while
BM25 nails exact tokens that embeddings blur: clause numbers, acronyms (CKYCR, NEFT),
amounts ("Rs 50,000"). Regulatory Q&A needs both.

Why RRF instead of adding scores? Cosine similarity (0..1) and BM25 (unbounded) live on
different scales, so a weighted sum needs per-corpus tuning. RRF uses only ranks:

    rrf(d) = sum over retrievers r of 1 / (k + rank_r(d))      (k = 60 by convention)

which is scale-free and robust (Cormack et al., SIGIR 2009).
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from app.config import Settings
from app.embeddings import Embedder
from app.models import ScoredChunk
from app.store.base import VectorStore
from app.text import tokenize


def reciprocal_rank_fusion(result_lists: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    fused: dict[str, float] = {}
    by_id: dict[str, ScoredChunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            fused[item.chunk.id] = fused.get(item.chunk.id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(item.chunk.id, item)
    ordered = sorted(fused, key=fused.__getitem__, reverse=True)
    return [ScoredChunk(by_id[i].chunk, fused[i], "hybrid") for i in ordered]


# ---------------------------------------------------------------- rerankers


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]: ...


class NoopReranker:
    """Keeps fusion order. Scores are RRF scores, so set MIN_RELEVANCE=0 with this one."""

    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


class LexicalReranker:
    """Cheap, dependency-free reranker scoring 0..1.

    score = 0.7 * idf-weighted coverage of query terms + 0.3 * query-bigram overlap.
    IDF is estimated over the candidate set, so terms present in every candidate
    ("bank", "customer") count for little and the rare, specific terms decide.
    Use the cross-encoder in production; this one keeps the pipeline runnable offline.
    """

    def rerank(self, query, candidates, top_k):
        q_terms = list(dict.fromkeys(tokenize(query)))
        if not q_terms or not candidates:
            return candidates[:top_k]
        cand_tokens = [tokenize(c.chunk.text) for c in candidates]
        cand_sets = [set(t) for t in cand_tokens]
        n = len(candidates)
        idf = {t: math.log(1 + (n + 1) / (1 + sum(t in s for s in cand_sets))) for t in q_terms}
        idf_total = sum(idf.values())
        q_bigrams = set(zip(q_terms, q_terms[1:]))

        rescored = []
        for item, toks, tset in zip(candidates, cand_tokens, cand_sets):
            coverage = sum(idf[t] for t in q_terms if t in tset) / idf_total
            if q_bigrams:
                c_bigrams = set(zip(toks, toks[1:]))
                bigram = len(q_bigrams & c_bigrams) / len(q_bigrams)
            else:
                bigram = 0.0
            rescored.append(ScoredChunk(item.chunk, 0.7 * coverage + 0.3 * bigram, "rerank"))
        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_k]


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly with a cross-encoder; far more accurate than
    bi-encoder similarity because the model attends across both texts. Output is passed
    through a sigmoid so MIN_RELEVANCE is a probability-like threshold."""

    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model)

    def rerank(self, query, candidates, top_k):
        if not candidates:
            return []
        logits = np.asarray(self._model.predict([(query, c.chunk.text) for c in candidates]))
        probs = 1 / (1 + np.exp(-logits))
        order = np.argsort(-probs)[:top_k]
        return [ScoredChunk(candidates[i].chunk, float(probs[i]), "rerank") for i in order]


def build_reranker(s: Settings) -> Reranker:
    if s.reranker == "cross_encoder":
        return CrossEncoderReranker(s.reranker_model)
    if s.reranker == "lexical":
        return LexicalReranker()
    return NoopReranker()


# ---------------------------------------------------------------- retriever


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder, reranker: Reranker, s: Settings):
        self.store, self.embedder, self.reranker, self.s = store, embedder, reranker, s

    def retrieve(self, query: str, top_k: int | None = None,
                 query_vec: np.ndarray | None = None) -> list[ScoredChunk]:
        top_k = top_k or self.s.top_k_final
        if query_vec is None:
            query_vec = self.embedder.embed([query])[0]
        dense = self.store.dense_search(query_vec, self.s.top_k_dense)
        sparse = self.store.sparse_search(query, self.s.top_k_sparse)
        fused = reciprocal_rank_fusion([dense, sparse], k=self.s.rrf_k)
        return self.reranker.rerank(query, fused, top_k)
