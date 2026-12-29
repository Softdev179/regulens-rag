"""End-to-end RAG pipeline: ingest -> retrieve -> guard -> generate -> cite."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from app.cache import SemanticCache
from app.config import Settings
from app.embeddings import Embedder, build_embedder
from app.generation import REFUSAL, SYSTEM_PROMPT, build_user_prompt, extract_citations, is_refusal
from app.ingestion.chunker import chunk_document
from app.ingestion.loader import RawDocument, load_directory
from app.llm import LLM, FakeLLM, build_llm
from app.models import AskResponse, Citation
from app.pii import redact
from app.retrieval import HybridRetriever, Reranker, build_reranker
from app.store import build_store
from app.store.base import VectorStore

log = logging.getLogger("regulens")


class RagPipeline:
    def __init__(self, settings: Settings, *, embedder: Embedder | None = None,
                 store: VectorStore | None = None, reranker: Reranker | None = None,
                 llm: LLM | None = None):
        self.s = settings
        self.embedder = embedder or build_embedder(settings)
        self.store = store or build_store(settings, self.embedder.dim)
        self.retriever = HybridRetriever(self.store, self.embedder,
                                         reranker or build_reranker(settings), settings)
        self.llm = llm or build_llm(settings)
        self.cache = SemanticCache(settings.semantic_cache_threshold) if settings.semantic_cache else None
        self.fallback_llm = FakeLLM() if settings.llm_fallback_offline else None
        self.documents: dict[str, dict] = {}  # doc_id -> {"title", "chunk_ids"}, for the UI

    # ------------------------------------------------------------------ ingest
    def ingest_documents(self, docs: list[RawDocument]) -> int:
        chunks = [c for d in docs for c in chunk_document(d, self.s.chunk_size, self.s.chunk_overlap)]
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.add(chunks, vectors)
        for c in chunks:
            # A set, because re-ingesting a document upserts its chunks rather than adding more.
            info = self.documents.setdefault(c.doc_id, {"title": c.title or c.doc_id, "chunk_ids": set()})
            info["chunk_ids"].add(c.id)
        if self.cache:
            self.cache.clear()  # corpus changed: cached answers may now be wrong
        log.info("ingested %d docs -> %d chunks", len(docs), len(chunks))
        return len(chunks)

    def ingest_directory(self, path: str | Path) -> tuple[int, int]:
        docs = load_directory(path)
        return len(docs), self.ingest_documents(docs)

    # --------------------------------------------------------------------- ask
    def ask(self, question: str, top_k: int | None = None) -> AskResponse:
        start = time.perf_counter()
        pii_counts: dict[str, int] = {}
        if self.s.redact_pii:
            question, pii_counts = redact(question)

        qvec = self.embedder.embed([question])[0]
        if self.cache and (hit := self.cache.get(qvec)) is not None:
            return hit.model_copy(update={"cached": True,
                                          "latency_ms": _ms(start)})

        contexts = self.retriever.retrieve(question, top_k, query_vec=qvec)

        # Guardrail: don't let the LLM "answer" from irrelevant context.
        if not contexts or contexts[0].score < self.s.min_relevance:
            return AskResponse(answer=REFUSAL, citations=[], refused=True, answered_by="guardrail",
                               latency_ms=_ms(start),
                               usage={"pii_redacted": pii_counts,
                                      "top_score": round(contexts[0].score, 4) if contexts else None})

        prompt = build_user_prompt(question, contexts)
        answered_by = "offline" if isinstance(self.llm, FakeLLM) else "llm"
        try:
            result = self.llm.complete(SYSTEM_PROMPT, prompt)
        except Exception as e:  # rate limit, outage, bad key: degrade instead of failing
            if self.fallback_llm is None:
                raise
            log.warning("LLM call failed (%s); answering with the offline fallback", type(e).__name__)
            result = self.fallback_llm.complete(SYSTEM_PROMPT, prompt)
            answered_by = "offline-fallback"
        answer, refs = extract_citations(result.text, len(contexts))
        refused = is_refusal(answer)

        citations = [
            Citation(ref=r, chunk_id=contexts[r - 1].chunk.id, doc_id=contexts[r - 1].chunk.doc_id,
                     title=contexts[r - 1].chunk.title, section=contexts[r - 1].chunk.section,
                     snippet=contexts[r - 1].chunk.text[:300], score=round(contexts[r - 1].score, 4))
            for r in refs
        ]
        response = AskResponse(answer=answer, citations=[] if refused else citations,
                               refused=refused, latency_ms=_ms(start), answered_by=answered_by,
                               usage={**result.usage, "pii_redacted": pii_counts,
                                      "retrieved": [c.chunk.id for c in contexts],
                                      "retrieved_scores": [round(c.score, 4) for c in contexts],
                                      "top_score": round(contexts[0].score, 4),
                                      "min_relevance": self.s.min_relevance})
        # Don't cache fallback answers: once the LLM is back, the question deserves a real answer.
        if self.cache and not refused and answered_by != "offline-fallback":
            self.cache.put(question, qvec, response)
        return response


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
