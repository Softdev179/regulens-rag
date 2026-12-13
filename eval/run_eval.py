"""Evaluation harness for ReguLens.

Measures each stage separately, so a regression can be traced to retrieval or generation:

Retrieval (per configuration: dense / sparse / hybrid / hybrid+rerank)
  * Hit@k  - share of answerable questions with a chunk from the gold section in the top k
  * MRR    - mean reciprocal rank of the first gold chunk (rewards ranking it first)

End to end (final configuration)
  * Fact recall        - share of answerable questions whose answer contains every gold fact
  * Citation precision - share of citations pointing at the gold document
  * Refusal accuracy   - share of unanswerable questions correctly refused
  * False refusals     - answerable questions wrongly refused
  * p50 / p95 latency

Usage
  python -m eval.run_eval                      # offline: hashing embedder + FakeLLM
  python -m eval.run_eval --llm real           # use the LLM configured in .env
  python -m eval.run_eval --out eval/results.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.embeddings import build_embedder
from app.models import ScoredChunk
from app.pipeline import RagPipeline
from app.retrieval import LexicalReranker, NoopReranker, reciprocal_rank_fusion
from app.store.memory_store import InMemoryStore

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Item:
    id: str
    question: str
    doc: str | None
    section: str | None
    facts: list[str]

    @property
    def answerable(self) -> bool:
        return self.doc is not None


def load_dataset(path: Path) -> list[Item]:
    with path.open(encoding="utf-8") as f:
        return [Item(**json.loads(line)) for line in f if line.strip()]


def is_gold(sc: ScoredChunk, item: Item) -> bool:
    return sc.chunk.doc_id == item.doc and sc.chunk.section.startswith(item.section or "")


def retrieval_metrics(results: list[list[ScoredChunk]], items: list[Item], k: int) -> dict:
    hits, rr = 0, 0.0
    for res, item in zip(results, items):
        rank = next((i for i, sc in enumerate(res[:k], 1) if is_gold(sc, item)), None)
        if rank:
            hits += 1
            rr += 1 / rank
    n = len(items)
    return {"hit@k": hits / n, "mrr": rr / n}


def run(args) -> str:
    settings = Settings(llm_provider="fake" if args.llm == "fake" else "openai_compatible",
                        store="memory", semantic_cache=False)
    embedder = build_embedder(settings)
    store = InMemoryStore()
    pipe = RagPipeline(settings, embedder=embedder, store=store)
    n_docs, n_chunks = pipe.ingest_directory(ROOT / "data" / "sample_docs")

    items = load_dataset(Path(args.dataset))
    answerable = [i for i in items if i.answerable]
    k = settings.top_k_final

    # ---------------- retrieval ablation
    qvecs = embedder.embed([i.question for i in answerable])
    configs: dict[str, list[list[ScoredChunk]]] = {"dense only": [], "BM25 only": [],
                                                   "hybrid (RRF)": [], "hybrid + rerank": []}
    for item, qv in zip(answerable, qvecs):
        dense = store.dense_search(qv, settings.top_k_dense)
        sparse = store.sparse_search(item.question, settings.top_k_sparse)
        fused = reciprocal_rank_fusion([dense, sparse], settings.rrf_k)
        configs["dense only"].append(dense)
        configs["BM25 only"].append(sparse)
        configs["hybrid (RRF)"].append(NoopReranker().rerank(item.question, fused, k))
        configs["hybrid + rerank"].append(LexicalReranker().rerank(item.question, fused, k))

    # ---------------- end to end
    fact_ok = cite_total = cite_good = refusal_ok = false_refusal = 0
    latencies, failures = [], []
    for item in items:
        resp = pipe.ask(item.question)
        latencies.append(resp.latency_ms)
        if not item.answerable:
            refusal_ok += resp.refused
            if not resp.refused:
                failures.append((item.id, "should refuse", resp.answer[:120]))
            continue
        if resp.refused:
            false_refusal += 1
            failures.append((item.id, "false refusal", item.question))
            continue
        if all(f.lower() in resp.answer.lower() for f in item.facts):
            fact_ok += 1
        else:
            failures.append((item.id, f"missing {item.facts}", resp.answer[:120]))
        cite_total += len(resp.citations)
        cite_good += sum(c.doc_id == item.doc for c in resp.citations)

    n_ans, n_unans = len(answerable), len(items) - len(answerable)
    lat = sorted(latencies)
    p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]

    lines = [
        "# ReguLens evaluation results", "",
        f"Corpus: {n_docs} documents, {n_chunks} chunks. Dataset: {n_ans} answerable + "
        f"{n_unans} unanswerable questions. Embedder: `{settings.embed_provider}`, "
        f"LLM: `{args.llm}`, k = {k}.", "",
        "## Retrieval ablation", "",
        "| Configuration | Hit@5 | MRR |", "|---|---|---|",
    ]
    for name, res in configs.items():
        m = retrieval_metrics(res, answerable, k)
        lines.append(f"| {name} | {m['hit@k']:.1%} | {m['mrr']:.3f} |")
    lines += [
        "", "## End to end", "",
        "| Metric | Value |", "|---|---|",
        f"| Fact recall (answerable) | {fact_ok / n_ans:.1%} |",
        f"| Citation precision | {(cite_good / cite_total if cite_total else 0):.1%} |",
        f"| Refusal accuracy (unanswerable) | {(refusal_ok / n_unans if n_unans else 0):.1%} |",
        f"| False refusals | {false_refusal} / {n_ans} |",
        f"| Latency p50 / p95 | {statistics.median(latencies):.1f} ms / {p95:.1f} ms |",
    ]
    if failures:
        lines += ["", "## Failures", "", "| id | issue | detail |", "|---|---|---|"]
        lines += [f"| {i} | {issue} | {detail.replace('|', '/')} |" for i, issue, detail in failures]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(ROOT / "eval" / "dataset.jsonl"))
    p.add_argument("--llm", choices=["fake", "real"], default="fake")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    report = run(args)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    sys.stdout.write(report)


if __name__ == "__main__":
    main()
