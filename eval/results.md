# ReguLens evaluation results

Corpus: 4 documents, 33 chunks. Dataset: 27 answerable + 3 unanswerable questions. Embedder: `hashing`, LLM: `fake`, k = 5.

## Retrieval ablation

| Configuration | Hit@5 | MRR |
|---|---|---|
| dense only | 100.0% | 0.938 |
| BM25 only | 100.0% | 0.910 |
| hybrid (RRF) | 100.0% | 1.000 |
| hybrid + rerank | 100.0% | 0.957 |

## End to end

| Metric | Value |
|---|---|
| Fact recall (answerable) | 96.3% |
| Citation precision | 82.0% |
| Refusal accuracy (unanswerable) | 100.0% |
| False refusals | 0 / 27 |
| Latency p50 / p95 | 1.6 ms / 2.0 ms |

## Failures

| id | issue | detail |
|---|---|---|
| q05 | missing ['three'] | Any complaint that the bank proposes to reject fully or partly must be reviewed by the Internal Ombudsman before the fin |
