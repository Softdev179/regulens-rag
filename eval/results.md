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
| Fact recall (answerable) | 88.9% |
| Citation precision | 79.6% |
| Refusal accuracy (unanswerable) | 100.0% |
| False refusals | 0 / 27 |
| Latency p50 / p95 | 0.9 ms / 1.3 ms |

## Failures

| id | issue | detail |
|---|---|---|
| q04 | missing ['partial freeze'] | If a customer does not complete re-KYC by the due date, the bank shall send at least three reminders, one of which must  |
| q05 | missing ['three'] | Any complaint that the bank proposes to reject fully or partly must be reviewed by the Internal Ombudsman before the fin |
| q19 | missing ['Rs 100 per day'] | Where a failed ATM transaction debits the customer's account but cash is not dispensed, the amount must be reversed with |
