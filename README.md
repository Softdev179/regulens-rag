# ReguLens: citation-grounded RAG for banking policy & regulation

[![CI](https://github.com/Softdev179/regulens-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Softdev179/regulens-rag/actions/workflows/ci.yml)

Bank staff spend hours searching KYC, fraud-liability, grievance and data-privacy policies
for one clause. **ReguLens** answers those questions in seconds. **Every answer cites the
exact clause it came from**, and the assistant **refuses** when the documents don't
contain the answer, because in a regulated environment a confident wrong answer is
worse than none.

```
# illustrative response shape (real values depend on your LLM and embedder)
POST /ask {"question": "How long does the bank have to shadow-credit a disputed UPI fraud?"}

{
  "answer": "The bank shall credit (shadow reverse) the disputed amount within 10 working days of the report [1].",
  "citations": [{"ref": 1, "doc_id": "digital_fraud_liability_policy",
                 "section": "6. Shadow Credit and Resolution Timelines", "score": 0.81, ...}],
  "refused": false, "cached": false, "latency_ms": 742.3
}
```

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
      A[PDF / MD / TXT] --> B[Loader + cleaning]
      B --> C[Section-aware chunker<br/>clause boundaries + overlap]
      C --> D[Embedder]
      D --> E[(Postgres<br/>pgvector HNSW + tsvector GIN)]
    end
    subgraph Query
      Q[Question] --> P[PII redaction]
      P --> SC{Semantic cache}
      SC -- hit --> R[Response]
      SC -- miss --> H1[Dense search]
      SC -- miss --> H2[BM25 / full-text search]
      H1 --> F[Reciprocal Rank Fusion]
      H2 --> F
      F --> RR[Reranker]
      RR --> G{Relevance guard}
      G -- weak context --> X[Refuse]
      G -- ok --> L[LLM with grounded prompt]
      L --> V[Citation validation]
      V --> R
    end
    E -.-> H1
    E -.-> H2
```

## What's inside

| Component | Implementation | Why |
|---|---|---|
| Chunking | Splits on clause numbers / headings, packs paragraphs, sentence-level fallback, overlap, `title > section` prefix | One chunk ≈ one rule: better precision, citations point at a real clause |
| Hybrid retrieval | Dense (cosine) + sparse (BM25 in memory, Postgres FTS in prod), fused with **RRF** | Embeddings miss exact tokens (`CKYCR`, `Rs 25,000`, clause numbers); BM25 misses paraphrases |
| Reranking | Cross-encoder (`ms-marco-MiniLM`) or a dependency-free lexical reranker | Joint query–passage scoring before generation |
| Grounding | Strict system prompt, numbered context, prompt-injection rule, refusal phrase | Answer only from sources |
| Citation validation | Strips references to blocks that don't exist | No citation ever points at nothing |
| Relevance guard | Refuse if the top rerank score is below `MIN_RELEVANCE` | Stops the LLM from "answering" from irrelevant context |
| PII redaction | PAN, Aadhaar, card (Luhn-checked), IFSC, phone, email, account no. | Customer identifiers never reach an external LLM |
| Semantic cache | Cosine ≥ 0.97 LRU cache, cleared on re-ingest | Cuts cost and latency on repeated questions |
| Storage | In-memory (numpy + BM25) or **Postgres + pgvector** (HNSW + GIN, idempotent upserts) | One database for vectors and keywords |
| Provider-agnostic | OpenAI-compatible HTTP client: OpenAI, Ollama, vLLM, LM Studio | Swap models with env vars, no vendor SDK lock-in |
| Evaluation | Retrieval ablation + end-to-end metrics (see below) | Changes are measured, not eyeballed |

## Quick start

### 1. Offline (no API key, no GPU: hashing embedder + extractive fake LLM)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python -m eval.run_eval
LLM_PROVIDER=fake uvicorn app.main:app --reload      # http://localhost:8000/docs
curl -X POST localhost:8000/ingest/directory
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How often must KYC be updated for a high risk customer?"}'
```

### 2. Real models, locally and for free, with Ollama

```bash
ollama pull llama3.1:8b && ollama pull nomic-embed-text
cp .env.example .env
# in .env: EMBED_PROVIDER=openai_compatible, EMBED_DIM=768
uvicorn app.main:app --reload
python -m eval.run_eval --llm real
```

### 3. Full stack with Docker (Postgres + pgvector + Ollama + API)

```bash
cp .env.example .env
docker compose up --build
docker compose exec ollama ollama pull llama3.1:8b
curl -X POST localhost:8000/ingest/directory
```

Upload your own PDFs with `POST /ingest/upload` (multipart, field `files`).

## Evaluation

`eval/dataset.jsonl` holds 27 answerable questions (each labelled with its gold document
and section plus the facts the answer must contain) and 3 out-of-scope questions that must
be refused.

```bash
python -m eval.run_eval --out eval/results.md            # offline baseline
python -m eval.run_eval --llm real --out eval/results.md # with your configured LLM
```

Offline baseline (hashing embedder, extractive fake LLM, 4 synthetic documents / 33 chunks):

| Configuration | Hit@5 | MRR |
|---|---|---|
| dense only | 100.0% | 0.938 |
| BM25 only | 100.0% | 0.910 |
| **hybrid (RRF)** | **100.0%** | **1.000** |
| hybrid + lexical rerank | 100.0% | 0.957 |

| End-to-end metric | Value |
|---|---|
| Fact recall (answerable) | 88.9% |
| Citation precision | 79.6% |
| Refusal accuracy (out-of-scope) | 100% |
| False refusals | 0 / 27 |

**Reading these numbers honestly:** the corpus is small, so Hit@5 saturates. MRR is the
metric that separates the configurations: fusion puts the gold clause first for every
question. The lexical reranker slightly *lowers* MRR here, which is why the cross-encoder
is the production setting. The fact-recall misses come from the extractive fake LLM
choosing the wrong sentence. They are not retrieval failures. A real LLM run belongs in
`eval/results.md`.

## Configuration

All settings live in [`app/config.py`](app/config.py) and can be overridden through env
vars. The ones you will change most: `LLM_*`, `EMBED_PROVIDER`, `EMBED_DIM`, `STORE`,
`RERANKER`, `MIN_RELEVANCE`, `TOP_K_FINAL`.

## Project layout

```
app/
  ingestion/loader.py     PDF/MD/TXT loading and cleaning
  ingestion/chunker.py    section-aware chunking
  embeddings.py           hashing | OpenAI-compatible | sentence-transformers
  store/                  in-memory and pgvector stores
  retrieval.py            RRF fusion, rerankers, HybridRetriever
  generation.py           grounded prompt, citation validation, refusal
  pii.py                  PII redaction for Indian banking identifiers
  cache.py                semantic LRU cache
  pipeline.py             orchestration
  main.py                 FastAPI app
eval/                     dataset + harness
data/sample_docs/         synthetic policies of a fictional bank
tests/                    unit, API and Postgres integration tests
```

## Roadmap

- [ ] Run the eval with Llama 3.1 8B and GPT-4o-mini, and commit the comparison
- [ ] LLM-as-judge faithfulness score per answer
- [ ] Larger corpus: public regulatory circulars (PDF), and a 100+ question eval set
- [ ] Streaming responses (SSE)
- [ ] OpenTelemetry tracing of retrieval and LLM spans, plus cost per request
- [ ] Java client / Spring Boot gateway in front of the service

## Disclaimer

The sample documents describe a **fictional** bank and are written for demonstration only.
They are not real regulations or legal advice.

## License

MIT
