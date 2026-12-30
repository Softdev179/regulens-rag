"""FastAPI service.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.ingestion.loader import SUPPORTED, load_file
from app.models import AskRequest, AskResponse, DocumentInfo, IngestResponse
from app.pipeline import RagPipeline
from app.ratelimit import RateLimiter, client_ip

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

log = logging.getLogger("regulens")
settings = get_settings()
DATA_ROOT = Path("data")
MAX_UPLOAD_BYTES = settings.max_upload_mb * 1024 * 1024
limiter = RateLimiter(settings.rate_limit_per_minute)
global_limiter = RateLimiter(settings.rate_limit_global_per_minute)
pipeline: RagPipeline | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global pipeline
    pipeline = RagPipeline(get_settings())
    if settings.auto_ingest_dir:
        docs, chunks = pipeline.ingest_directory(settings.auto_ingest_dir)
        log.info("auto-ingested %s: %d docs, %d chunks", settings.auto_ingest_dir, docs, chunks)
    yield


app = FastAPI(title="ReguLens RAG", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def rate_limited(request: Request) -> None:
    limiter.check(client_ip(request))
    global_limiter.check("*")


def _pipe() -> RagPipeline:
    if pipeline is None:
        raise HTTPException(503, "pipeline not initialised")
    return pipeline


@app.get("/health")
def health() -> dict:
    p = _pipe()
    cache = p.cache
    return {"status": "ok", "chunks": p.store.count(),
            "cache": {"hits": cache.hits, "misses": cache.misses} if cache else None}


@app.get("/")
def root() -> dict:
    """What a person sees when they open the service's bare URL."""
    demo = os.getenv("DEMO_URL", "https://ai-portfolio-spx6.onrender.com")
    return {"service": "ReguLens RAG API",
            "what": "Answers questions about bank policy documents with citations: hybrid vector and "
                    "keyword search, reranking, a relevance guard, PII masking and citation checks.",
            "try_it": f"{demo}/#regulens", "api_docs": "/docs",
            "source": "https://github.com/Softdev179/regulens-rag"}


@app.get("/info")
def info() -> dict:
    """What the UI shows in its header: which model answers and the active guardrails."""
    s = get_settings()
    return {"llm": "offline extractive model" if s.llm_provider == "fake" else s.llm_model,
            "llm_fallback_offline": s.llm_fallback_offline, "embeddings": s.embed_provider,
            "store": s.store, "reranker": s.reranker, "min_relevance": s.min_relevance,
            "redact_pii": s.redact_pii, "max_upload_mb": s.max_upload_mb,
            "supported_types": sorted(SUPPORTED)}


@app.get("/documents", response_model=list[DocumentInfo])
def documents() -> list[DocumentInfo]:
    return [DocumentInfo(doc_id=k, title=v["title"], chunks=len(v["chunk_ids"]))
            for k, v in _pipe().documents.items()]


@app.post("/ingest/directory", response_model=IngestResponse)
def ingest_directory(path: str = "data/sample_docs") -> IngestResponse:
    # Only folders under ./data: on a public server an arbitrary path would let a caller
    # index (and then read back through /ask) any file the process can see.
    root = DATA_ROOT.resolve()
    target = (root.parent / path).resolve()
    if target != root and root not in target.parents:
        raise HTTPException(400, "path must be inside the data/ folder")
    try:
        docs, chunks = _pipe().ingest_directory(path)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return IngestResponse(documents=docs, chunks=chunks)


@app.post("/ingest/upload", response_model=IngestResponse, dependencies=[Depends(rate_limited)])
def ingest_upload(files: list[UploadFile]) -> IngestResponse:
    if _pipe().store.count() >= settings.max_store_chunks:
        raise HTTPException(507, "the demo index is full; it resets when the service restarts")
    docs = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            name = Path(f.filename or "upload").name  # strip any client-supplied path
            if Path(name).suffix.lower() not in SUPPORTED:
                raise HTTPException(415, f"unsupported file type: {name}")
            dest = Path(tmp) / name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            if dest.stat().st_size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{name} exceeds {MAX_UPLOAD_BYTES // 2**20} MB")
            docs.append(load_file(dest))
        chunks = _pipe().ingest_documents(docs)
    return IngestResponse(documents=len(docs), chunks=chunks)


# Plain `def` (not async): the pipeline does blocking I/O, so FastAPI runs it in a thread
# pool instead of blocking the event loop.
@app.post("/ask", response_model=AskResponse, dependencies=[Depends(rate_limited)])
def ask(req: AskRequest) -> AskResponse:
    return _pipe().ask(req.question, req.top_k)
