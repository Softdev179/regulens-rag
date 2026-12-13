"""FastAPI service.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from app.config import get_settings
from app.ingestion.loader import SUPPORTED, load_file
from app.models import AskRequest, AskResponse, IngestResponse
from app.pipeline import RagPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
pipeline: RagPipeline | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global pipeline
    pipeline = RagPipeline(get_settings())
    yield


app = FastAPI(title="ReguLens RAG", version="0.1.0", lifespan=lifespan)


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


@app.post("/ingest/directory", response_model=IngestResponse)
def ingest_directory(path: str = "data/sample_docs") -> IngestResponse:
    try:
        docs, chunks = _pipe().ingest_directory(path)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return IngestResponse(documents=docs, chunks=chunks)


@app.post("/ingest/upload", response_model=IngestResponse)
def ingest_upload(files: list[UploadFile]) -> IngestResponse:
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
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    return _pipe().ask(req.question, req.top_k)
