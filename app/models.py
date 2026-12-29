"""Core data types shared across ingestion, retrieval and generation."""
from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field


@dataclass
class Chunk:
    """A retrievable piece of a source document."""

    id: str  # stable id: "<doc_id>::<index>"
    doc_id: str
    text: str
    title: str = ""
    section: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str = ""  # "dense", "sparse", "hybrid", "rerank"


# ---------- API schemas ----------


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Citation(BaseModel):
    ref: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    snippet: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool = False
    cached: bool = False
    latency_ms: float
    # Which model wrote the answer: the configured LLM, the offline fallback, or none (refused).
    answered_by: str = "llm"
    usage: dict = Field(default_factory=dict)


class IngestResponse(BaseModel):
    documents: int
    chunks: int


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    chunks: int
