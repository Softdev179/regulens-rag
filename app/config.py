"""Application settings, loaded from environment variables or a .env file.

Every setting can be overridden with an env var of the same name in upper case,
e.g. ``LLM_BASE_URL=http://localhost:11434/v1``.
"""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM (any OpenAI-compatible endpoint: OpenAI, Azure OpenAI proxy, Ollama, vLLM) ---
    llm_provider: Literal["openai_compatible", "fake"] = "openai_compatible"
    llm_base_url: str = "http://localhost:11434/v1"  # Ollama default
    llm_api_key: str = "ollama"
    llm_model: str = "llama3.1:8b"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3
    # If the LLM call fails (rate limit, outage, bad key) answer with the offline extractive
    # model instead of returning a 500. The response says which one answered.
    llm_fallback_offline: bool = True

    # --- Embeddings ---
    # "openai_compatible": call /embeddings on the endpoint above (or EMBED_BASE_URL)
    # "sentence_transformers": run a local model (pip install .[local-models])
    # "hashing": dependency-free deterministic embedder, used for tests / offline demos
    embed_provider: Literal["openai_compatible", "sentence_transformers", "hashing"] = "hashing"
    embed_base_url: str | None = None
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 384

    # --- Vector store ---
    store: Literal["memory", "pgvector"] = "memory"
    database_url: str = "postgresql://regulens:regulens@localhost:5432/regulens"

    # --- Retrieval ---
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120
    top_k_dense: int = 20
    top_k_sparse: int = 20
    rrf_k: int = 60
    top_k_final: int = 5
    reranker: Literal["none", "cross_encoder", "lexical"] = "lexical"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Below this reranker score we refuse instead of answering from weak context.
    min_relevance: float = 0.15

    # --- Safety & cost ---
    redact_pii: bool = True
    semantic_cache: bool = True
    semantic_cache_threshold: float = 0.97

    # --- Deployment / public demo ---
    cors_origins: str = "*"  # comma-separated list of allowed browser origins
    auto_ingest_dir: str | None = None  # e.g. data/sample_docs: ingest at startup
    max_store_chunks: int = 5000  # uploads are refused past this (protects a small instance)
    max_upload_mb: int = 20
    rate_limit_per_minute: int = 0  # per client IP for /ask and uploads; 0 = off
    # Cap across all clients. X-Forwarded-For can be spoofed, so the per-IP limit is
    # best-effort; this one is what actually protects the free LLM quota.
    rate_limit_global_per_minute: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
