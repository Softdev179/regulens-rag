"""Integration test for the Postgres store. Skipped unless TEST_DATABASE_URL is set, e.g.
TEST_DATABASE_URL=postgresql://regulens:regulens@localhost:5432/regulens pytest"""
import os
from pathlib import Path

import pytest

DSN = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def test_pgvector_hybrid_pipeline():
    from app.config import Settings
    from app.pipeline import RagPipeline
    from app.store.pgvector_store import PgVectorStore

    s = Settings(llm_provider="fake", store="pgvector", database_url=DSN, semantic_cache=False)
    store = PgVectorStore(DSN, s.embed_dim)
    store.clear()
    pipe = RagPipeline(s, store=store)
    _, n = pipe.ingest_directory(DOCS)
    assert store.count() == n

    # idempotent re-ingest (upsert, no duplicates)
    pipe.ingest_directory(DOCS)
    assert store.count() == n

    assert store.sparse_search("CKYCR upload", 3)[0].chunk.doc_id == "kyc_policy"
    r = pipe.ask("Within how many hours must a data breach be reported to the CISO?")
    assert "2 hours" in r.answer and r.citations[0].doc_id == "data_privacy_policy"
