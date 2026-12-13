from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.pipeline import RagPipeline

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


@pytest.fixture(scope="module")
def pipe():
    p = RagPipeline(Settings(llm_provider="fake", store="memory", embed_provider="hashing"))
    p.ingest_directory(DOCS)
    return p


def test_answers_with_valid_citation(pipe):
    r = pipe.ask("How often must KYC be updated for a high risk customer?")
    assert not r.refused
    assert "2 years" in r.answer
    assert r.citations and r.citations[0].doc_id == "kyc_policy"


def test_refuses_out_of_scope_question(pipe):
    r = pipe.ask("Who won the cricket world cup in 2011?")
    assert r.refused and r.citations == []


def test_pii_is_redacted_before_retrieval(pipe):
    r = pipe.ask("My PAN is ABCDE1234F, how long are CCTV recordings kept?")
    assert r.usage["pii_redacted"] == {"PAN": 1}


def test_semantic_cache_returns_cached_answer(pipe):
    q = "How long is CCTV footage from ATMs retained?"
    first = pipe.ask(q)
    second = pipe.ask(q)
    assert not first.cached and second.cached and second.answer == first.answer


def test_api_end_to_end(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("STORE", "memory")
    from app import config, main

    config.get_settings.cache_clear()
    with TestClient(main.app) as client:
        assert client.post("/ingest/directory", params={"path": str(DOCS)}).json()["chunks"] > 0
        body = client.post("/ask", json={"question": "What encryption is used for restricted data at rest?"}).json()
        assert "AES-256" in body["answer"]
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/ask", json={"question": "x"}).status_code == 422
