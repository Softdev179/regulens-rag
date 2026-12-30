"""API tests for the deployed demo: startup ingest, CORS, path guard, LLM fallback, rate limits."""
import os

os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ["AUTO_INGEST_DIR"] = "data/sample_docs"

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from app.llm import LLMResult  # noqa: E402
from app.ratelimit import RateLimiter  # noqa: E402

QUESTION = "Within how many days must a customer report unauthorised digital transactions?"


@pytest.fixture(scope="module")
def client():
    main.get_settings.cache_clear()
    with TestClient(main.app) as c:
        yield c


def test_startup_ingests_sample_docs(client):
    assert client.get("/health").json()["chunks"] > 0
    docs = client.get("/documents").json()
    assert len(docs) == 4 and all(d["chunks"] > 0 for d in docs)


def test_reingest_does_not_double_count(client):
    before = {d["doc_id"]: d["chunks"] for d in client.get("/documents").json()}
    assert client.post("/ingest/directory", params={"path": "data/sample_docs"}).status_code == 200
    after = {d["doc_id"]: d["chunks"] for d in client.get("/documents").json()}
    assert before == after


@pytest.mark.parametrize("path", ["/etc", "../", "data/../app"])
def test_ingest_directory_rejects_paths_outside_data(client, path):
    assert client.post("/ingest/directory", params={"path": path}).status_code == 400


def test_cors_preflight_allows_browser_origin(client):
    r = client.options("/ask", headers={"Origin": "https://example.onrender.com",
                                        "Access-Control-Request-Method": "POST"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] in ("*", "https://example.onrender.com")


def test_info_reports_offline_model(client):
    assert client.get("/info").json()["llm"] == "offline extractive model"


def test_ask_answers_with_citations(client):
    body = client.post("/ask", json={"question": QUESTION}).json()
    assert not body["refused"] and body["citations"]
    assert body["answered_by"] == "offline"


def test_llm_failure_falls_back_to_offline_model(client):
    class Broken:
        def complete(self, system, user) -> LLMResult:
            raise RuntimeError("429 from provider")

    pipe = main.pipeline
    real, pipe.llm = pipe.llm, Broken()
    pipe.cache and pipe.cache.clear()
    try:
        body = client.post("/ask", json={"question": QUESTION + " (fallback)"}).json()
    finally:
        pipe.llm = real
    assert body["answered_by"] == "offline-fallback" and body["citations"]


def test_ask_is_rate_limited_per_client(client):
    real, main.limiter = main.limiter, RateLimiter(2)
    try:
        h = {"X-Forwarded-For": "203.0.113.9"}
        codes = [client.post("/ask", json={"question": QUESTION}, headers=h).status_code for _ in range(3)]
        other = client.post("/ask", json={"question": QUESTION}, headers={"X-Forwarded-For": "198.51.100.1"})
    finally:
        main.limiter = real
    assert codes == [200, 200, 429]
    assert other.status_code == 200  # limits are per client, not global


def test_rate_limiter_window_slides():
    now = [0.0]
    rl = RateLimiter(1, window_s=60, clock=lambda: now[0])
    rl.check("a")
    with pytest.raises(HTTPException) as e:
        rl.check("a")
    assert e.value.status_code == 429 and e.value.headers["Retry-After"] == "60"
    now[0] = 60.0
    rl.check("a")  # first hit has left the window


def test_disabled_limiter_never_blocks():
    rl = RateLimiter(0)
    for _ in range(100):
        rl.check("a")


def test_global_limit_applies_across_clients(client):
    real, main.global_limiter = main.global_limiter, RateLimiter(1)
    try:
        a = client.post("/ask", json={"question": QUESTION}, headers={"X-Forwarded-For": "192.0.2.1"})
        b = client.post("/ask", json={"question": QUESTION}, headers={"X-Forwarded-For": "192.0.2.2"})
    finally:
        main.global_limiter = real
    assert (a.status_code, b.status_code) == (200, 429)


def test_root_describes_the_service(client):
    body = client.get("/").json()
    assert body["service"] == "ReguLens RAG API" and body["try_it"].endswith("#regulens")
