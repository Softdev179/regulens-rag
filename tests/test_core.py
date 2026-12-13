import numpy as np
import pytest

from app.cache import SemanticCache
from app.embeddings import HashingEmbedder
from app.generation import extract_citations, is_refusal
from app.ingestion.chunker import chunk_document, split_sections
from app.ingestion.loader import RawDocument
from app.models import Chunk, ScoredChunk
from app.pii import redact
from app.retrieval import LexicalReranker, reciprocal_rank_fusion

DOC = RawDocument(
    doc_id="d1", title="Test Policy", path="x",
    text="# Test Policy\n\nIntro text.\n\n## 1. Scope\n\nApplies to all accounts.\n\n"
         "## 2. Re-KYC\n\nHigh risk: every 2 years.\n\nLow risk: every 10 years.",
)


# ---------------------------------------------------------------- chunking
def test_split_sections_detects_headings():
    names = [s for s, _ in split_sections(DOC.text)]
    assert "1. Scope" in names and "2. Re-KYC" in names


def test_chunks_carry_section_and_context_header():
    chunks = chunk_document(DOC, chunk_size=200, overlap=20)
    rekyc = [c for c in chunks if c.section == "2. Re-KYC"]
    assert len(rekyc) == 1
    assert rekyc[0].text.startswith("[Test Policy > 2. Re-KYC]")
    assert "10 years" in rekyc[0].text


def test_long_section_is_split_with_overlap_and_size_limit():
    long_text = "## 1. Big\n\n" + " ".join(f"Sentence number {i} is here." for i in range(200))
    doc = RawDocument(doc_id="d2", title="T", text=long_text, path="x")
    chunks = chunk_document(doc, chunk_size=300, overlap=50)
    assert len(chunks) > 5
    header_len = len("[T > 1. Big]\n")
    assert all(len(c.text) - header_len <= 300 for c in chunks)
    # overlap: the end of chunk i appears at the start of chunk i+1
    tail = chunks[0].text[-30:]
    assert tail.split()[-1] in chunks[1].text


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_document(DOC, chunk_size=100, overlap=100)


# ---------------------------------------------------------------- PII
@pytest.mark.parametrize("text,label", [
    ("my PAN is ABCDE1234F", "PAN"),
    ("aadhaar 2345 6789 0123", "AADHAAR"),
    ("call me on +91 9876543210", "PHONE"),
    ("card 4111 1111 1111 1111 was charged", "CARD"),  # valid Luhn test number
    ("mail a.b@example.com", "EMAIL"),
    ("account 123456789012345", "ACCOUNT"),
])
def test_redacts_pii(text, label):
    out, counts = redact(text)
    assert f"<{label}>" in out and counts[label] == 1


def test_redaction_keeps_ordinary_numbers():
    out, counts = redact("Report within 3 working days or pay Rs 10,000")
    assert out == "Report within 3 working days or pay Rs 10,000" and counts == {}


# ---------------------------------------------------------------- retrieval
def _sc(i: str, score=1.0, text="x"):
    return ScoredChunk(Chunk(id=i, doc_id="d", text=text), score)


def test_rrf_rewards_agreement_between_retrievers():
    dense = [_sc("a"), _sc("b"), _sc("c")]
    sparse = [_sc("c"), _sc("b"), _sc("d")]
    fused = [x.chunk.id for x in reciprocal_rank_fusion([dense, sparse], k=60)]
    assert fused[0] in {"b", "c"}  # found by both lists
    assert set(fused) == {"a", "b", "c", "d"}


def test_lexical_reranker_prefers_specific_match():
    cands = [_sc("generic", text="bank customer account policy"),
             _sc("specific", text="CVV must never be stored after authorisation")]
    out = LexicalReranker().rerank("Can the CVV be stored?", cands, 2)
    assert out[0].chunk.id == "specific" and 0 <= out[0].score <= 1


def test_hashing_embedder_is_normalised_and_similarity_makes_sense():
    e = HashingEmbedder(256)
    v = e.embed(["re-KYC for high risk customers", "high risk customer KYC update",
                 "CCTV retention at ATMs"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2]


# ---------------------------------------------------------------- generation
def test_extract_citations_drops_hallucinated_refs():
    answer, refs = extract_citations("Every 2 years [1]. Also [7] and [2][1].", n_contexts=3)
    assert refs == [1, 2] and "[7]" not in answer


def test_refusal_detection():
    assert is_refusal("I could not find this in the provided documents.")
    assert not is_refusal("Every 2 years [1].")


# ---------------------------------------------------------------- cache
def test_semantic_cache_hit_and_lru_eviction():
    c = SemanticCache(threshold=0.99, max_entries=2)
    a, b, d = np.eye(3, dtype=np.float32)
    c.put("a", a, "A")
    c.put("b", b, "B")
    assert c.get(a) == "A"
    c.put("d", d, "D")  # evicts b (least recently used)
    assert c.get(b) is None and c.get(d) == "D"
