"""Section-aware chunking.

Regulatory documents are organised by numbered clauses ("4.2 Re-KYC frequency") or
Markdown headings; handbooks and FAQs by question headings ("What is the GIL?").
Splitting on those boundaries first keeps each chunk about one rule, which improves
both retrieval precision and citation quality compared with fixed-size windows that cut
clauses in half.

Algorithm:
1. Split the document into sections at headings / numbered clause lines.
2. Inside a section, pack whole paragraphs into chunks of at most ``chunk_size`` chars.
3. A paragraph longer than ``chunk_size`` is split on sentence boundaries, then hard-cut
   as a last resort.
4. Consecutive chunks of the same section share ``overlap`` chars of trailing context
   so that a rule spanning a boundary is still retrievable from either side.
5. Every chunk is prefixed with "<title> > <section>" so the embedding knows its context
   (a cheap form of "contextual retrieval").
"""
from __future__ import annotations

import re

from app.ingestion.loader import RawDocument
from app.models import Chunk

# "# Heading", "## Heading", "4.", "4.2", "4.2.1 Title", "Section 7", "Annexure II",
# "02 / Collections and complexity" (handbook style), and FAQ-style question headings.
HEADING_RE = re.compile(
    r"^(#{1,6}\s+.+"
    r"|[1-9]\d*(\.\d+){0,3}\.?\s+[A-Z][^.!?]{0,75}"      # numbered clause title, not a sentence
    r"|\d{1,2}\s+/\s+[A-Z].{0,80}"                          # "02 / Collections and complexity"
    r"|[A-Z][^=(){}\[\]<>]{8,110}\?"                        # "List versus tuple versus set?"
    r"|(Explain|Describe|Compare|Implement|Predict output:)\s[^=(){}\[\]<>]{3,100}\.?"  # "Explain X."
    r"|[A-Z][\w ,'-]{2,60}\s\|\s[A-Z][\w ,'/-]{2,60}"          # "Two sum | Hash map"
    r"|(Section|SECTION|Annex(ure)?|ANNEX(URE)?)\s+[\w\-]+.*)$"
)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return [(section_heading, section_body)]. Text before the first heading gets ''."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and len(stripped) < 140 and HEADING_RE.match(stripped):
            sections.append((stripped.lstrip("#").strip(), []))
        else:
            sections[-1][1].append(line)
    out = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if body or heading:
            out.append((heading, body))
    return out


def _split_long(paragraph: str, size: int) -> list[str]:
    if len(paragraph) <= size:
        return [paragraph]
    pieces, current = [], ""
    for sentence in SENTENCE_RE.split(paragraph):
        if len(sentence) > size:  # pathological: no sentence breaks at all
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(sentence[i:i + size] for i in range(0, len(sentence), size))
            continue
        if current and len(current) + 1 + len(sentence) > size:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, n: int) -> str:
    """Last ~n chars of text, starting at a word boundary."""
    if n <= 0 or len(text) <= n:
        return text if n > 0 else ""
    cut = text[-n:]
    space = cut.find(" ")
    return cut[space + 1:] if space != -1 else cut


def chunk_document(doc: RawDocument, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    for section, body in split_sections(doc.text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        units = [u for p in paragraphs for u in _split_long(p, chunk_size - overlap)]
        if not units and section:
            units = [section]
        current = ""
        section_chunks: list[str] = []
        for unit in units:
            if current and len(current) + 2 + len(unit) > chunk_size:
                section_chunks.append(current)
                current = (_tail(current, overlap) + "\n\n" + unit).strip()
            else:
                current = f"{current}\n\n{unit}".strip()
        if current:
            section_chunks.append(current)

        for body_text in section_chunks:
            header = " > ".join(x for x in (doc.title, section) if x)
            idx = len(chunks)
            chunks.append(Chunk(
                id=f"{doc.doc_id}::{idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                section=section,
                text=f"[{header}]\n{body_text}" if header else body_text,
                metadata={"path": doc.path, "chunk_index": idx},
            ))
    return chunks
