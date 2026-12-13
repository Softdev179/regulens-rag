"""Load raw documents (PDF, Markdown, plain text) into (doc_id, title, text) tuples."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".md", ".txt"}


@dataclass
class RawDocument:
    doc_id: str
    title: str
    text: str
    path: str


def _clean(text: str) -> str:
    # Re-join words hyphenated across PDF line breaks: "regu-\nlation" -> "regulation"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse trailing spaces and 3+ blank lines; keep paragraph breaks intact.
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader  # imported lazily: only needed for PDFs

    reader = PdfReader(str(path))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _title_from(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:200]
    return fallback


def load_file(path: Path) -> RawDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {path.name}")
    raw = _read_pdf(path) if suffix == ".pdf" else path.read_text(encoding="utf-8")
    text = _clean(raw)
    return RawDocument(doc_id=path.stem, title=_title_from(text, path.stem), text=text,
                       path=str(path))


def load_directory(directory: str | Path) -> list[RawDocument]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")
    files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUPPORTED)
    return [load_file(p) for p in files]
