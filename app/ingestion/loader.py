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


def _edge_key(line: str) -> str:
    """Page-independent form of a header/footer line: digits collapsed, so "Handbook 4" and
    "Handbook 5" (or "Page 3 of 28") compare equal."""
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_running_lines(pages: list[str], edge: int = 2, min_share: float = 0.5) -> list[str]:
    """Remove running headers, footers and page numbers.

    Only the first and last ``edge`` lines of each page are candidates, so body text that
    happens to repeat is never touched. A candidate is removed when its digit-collapsed form
    appears at an edge on at least ``min_share`` of the pages (needs 3+ pages to judge).
    Without this, a header like "PYTHON / INTERVIEW HANDBOOK 4" lands inside chunks, becomes
    the document title, and shows up in answers.
    """
    if len(pages) < 3:
        return pages
    split = [p.splitlines() for p in pages]

    def edge_positions(lines: list[str]) -> list[int]:
        content = [i for i, ln in enumerate(lines) if ln.strip()]
        # On a short page the "edges" would be the whole page: then only the very first and
        # last lines are candidates, so body text is never mistaken for a header.
        k = edge if len(content) > 2 * edge else 1
        return sorted(set(content[:k] + content[-k:]))

    seen: dict[str, int] = {}
    for lines in split:
        for key in {_edge_key(lines[i]) for i in edge_positions(lines)}:
            seen[key] = seen.get(key, 0) + 1
    running = {k for k, n in seen.items() if n >= max(3, min_share * len(pages))}
    running |= {"#", "page #", "page # of #", "- # -", "# / #"}  # bare page numbers
    out = []
    for lines in split:
        edges = set(edge_positions(lines))
        out.append("\n".join(ln for i, ln in enumerate(lines)
                             if not (i in edges and _edge_key(ln) in running)))
    return out


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader  # imported lazily: only needed for PDFs

    reader = PdfReader(str(path))
    pages = strip_running_lines([page.extract_text() or "" for page in reader.pages])
    return "\n\n".join(pages)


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
