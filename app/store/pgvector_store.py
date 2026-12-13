"""PostgreSQL store: pgvector (HNSW index) for dense search and Postgres full-text search
(GIN index on a generated tsvector) for sparse search. One database, one transaction,
no separate search cluster to run."""
from __future__ import annotations

import json
import re

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from app.models import Chunk, ScoredChunk
from app.text import STOPWORDS

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id        TEXT PRIMARY KEY,
    doc_id    TEXT NOT NULL,
    title     TEXT NOT NULL DEFAULT '',
    section   TEXT NOT NULL DEFAULT '',
    text      TEXT NOT NULL,
    metadata  JSONB NOT NULL DEFAULT '{{}}',
    embedding vector({dim}) NOT NULL,
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc_id ON chunks (doc_id);
"""


def _row_to_chunk(row) -> Chunk:
    id_, doc_id, title, section, text, metadata = row[:6]
    return Chunk(id=id_, doc_id=doc_id, title=title, section=section, text=text,
                 metadata=metadata or {})


class PgVectorStore:
    def __init__(self, dsn: str, dim: int):
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._conn.execute(SCHEMA.format(dim=dim))

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        rows = [(c.id, c.doc_id, c.title, c.section, c.text, json.dumps(c.metadata),
                 np.asarray(v, dtype=np.float32)) for c, v in zip(chunks, vectors)]
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (id, doc_id, title, section, text, metadata, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text,
                       title = EXCLUDED.title, section = EXCLUDED.section,
                       metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding""",
                rows,
            )

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[ScoredChunk]:
        rows = self._conn.execute(
            """SELECT id, doc_id, title, section, text, metadata,
                      1 - (embedding <=> %s) AS score
               FROM chunks ORDER BY embedding <=> %s LIMIT %s""",
            (query_vec.astype(np.float32), query_vec.astype(np.float32), k),
        ).fetchall()
        return [ScoredChunk(_row_to_chunk(r), float(r[6]), "dense") for r in rows]

    def sparse_search(self, query: str, k: int) -> list[ScoredChunk]:
        # OR the terms together: websearch_to_tsquery ANDs them, which returns nothing for
        # long natural-language questions. Ranking (ts_rank_cd) still rewards chunks that
        # match more terms, close together.
        terms = [t for t in re.findall(r"[A-Za-z0-9]+", query.lower()) if t not in STOPWORDS]
        if not terms:
            return []
        tsquery = " | ".join(dict.fromkeys(terms))
        rows = self._conn.execute(
            """SELECT id, doc_id, title, section, text, metadata,
                      ts_rank_cd(tsv, q) AS score
               FROM chunks, to_tsquery('english', %s) q
               WHERE tsv @@ q ORDER BY score DESC LIMIT %s""",
            (tsquery, k),
        ).fetchall()
        return [ScoredChunk(_row_to_chunk(r), float(r[6]), "sparse") for r in rows]

    def count(self) -> int:
        return self._conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def clear(self) -> None:
        self._conn.execute("TRUNCATE chunks")
