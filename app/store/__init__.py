from app.config import Settings
from app.store.base import VectorStore


def build_store(s: Settings, dim: int) -> VectorStore:
    if s.store == "pgvector":
        from app.store.pgvector_store import PgVectorStore

        return PgVectorStore(s.database_url, dim)
    from app.store.memory_store import InMemoryStore

    return InMemoryStore()
