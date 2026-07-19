"""
SQLAlchemy engine/session for app-level tables (conversation memory, document
registry). The vector index itself is managed separately by LlamaIndex's
PGVectorStore (see rag/vector_store.py) using the same Postgres instance.
"""
from contextlib import contextmanager
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

engine = create_engine(settings.postgres_dsn, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


@contextmanager
def get_session():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_app_tables() -> None:
    """Create app-level tables that live alongside the vector index."""
    ddl = """
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS conversations (
        session_id UUID PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );

    CREATE TABLE IF NOT EXISTS conversation_messages (
        id BIGSERIAL PRIMARY KEY,
        session_id UUID NOT NULL REFERENCES conversations(session_id) ON DELETE CASCADE,
        role VARCHAR(20) NOT NULL,
        content TEXT NOT NULL,
        citations JSONB,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );

    CREATE INDEX IF NOT EXISTS idx_conv_messages_session
        ON conversation_messages(session_id, created_at);

    CREATE TABLE IF NOT EXISTS document_registry (
        doc_id VARCHAR(128) PRIMARY KEY,
        filename TEXT NOT NULL,
        source_path TEXT NOT NULL,
        num_chunks INTEGER NOT NULL DEFAULT 0,
        ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        status VARCHAR(20) NOT NULL DEFAULT 'pending',
        metadata JSONB
    );
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))
