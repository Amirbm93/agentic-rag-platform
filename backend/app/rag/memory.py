"""
Simple conversation memory: stores turns per session_id in Postgres, and
returns the last N turns formatted for inclusion in agent prompts.
"""
import json
import uuid
from sqlalchemy import text

from app.core.config import settings
from app.core.db import get_session


def ensure_session(session_id: uuid.UUID) -> None:
    with get_session() as session:
        session.execute(
            text(
                "INSERT INTO conversations (session_id) VALUES (:sid) "
                "ON CONFLICT (session_id) DO NOTHING"
            ),
            {"sid": str(session_id)},
        )


def add_message(session_id: uuid.UUID, role: str, content: str, citations: list | None = None) -> None:
    ensure_session(session_id)
    with get_session() as session:
        session.execute(
            text(
                "INSERT INTO conversation_messages (session_id, role, content, citations) "
                "VALUES (:sid, :role, :content, CAST(:citations AS JSONB))"
            ),
            {
                "sid": str(session_id),
                "role": role,
                "content": content,
                # psycopg2 can't adapt a raw Python list/dict directly for a
                # JSONB column -- serialize to a JSON string first, then cast
                # explicitly in the SQL above.
                "citations": json.dumps(citations) if citations is not None else None,
            },
        )


def get_history(session_id: uuid.UUID, max_turns: int | None = None) -> list[dict]:
    max_turns = max_turns or settings.MAX_MEMORY_TURNS
    with get_session() as session:
        rows = session.execute(
            text(
                "SELECT role, content FROM conversation_messages "
                "WHERE session_id = :sid ORDER BY created_at DESC LIMIT :limit"
            ),
            {"sid": str(session_id), "limit": max_turns * 2},
        ).fetchall()
    return [{"role": r.role, "content": r.content} for r in reversed(rows)]


def format_history_for_prompt(history: list[dict]) -> str:
    if not history:
        return "(no prior conversation)"
    lines = [f"{turn['role'].upper()}: {turn['content']}" for turn in history]
    return "\n".join(lines)