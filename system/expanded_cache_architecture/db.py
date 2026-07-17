import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from . import config

conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
conn.row_factory = sqlite3.Row
conn.execute("PRAGMA foreign_keys = ON")
db_lock = threading.RLock()

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
with db_lock, _SCHEMA_PATH.open(encoding="utf-8") as schema_file:
    conn.executescript(schema_file.read())


def _ensure_column(table: str, column: str, declaration: str) -> None:
    columns = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")


# Migrate databases created by the earlier version of this project.
with db_lock:
    _ensure_column("questions", "normalized_question", "TEXT")
    # Routes created before the deterministic renderer used an LLM prompt.
    # Mark those rows explicitly so they can be regenerated once on first use.
    _ensure_column(
        "intent_mcp_routes",
        "template_engine",
        "TEXT NOT NULL DEFAULT 'legacy_llm'",
    )
    # Calls are stored as an ordered list. Execution currently permits exactly
    # one item, but the representation can later support multiple tool calls.
    _ensure_column("intent_mcp_routes", "tool_calls_json", "TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_questions_normalized "
        "ON questions(normalized_question)"
    )
    conn.commit()


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    with db_lock:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
