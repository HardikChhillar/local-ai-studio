"""Tiny SQLite layer (standard library only)."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from app.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL REFERENCES conversations(id),
  role TEXT NOT NULL CHECK (role IN ('user','assistant')),
  content TEXT NOT NULL, mode TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, sha256 TEXT NOT NULL,
  embedding_model TEXT NOT NULL, n_chunks INTEGER NOT NULL, created_at TEXT NOT NULL,
  UNIQUE (sha256, embedding_model));
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL, page INTEGER, text TEXT NOT NULL, embedding BLOB NOT NULL);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(get_settings().db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as c:
        c.executescript(SCHEMA)


def add_message(conversation_id: str, role: str, content: str, mode: str | None = None) -> None:
    with connect() as c:
        c.execute("INSERT OR IGNORE INTO conversations(id, created_at) VALUES (?, ?)", (conversation_id, now()))
        c.execute(
            "INSERT INTO messages(conversation_id, role, content, mode, created_at) VALUES (?,?,?,?,?)",
            (conversation_id, role, content, mode, now()),
        )


def get_messages(conversation_id: str, limit: int | None = None) -> list[dict]:
    with connect() as c:
        rows = c.execute(
            "SELECT role, content, mode, created_at FROM messages WHERE conversation_id=? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    msgs = [dict(r) for r in rows]
    return msgs[-limit:] if limit else msgs


def list_conversations() -> list[dict]:
    with connect() as c:
        rows = c.execute(
            """SELECT c.id, c.created_at, COUNT(m.id) AS n_messages
               FROM conversations c LEFT JOIN messages m ON m.conversation_id=c.id
               GROUP BY c.id ORDER BY c.created_at DESC LIMIT 100"""
        ).fetchall()
    return [dict(r) for r in rows]
