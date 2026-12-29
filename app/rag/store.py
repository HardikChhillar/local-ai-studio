"""Vector store = SQLite table of float32 blobs + numpy cosine search (fine for thousands of chunks)."""
from dataclasses import dataclass

import numpy as np

from app.database.db import connect, now


@dataclass
class Hit:
    score: float
    filename: str
    page: int | None
    chunk_index: int
    text: str


def find_document(sha256: str, embedding_model: str) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM documents WHERE sha256=? AND embedding_model=?", (sha256, embedding_model)).fetchone()
    return dict(r) if r else None


def add_document(filename: str, sha256: str, embedding_model: str,
                 chunks: list[tuple[int | None, str]], vectors: np.ndarray) -> int:
    assert len(chunks) == len(vectors)
    with connect() as c:
        cur = c.execute(
            "INSERT INTO documents(filename, sha256, embedding_model, n_chunks, created_at) VALUES (?,?,?,?,?)",
            (filename, sha256, embedding_model, len(chunks), now()))
        doc_id = cur.lastrowid
        c.executemany(
            "INSERT INTO chunks(document_id, idx, page, text, embedding) VALUES (?,?,?,?,?)",
            [(doc_id, i, pg, tx, vectors[i].astype(np.float32).tobytes()) for i, (pg, tx) in enumerate(chunks)])
    return doc_id


def list_documents() -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute(
            "SELECT id, filename, n_chunks, embedding_model, created_at FROM documents ORDER BY id DESC")]


def delete_document(doc_id: int) -> bool:
    with connect() as c:
        return c.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount > 0


def search(query_vec: np.ndarray, embedding_model: str, top_k: int) -> list[Hit]:
    with connect() as c:
        rows = c.execute(
            """SELECT d.filename, k.page, k.idx, k.text, k.embedding FROM chunks k
               JOIN documents d ON d.id=k.document_id WHERE d.embedding_model=?""", (embedding_model,)).fetchall()
    if not rows:
        return []
    mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    scores = mat @ query_vec.astype(np.float32)  # vectors are normalised -> dot = cosine
    order = np.argsort(-scores)[:top_k]
    return [Hit(float(scores[i]), rows[i]["filename"], rows[i]["page"], rows[i]["idx"], rows[i]["text"]) for i in order]
