"""Upload -> extract -> chunk -> embed -> store, and question answering grounded in retrieved text."""
import hashlib
import logging

from app.config import get_settings
from app.rag import store
from app.rag.chunking import chunk_text
from app.rag.loader import extract_pages, safe_filename
from app.services import container

log = logging.getLogger(__name__)
NOT_ENOUGH = "The uploaded documents do not contain enough information to answer that."


def ingest(filename: str, data: bytes) -> dict:
    s = get_settings()
    filename = safe_filename(filename)
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise OverflowError(f"File too large (max {s.max_upload_mb} MB).")
    sha = hashlib.sha256(data).hexdigest()
    emb = container.get_embedder()
    existing = store.find_document(sha, emb.name)
    if existing:  # unchanged file -> do not embed again
        return {"document_id": existing["id"], "filename": existing["filename"],
                "chunks": existing["n_chunks"], "duplicate": True}
    pages = extract_pages(filename, data, s.max_pdf_pages)
    chunks = [(pg, c) for pg, text in pages for c in chunk_text(text, s.chunk_size, s.chunk_overlap)]
    if not chunks:
        raise ValueError("No text could be extracted from this file.")
    vectors = emb.embed([c for _, c in chunks])
    doc_id = store.add_document(filename, sha, emb.name, chunks, vectors)
    log.info("Ingested %s: %d chunks", filename, len(chunks))
    return {"document_id": doc_id, "filename": filename, "chunks": len(chunks), "duplicate": False}


def search(query: str, top_k: int | None = None) -> list[dict]:
    s = get_settings()
    emb = container.get_embedder()
    hits = store.search(emb.embed([query])[0], emb.name, top_k or s.retrieval_top_k)
    return [{"score": round(h.score, 4), "filename": h.filename, "page": h.page,
             "chunk_index": h.chunk_index, "excerpt": h.text} for h in hits]


def answer(question: str, model: str | None = None) -> dict:
    s = get_settings()
    hits = search(question)
    relevant = [h for h in hits if h["score"] >= s.retrieval_min_score]
    if not relevant:
        return {"answer": NOT_ENOUGH, "grounded": False, "sources": hits}
    context = "\n\n".join(f"[{i + 1}] ({h['filename']}" + (f", page {h['page']}" if h["page"] else "") + f")\n{h['excerpt']}"
                          for i, h in enumerate(relevant))
    system = ("Answer ONLY from the numbered excerpts. Cite them like [1]. If the excerpts do not contain the answer, "
              f"reply exactly: {NOT_ENOUGH}")
    reply = container.get_router().chat.chat(
        [{"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"}], system=system, model=model)
    return {"answer": reply, "grounded": True, "sources": relevant}
