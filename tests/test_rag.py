import pymupdf as fitz
import pytest

from app.rag.chunking import chunk_text
from app.rag.loader import UnsupportedFile, extract_pages, safe_filename
from app.services import document_service


def test_chunking_respects_size_and_overlap():
    text = ("word " * 600).strip()
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 5 and all(len(c) <= 200 for c in chunks)
    with pytest.raises(ValueError):
        chunk_text("x", size=100, overlap=100)
    assert chunk_text("   ") == []


def test_safe_filename_blocks_traversal():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("a b$%.txt") == "a b__.txt"


def _pdf(text: str) -> bytes:
    d = fitz.open()
    d.new_page().insert_text((72, 72), text)
    return d.tobytes()


def test_pdf_extraction_and_rejections():
    pages = extract_pages("x.pdf", _pdf("Concrete grade M25 is used for slabs."))
    assert pages[0][0] == 1 and "M25" in pages[0][1]
    with pytest.raises(UnsupportedFile):
        extract_pages("fake.pdf", b"not a pdf")
    with pytest.raises(UnsupportedFile):
        extract_pages("x.exe", b"MZ")
    with pytest.raises(UnsupportedFile):
        extract_pages("x.txt", b"\x00\x01\x02")


def test_csv_extraction():
    pages = extract_pages("rates.csv", b"Item,Rate\nConcrete,1250\nSteel,75\n")
    assert pages == [(None, "Row 1: Item: Concrete | Rate: 1250\nRow 2: Item: Steel | Rate: 75")]
    with pytest.raises(UnsupportedFile, match="header but no data rows"):
        extract_pages("empty.csv", b"Item,Rate\n")


def test_ingest_dedup_search_and_not_enough(client, fresh_container):
    data = b"The site engineer must inspect rebar spacing before every concrete pour on the third floor slab."
    first = document_service.ingest("note.txt", data)
    again = document_service.ingest("note.txt", data)
    assert not first["duplicate"] and again["duplicate"] and first["document_id"] == again["document_id"]
    hits = document_service.search("rebar spacing inspection before pour")
    assert hits[0]["filename"] == "note.txt" and hits[0]["score"] > 0.25
    # unrelated question -> low score -> honest "not enough information" without calling any LLM
    res = document_service.answer("What is the capital of Australia?")
    assert res["grounded"] is False and res["answer"] == document_service.NOT_ENOUGH


def test_csv_ingest_search_and_persistence(client, fresh_container):
    result = document_service.ingest(
        "rates.csv",
        b"Item,Rate\nConcrete slab,1250\nRebar steel,75\n",
    )
    assert result["chunks"] == 1
    hits = document_service.search("What is the concrete slab rate?")
    assert hits[0]["filename"] == "rates.csv"
    assert "Concrete slab" in hits[0]["excerpt"]


def test_ingest_limits(client):
    with pytest.raises(ValueError):
        document_service.ingest("empty.txt", b"")
    with pytest.raises(OverflowError):
        document_service.ingest("big.txt", b"a" * (11 * 1024 * 1024))
