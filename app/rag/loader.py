"""Safe text extraction from uploaded files."""
import csv
import io
import re
from pathlib import PurePath

import pymupdf

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf",".csv"}


class UnsupportedFile(ValueError):
    pass


def safe_filename(name: str) -> str:
    base = PurePath((name or "").replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:120].strip(" .")
    return base or "upload"


def extract_pages(filename: str, data: bytes, max_pdf_pages: int = 300) -> list[tuple[int | None, str]]:
    ext = PurePath(filename.lower()).suffix
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFile(f"Only {sorted(ALLOWED_EXTENSIONS)} files are accepted.")

    if ext == ".csv":
        try:
            text = data.decode("utf-8-sig")
            sample = text[:8192]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel

            reader = csv.reader(io.StringIO(text), dialect=dialect, strict=True)
            rows = [
                [cell.strip() for cell in row]
                for row in reader
                if any(cell.strip() for cell in row)
            ]
        except (UnicodeDecodeError, csv.Error):
            raise UnsupportedFile(
                "Could not read CSV. Check its encoding or formatting."
            ) from None

        if not rows:
            raise UnsupportedFile("CSV file is empty.")

        if len(rows) > 10001:
            raise UnsupportedFile("CSV has too many rows (max 10000).")

        headers = rows[0]
        extracted = []
        for row_number, row in enumerate(rows[1:], start=1):
            fields = []
            for i, value in enumerate(row):
                column = headers[i] if i < len(headers) and headers[i] else f"Column {i + 1}"
                fields.append(f"{column}: {value}")
            extracted.append(f"Row {row_number}: " + " | ".join(fields))

        if not extracted:
            raise UnsupportedFile("CSV has a header but no data rows.")
        return [(None, "\n".join(extracted))]

    if ext in {".txt", ".md"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise UnsupportedFile(
                "Could not read text file. Check that it is UTF-8 encoded."
            ) from None
        if "\x00" in text:
            raise UnsupportedFile("Text file contains invalid binary data.")
        return [(None, text)]

    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, ValueError):
        raise UnsupportedFile("Could not read PDF. Check that the file is valid.") from None
    try:
        if len(document) > max_pdf_pages:
            raise UnsupportedFile(f"PDF has too many pages (max {max_pdf_pages}).")
        pages = [(page.number + 1, page.get_text()) for page in document]
    finally:
        document.close()
    return pages
