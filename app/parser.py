from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from app.errors import EmptyDocumentError, InvalidFileError


@dataclass
class Page:
    number: int | None  # 1-based page number for PDFs, None for TXT
    text: str


def parse_document(filename: str, data: bytes) -> list[Page]:
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".txt"}:
        raise InvalidFileError(
            f"Unsupported file type '{ext or 'unknown'}'. Only .pdf and .txt are allowed."
        )

    if not data:
        raise EmptyDocumentError("Uploaded file is empty.")

    pages: list[Page] = []

    if ext == ".pdf":
        # Extensions lie (e.g. a text file renamed to .pdf); verify PDF magic bytes
        if not data.startswith(b"%PDF"):
            raise InvalidFileError("Invalid PDF file: missing %PDF header.")

        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise InvalidFileError("Corrupt or unreadable PDF file.") from exc

        with doc:
            if doc.needs_pass:
                raise InvalidFileError("Password-protected PDFs are not supported.")

            for i, page in enumerate(doc):
                text = page.get_text("text").strip()
                if text:
                    pages.append(Page(number=i + 1, text=text))
    else:
        text = data.decode("utf-8", errors="replace").strip()
        if text:
            pages.append(Page(number=None, text=text))

    if not pages:
        raise EmptyDocumentError(
            "No extractable text; scanned PDFs need OCR, which is not supported."
        )

    return pages