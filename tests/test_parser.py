import pymupdf
import pytest

from app.errors import EmptyDocumentError, InvalidFileError
from app.parser import parse_document


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 780), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_parse_valid_multipage_pdf() -> None:
    pdf_bytes = _make_pdf_bytes(["Page one contract text.", "Page two clauses."])
    pages = parse_document("agreement.pdf", pdf_bytes)
    assert len(pages) == 2
    assert pages[0].number == 1
    assert "Page one" in pages[0].text
    assert pages[1].number == 2
    assert "Page two" in pages[1].text


def test_parse_valid_txt() -> None:
    pages = parse_document("policy.txt", b"Net 30 payment terms.")
    assert len(pages) == 1
    assert pages[0].number is None
    assert pages[0].text == "Net 30 payment terms."


def test_parse_rejects_unsupported_extension() -> None:
    with pytest.raises(InvalidFileError):
        parse_document("malware.exe", b"MZ\x90\x00")


def test_parse_rejects_fake_pdf_magic_bytes() -> None:
    with pytest.raises(InvalidFileError):
        parse_document("not_a_pdf.pdf", b"Plain text masquerading as a PDF.")


def test_parse_rejects_empty_file() -> None:
    with pytest.raises(EmptyDocumentError):
        parse_document("empty.txt", b"")


def test_parse_rejects_pdf_without_extractable_text() -> None:
    blank_pdf = _make_pdf_bytes([""])
    with pytest.raises(EmptyDocumentError):
        parse_document("scanned.pdf", blank_pdf)