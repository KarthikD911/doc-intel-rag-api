from dataclasses import dataclass
import re

from app.parser import Page


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int | None
    index: int
    text: str


def _split_into_units(text: str, size: int) -> list[str]:
    # Split on blank lines into paragraphs and normalize internal whitespace
    raw_paragraphs = re.split(r"\n\s*\n", text)
    units: list[str] = []

    for raw_para in raw_paragraphs:
        para = re.sub(r"\s+", " ", raw_para).strip()
        if not para:
            continue

        if len(para) <= size:
            units.append(para)
            continue

        # Paragraph exceeds target size: break on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", para)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= size:
                units.append(sent)
            else:
                # Fallback for unpunctuated walls of text
                for i in range(0, len(sent), size):
                    piece = sent[i : i + size].strip()
                    if piece:
                        units.append(piece)

    return units


def _overlap_tail(chunk: str, overlap: int) -> str:
    if overlap <= 0:
        return ""
    if len(chunk) <= overlap:
        return chunk

    tail = chunk[-overlap:]
    # If the character right before tail is already a space, tail starts cleanly at a word
    if chunk[-overlap - 1] == " ":
        return tail

    # Otherwise trim forward to the next word boundary so we never start mid-word
    space_idx = tail.find(" ")
    if space_idx != -1:
        return tail[space_idx + 1 :]
    return tail


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    units = _split_into_units(text, size)
    if not units:
        return []

    chunks: list[str] = []
    current = ""

    for unit in units:
        candidate = f"{current} {unit}" if current else unit
        if not current or len(candidate) <= size:
            current = candidate
        else:
            chunks.append(current)
            prefix = _overlap_tail(current, overlap)
            current = f"{prefix} {unit}" if prefix else unit

    if current:
        chunks.append(current)

    return chunks


def chunk_pages(
    doc_id: str,
    pages: list[Page],
    size: int = 800,
    overlap: int = 150,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0

    for page in pages:
        for chunk_str in chunk_text(page.text, size=size, overlap=overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-c{index}",
                    doc_id=doc_id,
                    page=page.number,
                    index=index,
                    text=chunk_str,
                )
            )
            index += 1

    return chunks