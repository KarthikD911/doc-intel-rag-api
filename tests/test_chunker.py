from app.chunker import chunk_pages, chunk_text
from app.parser import Page


def test_chunk_text_size_and_overlap() -> None:
    sentences = [
        f"Clause {i}: The company requires strict adherence to security standards and reporting timelines."
        for i in range(1, 15)
    ]
    text = " ".join(sentences)
    size = 300
    overlap = 60

    chunks = chunk_text(text, size=size, overlap=overlap)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.strip()
        assert len(chunk) <= size + overlap

    # Verify overlap: the trailing words of chunk N appear at the start of chunk N+1
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        tail_words = " ".join(prev_chunk.split()[-4:])
        assert tail_words in next_chunk


def test_chunk_pages_preserves_page_numbers_and_ids() -> None:
    pages = [
        Page(number=1, text="First page text. " * 30),
        Page(number=2, text="Second page text. " * 30),
    ]
    chunks = chunk_pages("abc123", pages, size=250, overlap=50)

    assert len(chunks) >= 4
    assert [c.chunk_id for c in chunks] == [f"abc123-c{i}" for i in range(len(chunks))]
    assert {c.page for c in chunks} == {1, 2}