from app.hybrid import bm25_search, reciprocal_rank_fusion, tokenize
from app.models import Hit


def _hit(chunk_id: str, doc_name: str, text: str, score: float = 0.6) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        document_id=chunk_id.split("-")[0],
        document_name=doc_name,
        page=1,
        score=score,
        text=text,
    )


def test_tokenize_removes_stopwords_and_normalizes_plurals() -> None:
    tokens = tokenize("What are the notice periods for John's agreements?")
    assert "what" not in tokens
    assert "the" not in tokens
    assert "notice" in tokens
    assert "period" in tokens
    assert "agreement" in tokens


def test_bm25_matches_exact_terms_and_rejects_off_topic() -> None:
    chunks = [
        _hit("d1-c0", "employment_agreement_john.pdf", "Either party may give 60 days notice period."),
        _hit("d2-c0", "vendor_contract.txt", "Invoices are payable on Net 30 terms with 1.5% late fee."),
    ]

    vendor_hits = bm25_search("Net 30 payment terms", chunks, top_k=2)
    assert len(vendor_hits) == 1
    assert vendor_hits[0][0].chunk_id == "d2-c0"

    off_topic = bm25_search("What is the recipe for masala dosa?", chunks, top_k=2)
    assert off_topic == []


def test_rrf_promotes_chunk_ranked_by_both_retrievers() -> None:
    h1 = _hit("d1-c0", "john.pdf", "General role description for John Doe.", score=0.70)
    h2 = _hit("d1-c1", "john.pdf", "60 days written notice period for termination.", score=0.62)
    h3 = _hit("d2-c0", "priya.txt", "90 days written notice period for termination.", score=0.60)

    # Dense puts h1 first, h2 second; BM25 puts h2 first, h3 second
    fused = reciprocal_rank_fusion(
        dense_hits=[h1, h2, h3],
        bm25_hits=[(h2, 5.2), (h3, 4.8)],
        top_k=3,
        rrf_k=60,
    )

    assert fused[0].chunk_id == "d1-c1"
    assert [h.score for h in fused] == sorted([h.score for h in fused], reverse=True)