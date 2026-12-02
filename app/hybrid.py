import re

from rank_bm25 import BM25Okapi

from app.models import Hit

# Compact English stopword set so off-topic queries sharing only filler words
# ("what", "is", "the", "for") produce zero BM25 overlap and stay blocked at Gate 1.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "across", "an", "and", "are", "as", "at", "be", "between",
        "by", "can", "did", "do", "does", "for", "from", "has", "have", "how",
        "i", "in", "into", "is", "it", "me", "must", "my", "of", "on", "or",
        "should", "that", "the", "their", "this", "to", "was", "we", "were",
        "what", "when", "where", "which", "who", "will", "with", "you", "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with stopword removal and light plural normalization."""
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        # Light plural singularization so 'periods' matches 'period', 'days' matches 'day'
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def _doc_label(filename: str) -> str:
    return filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")


def bm25_search(
    query: str, chunks: list[Hit], top_k: int
) -> list[tuple[Hit, float]]:
    """Score chunks with BM25Okapi over document label + chunk text; return positive hits."""
    if not chunks or top_k <= 0:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    corpus = [tokenize(c.text) for c in chunks]
    if not any(corpus):
        return []

    bm25 = BM25Okapi(corpus)
    # In small corpora (e.g. 2-4 chunks), a term present in >= half of chunks can
    # receive a non-positive IDF in BM25Okapi; floor IDF to a small positive value
    # while keeping non-matching documents strictly at 0.0.
    bm25.idf = {term: max(score, 0.1) for term, score in bm25.idf.items()}

    scores = bm25.get_scores(query_tokens)
    scored = [
        (chunk, float(score))
        for chunk, score in zip(chunks, scores)
        if score > 0.0
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def reciprocal_rank_fusion(
    dense_hits: list[Hit],
    bm25_hits: list[tuple[Hit, float]],
    top_k: int,
    rrf_k: int = 60,
) -> list[Hit]:
    """Merge dense and BM25 rankings using Reciprocal Rank Fusion."""
    rrf_scores: dict[str, float] = {}
    hit_by_id: dict[str, Hit] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (
            rrf_k + rank
        )
        hit_by_id[hit.chunk_id] = hit

    for rank, (hit, _bm25_score) in enumerate(bm25_hits, start=1):
        rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (
            rrf_k + rank
        )
        if hit.chunk_id not in hit_by_id:
            hit_by_id[hit.chunk_id] = hit

    ranked_ids = sorted(
        rrf_scores.keys(),
        key=lambda cid: rrf_scores[cid],
        reverse=True,
    )[:top_k]

    return [
        hit_by_id[cid].model_copy(update={"score": round(rrf_scores[cid], 4)})
        for cid in ranked_ids
    ]