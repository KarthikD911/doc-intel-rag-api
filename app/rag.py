import logging
import re

from pydantic import BaseModel, Field, field_validator
from app.hybrid import bm25_search, reciprocal_rank_fusion

from app.config import settings
from app.embeddings import EmbedderProtocol
from app.llm import LLMProtocol, complete_json
from app.models import AskResponse, Hit, SourceRef
from app.vectorstore import VectorStore

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE = (
    "I couldn't find information about that in the uploaded documents."
)

ASK_SYSTEM_PROMPT = """You answer questions using ONLY the numbered sources provided.
- If the sources do not contain the answer, set "answerable" to false and "answer" to "".
- Never use outside knowledge. Never guess.
- Support your answer with quotes copied EXACTLY (verbatim) from the sources.
- If sources come from different documents, state which document each point comes from.
Return JSON: {"answerable": bool, "answer": str, "citations": [{"source": int, "quote": str}]}"""


class Citation(BaseModel):
    source: int
    quote: str


class LLMAnswer(BaseModel):
    answerable: bool
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)

    @field_validator("answer", mode="before")
    @classmethod
    def coerce_none_answer(cls, value: object) -> object:
        return "" if value is None else value

    @field_validator("citations", mode="before")
    @classmethod
    def coerce_none_citations(cls, value: object) -> object:
        return [] if value is None else value


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _refusal() -> AskResponse:
    return AskResponse(answer=REFUSAL_MESSAGE, answerable=False, sources=[])


class RagService:
    def __init__(
        self,
        llm: LLMProtocol,
        embedder: EmbedderProtocol,
        vectors: VectorStore,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.vectors = vectors

    def search(
        self,
        query: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[Hit]:
        k = settings.search_top_k if top_k is None else top_k
        query_vec = self.embedder.embed_query(query)

        if not settings.hybrid_search:
            hits = self.vectors.search(query_vec, k=k, doc_ids=doc_ids)
            return [h for h in hits if h.score >= settings.min_score]

        # 1. Fetch broader dense candidates so RRF can promote lexically strong chunks
        candidate_k = max(k * 3, 24)
        dense_candidates = self.vectors.search(
            query_vec, k=candidate_k, doc_ids=doc_ids
        )
        if not dense_candidates:
            return []

        dense_score_by_id = {h.chunk_id: h.score for h in dense_candidates}
        qualified_dense = [
            h for h in dense_candidates if h.score >= settings.min_score
        ]

        # 2. Run BM25 over stored chunks and apply a semantic sanity floor so a single
        # incidental keyword on an off-topic query cannot bypass Gate 1.
        all_chunks = self.vectors.get_all_chunks(doc_ids=doc_ids)
        bm25_candidates = bm25_search(query, all_chunks, top_k=candidate_k)
        bm25_dense_floor = settings.min_score * 0.75
        qualified_bm25 = [
            (h, s)
            for h, s in bm25_candidates
            if dense_score_by_id.get(h.chunk_id, 0.0) >= bm25_dense_floor
        ]

        if not qualified_dense and not qualified_bm25:
            return []

        # Gate 1 passed; include eligible dense ranks so strong BM25 matches
        # with moderate dense scores still combine both signals in RRF.
        eligible_dense = [
            h for h in dense_candidates if h.score >= bm25_dense_floor
        ]
        return reciprocal_rank_fusion(
            dense_hits=eligible_dense,
            bm25_hits=qualified_bm25,
            top_k=k,
            rrf_k=settings.rrf_k,
        )

    def _build_context(self, hits: list[Hit]) -> str:
        blocks: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            page_label = str(hit.page) if hit.page is not None else "n/a"
            blocks.append(
                f"[{idx}] (document: {hit.document_name}, page: {page_label})\n"
                f"{hit.text}"
            )
        return "\n\n".join(blocks)

    def _verify_citations(
        self, citations: list[Citation], hits: list[Hit]
    ) -> list[SourceRef]:
        verified_sources: list[SourceRef] = []
        seen_chunk_ids: set[str] = set()

        for citation in citations:
            # Drop hallucinated or out-of-range source numbers
            if citation.source < 1 or citation.source > len(hits):
                continue

            hit = hits[citation.source - 1]
            if hit.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(hit.chunk_id)

            raw_quote = citation.quote.strip()
            norm_quote = _normalize(raw_quote)
            norm_chunk = _normalize(hit.text)

            # Empty quote must never pass substring check
            is_verified = bool(norm_quote) and (norm_quote in norm_chunk)
            supporting_text = raw_quote if is_verified else hit.text[:300]

            verified_sources.append(
                SourceRef(
                    document_id=hit.document_id,
                    document_name=hit.document_name,
                    page=hit.page,
                    chunk_id=hit.chunk_id,
                    score=hit.score,
                    supporting_text=supporting_text,
                    quote_verified=is_verified,
                )
            )

        return verified_sources

    def ask(
        self, query: str, doc_ids: list[str] | None = None
    ) -> AskResponse:
        # Gate 1: Similarity floor (skip the LLM completely if nothing is relevant)
        hits = self.search(query, top_k=settings.ask_top_k, doc_ids=doc_ids)
        if not hits:
            logger.info("Gate 1 refusal: no hits >= min_score (%.2f).", settings.min_score)
            return _refusal()

        context = self._build_context(hits)
        user_prompt = f"Sources:\n{context}\n\nQuestion: {query}"

        llm_reply = complete_json(
            llm=self.llm,
            system=ASK_SYSTEM_PROMPT,
            user=user_prompt,
            model_cls=LLMAnswer,
            attempts=2,
        )

        # Gate 2: Model judgement
        if not llm_reply.answerable or not llm_reply.answer.strip():
            logger.info("Gate 2 refusal: model judged context insufficient.")
            return _refusal()

        # Gate 3: Citation & verbatim quote verification
        sources = self._verify_citations(llm_reply.citations, hits)
        if not sources:
            logger.warning("Gate 3 refusal: model returned no valid citations.")
            return _refusal()

        return AskResponse(
            answer=llm_reply.answer.strip(),
            answerable=True,
            sources=sources,
        )