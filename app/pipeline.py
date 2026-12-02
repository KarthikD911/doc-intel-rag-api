from datetime import datetime, timezone
import logging
from uuid import uuid4

from app.chunker import chunk_pages
from app.config import settings
from app.db import MetadataDB
from app.embeddings import EmbedderProtocol
from app.errors import (
    EmptyDocumentError,
    LLMResponseError,
    LLMUnavailableError,
)
from app.extractor import extract_info
from app.llm import LLMProtocol
from app.models import DocumentRecord, ExtractedInfo
from app.parser import parse_document
from app.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        llm: LLMProtocol,
        embedder: EmbedderProtocol,
        vectors: VectorStore,
        db: MetadataDB,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.vectors = vectors
        self.db = db

    def ingest(self, filename: str, data: bytes) -> DocumentRecord:
        # 1. Parse and validate raw bytes (raises 415/422 on bad or empty files)
        pages = parse_document(filename, data)

        # 2. Generate unique ID and UTC ISO timestamp
        doc_id = uuid4().hex[:12]
        uploaded_at = datetime.now(timezone.utc).isoformat()

        # 3. Chunk per page
        chunks = chunk_pages(
            doc_id=doc_id,
            pages=pages,
            size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        if not chunks:
            raise EmptyDocumentError("Document produced no searchable text chunks.")

        # 4. Embed locally and index in ChromaDB before calling external LLM
        doc_label = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
        embeddings = self.embedder.embed_documents(
            [f"Document: {doc_label}\n{c.text}" for c in chunks]
        )
        self.vectors.add(doc_id, filename, uploaded_at, chunks, embeddings)

        # 5. Best-effort LLM metadata extraction
        full_text = "\n\n".join(page.text for page in pages)
        extracted: ExtractedInfo | None = None
        warnings: list[str] = []
        status = "processed"

        try:
            extracted, warnings = extract_info(self.llm, full_text)
        except (LLMUnavailableError, LLMResponseError) as exc:
            status = "processed_without_metadata"
            warnings.append(f"Metadata extraction skipped: {exc.message}")
            logger.warning(
                "Extraction failed for doc_id=%s (%s); continuing without metadata.",
                doc_id,
                exc.message,
            )

        record = DocumentRecord(
            id=doc_id,
            name=filename,
            uploaded_at=uploaded_at,
            num_pages=len(pages),
            num_chunks=len(chunks),
            status=status,
            extracted=extracted,
            warnings=warnings,
        )

        # 6. Persist record in SQLite; roll back vectors if DB save fails (no orphans)
        try:
            self.db.save(record)
        except Exception:
            logger.error(
                "Failed to save metadata for doc_id=%s; rolling back vectors.",
                doc_id,
            )
            self.vectors.delete_document(doc_id)
            raise

        logger.info(
            "Ingested document id=%s name=%s pages=%d chunks=%d status=%s",
            doc_id,
            filename,
            len(pages),
            len(chunks),
            status,
        )
        return record