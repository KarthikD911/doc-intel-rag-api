from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI

from app.chunker import Chunk
from app.config import settings
from app.models import Hit


class VectorStore:
    def __init__(
        self,
        client: ClientAPI | None = None,
        name: str = "chunks",
    ) -> None:
        if client is None:
            Path(settings.chroma_dir).mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=settings.chroma_dir)

        self._client = client
        # Explicit cosine space; Chroma defaults to L2 distance if omitted
        self._collection = self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        doc_id: str,
        doc_name: str,
        uploaded_at: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas: list[dict[str, Any]] = [
            {
                "doc_id": doc_id,
                "doc_name": doc_name,
                "uploaded_at": uploaded_at,
                # Chroma rejects None in metadata; encode TXT page=None as 0
                "page": c.page if c.page is not None else 0,
                "chunk_index": c.index,
            }
            for c in chunks
        ]

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: list[float],
        k: int,
        doc_ids: list[str] | None = None,
    ) -> list[Hit]:
        total = self._collection.count()
        if total == 0 or (doc_ids is not None and len(doc_ids) == 0):
            return []

        where: dict[str, Any] | None = None
        if doc_ids:
            if len(doc_ids) == 1:
                where = {"doc_id": doc_ids[0]}
            else:
                where = {"doc_id": {"$in": doc_ids}}

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = results["ids"][0] if results["ids"] else []
        docs = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []
        distances = results["distances"][0] if results["distances"] else []

        hits: list[Hit] = []
        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
            raw_page = meta.get("page", 0)
            page = None if raw_page == 0 else int(raw_page)
            # Chroma returns cosine distance (0 = identical); convert to similarity
            score = round(1.0 - float(distance), 4)
            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    document_id=str(meta["doc_id"]),
                    document_name=str(meta["doc_name"]),
                    page=page,
                    text=text,
                    score=score,
                )
            )
        return hits

    def get_all_chunks(self, doc_ids: list[str] | None = None) -> list[Hit]:
        """Fetch stored chunks (optionally scoped by doc_ids) for BM25 lexical scoring."""
        if doc_ids is not None and len(doc_ids) == 0:
            return []

        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        raw = self._collection.get(where=where, include=["documents", "metadatas"])

        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        hits: list[Hit] = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            raw_page = meta.get("page")
            page = raw_page if isinstance(raw_page, int) and raw_page > 0 else None
            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    document_id=meta.get("doc_id") or meta.get("document_id") or "",
                    document_name=(
                        meta.get("document_name")
                        or meta.get("doc_name")
                        or meta.get("filename")
                        or ""
                    ),
                    page=page,
                    score=0.0,
                    text=text,
                )
            )
        return hits
        
    def delete_document(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})