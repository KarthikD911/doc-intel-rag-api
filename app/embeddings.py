from typing import Protocol

from sentence_transformers import SentenceTransformer

from app.config import settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbedderProtocol(Protocol):
    """Minimal interface satisfied by both Embedder and test FakeEmbedder."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...


class Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        # Lazy-load so importing app modules or running offline tests never downloads weights
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        # BGE models require this instruction prefix on queries ONLY (never on documents)
        vector = model.encode(
            BGE_QUERY_PREFIX + query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()