import math
from pathlib import Path
import re
from typing import Callable
from uuid import uuid4
import zlib

import chromadb
from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.db import MetadataDB
from app.main import app, get_services
from app.pipeline import IngestionPipeline
from app.rag import RagService
from app.services import Services
from app.vectorstore import VectorStore


class FakeLLM:
    """Deterministic LLM stub that pops scripted replies or raises exceptions."""

    def __init__(self, replies: list[str | Exception] | None = None) -> None:
        self._replies: list[str | Exception] = list(replies or [])
        self.calls: list[dict[str, object]] = []

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        if not self._replies:
            raise AssertionError("FakeLLM ran out of scripted replies.")
        next_item = self._replies.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class FakeEmbedder:
    """Deterministic 256-dim L2-normalized bag-of-words embedder using zlib.crc32."""

    DIM = 256

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            # Use zlib.crc32 (not Python's hash(), which is randomized per process)
            bucket = zlib.crc32(token.encode("utf-8")) % self.DIM
            vec[bucket] += 1.0

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


@pytest.fixture
def make_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[list[str | Exception] | None], tuple[TestClient, FakeLLM]]:
    # Bag-of-words vectors score lower than dense BGE embeddings; lower threshold for tests
    monkeypatch.setattr(settings, "min_score", 0.1)

    def _factory(
        replies: list[str | Exception] | None = None,
    ) -> tuple[TestClient, FakeLLM]:
        fake_llm = FakeLLM(replies)
        fake_embedder = FakeEmbedder()
        collection_name = f"test_chunks_{uuid4().hex[:8]}"
        vectors = VectorStore(
            client=chromadb.EphemeralClient(),
            name=collection_name,
        )
        db = MetadataDB(tmp_path / f"meta_{uuid4().hex[:8]}.db")

        services = Services(
            db=db,
            pipeline=IngestionPipeline(
                llm=fake_llm,
                embedder=fake_embedder,
                vectors=vectors,
                db=db,
            ),
            rag=RagService(
                llm=fake_llm,
                embedder=fake_embedder,
                vectors=vectors,
            ),
        )
        app.dependency_overrides[get_services] = lambda: services
        return TestClient(app), fake_llm

    yield _factory
    app.dependency_overrides.clear()