from dataclasses import dataclass

from app.db import MetadataDB
from app.embeddings import Embedder
from app.llm import LLMClient
from app.pipeline import IngestionPipeline
from app.rag import RagService
from app.vectorstore import VectorStore


@dataclass
class Services:
    db: MetadataDB
    pipeline: IngestionPipeline
    rag: RagService


def build_services() -> Services:
    llm = LLMClient()
    embedder = Embedder()
    vectors = VectorStore()
    db = MetadataDB()

    pipeline = IngestionPipeline(
        llm=llm,
        embedder=embedder,
        vectors=vectors,
        db=db,
    )
    rag = RagService(
        llm=llm,
        embedder=embedder,
        vectors=vectors,
    )
    return Services(db=db, pipeline=pipeline, rag=rag)