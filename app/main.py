from functools import lru_cache
import logging

from fastapi import Depends, FastAPI, File, Request, UploadFile, status
from fastapi.responses import JSONResponse
from fastapi.responses import RedirectResponse

from app.config import settings
from app.errors import AppError, PayloadTooLargeError
from app.models import (
    AskRequest,
    AskResponse,
    DocumentRecord,
    Hit,
    SearchRequest,
)
from app.services import Services, build_services

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document Intelligence & Semantic Search API",
    description=(
        "Ingests PDF and TXT business documents, extracts schema-validated "
        "JSON metadata, and answers grounded questions with verified citations."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_services() -> Services:
    """Lazy singleton dependency; tests override this via app.dependency_overrides."""
    return build_services()


@app.exception_handler(AppError)
async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": type(exc).__name__, "detail": exc.message},
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception: %s", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "detail": "An unexpected internal error occurred.",
        },
    )


# All route handlers use plain `def` (not `async def`) so blocking embedding
# and LLM SDK calls run in FastAPI's worker threadpool without stalling the event loop.


@app.post(
    "/documents/upload",
    response_model=DocumentRecord,
    status_code=status.HTTP_201_CREATED,
)
def upload_document(
    file: UploadFile = File(...),
    services: Services = Depends(get_services),
) -> DocumentRecord:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    # Read at most max_bytes + 1 so oversized uploads are rejected without loading
    # an entire multi-gigabyte file into RAM.
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise PayloadTooLargeError(
            f"File exceeds maximum allowed size of {settings.max_upload_mb} MB."
        )

    filename = file.filename or ""
    return services.pipeline.ingest(filename=filename, data=data)


@app.get("/documents", response_model=list[DocumentRecord])
def list_documents(
    services: Services = Depends(get_services),
) -> list[DocumentRecord]:
    return services.db.list()


@app.get("/documents/{id}", response_model=DocumentRecord)
def get_document(
    id: str,
    services: Services = Depends(get_services),
) -> DocumentRecord:
    return services.db.get(id)


@app.post("/search", response_model=list[Hit])
def search_documents(
    body: SearchRequest,
    services: Services = Depends(get_services),
) -> list[Hit]:
    return services.rag.search(
        query=body.query,
        top_k=body.top_k,
        doc_ids=body.document_ids,
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(
    body: AskRequest,
    services: Services = Depends(get_services),
) -> AskResponse:
    return services.rag.ask(
        query=body.query,
        doc_ids=body.document_ids,
    )

@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")