from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

NULL_LIKE_STRINGS = {
    "",
    "n/a",
    "na",
    "null",
    "none",
    "not specified",
    "not available",
    "unknown",
}


class ExtractedInfo(BaseModel):
    document_type: str | None = None
    company_name: str | None = None
    employee_name: str | None = None
    effective_date: str | None = None  # ISO YYYY-MM-DD
    notice_period: str | None = None
    payment_terms: str | None = None
    key_responsibilities: list[str] = Field(default_factory=list)
    key_clauses: list[str] = Field(default_factory=list)
    summary: str | None = None
    inconsistencies: list[str] = Field(default_factory=list)

    @field_validator("*", mode="before")
    @classmethod
    def clean_null_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned.lower() in NULL_LIKE_STRINGS:
                return None
            return cleaned
        return value

    @field_validator(
        "key_responsibilities",
        "key_clauses",
        "inconsistencies",
        mode="before",
    )
    @classmethod
    def coerce_none_to_list(cls, value: Any) -> Any:
        # Runs after clean_null_strings, so both None and "N/A" become []
        if value is None:
            return []
        return value

    @field_validator("effective_date", mode="after")
    @classmethod
    def validate_iso_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None


class DocumentRecord(BaseModel):
    id: str
    name: str
    uploaded_at: str
    num_pages: int
    num_chunks: int
    status: Literal["processed", "processed_without_metadata"]
    extracted: ExtractedInfo | None = None
    warnings: list[str] = Field(default_factory=list)


class Hit(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page: int | None
    text: str
    score: float


class SourceRef(BaseModel):
    document_id: str
    document_name: str
    page: int | None
    chunk_id: str
    score: float
    supporting_text: str
    quote_verified: bool


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[SourceRef] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = None

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    document_ids: list[str] | None = None

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value