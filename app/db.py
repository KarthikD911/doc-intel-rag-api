import json
from pathlib import Path
import sqlite3

from app.config import settings
from app.errors import NotFoundError
from app.models import DocumentRecord, ExtractedInfo


class MetadataDB:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or settings.sqlite_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        # Short-lived connection per call keeps operations thread-safe under FastAPI's threadpool
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        uploaded_at TEXT NOT NULL,
                        num_pages INTEGER NOT NULL,
                        num_chunks INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        extracted TEXT,
                        warnings TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
        extracted_raw = row["extracted"]
        extracted = (
            ExtractedInfo.model_validate_json(extracted_raw)
            if extracted_raw is not None
            else None
        )
        warnings = json.loads(row["warnings"]) if row["warnings"] else []
        return DocumentRecord(
            id=row["id"],
            name=row["name"],
            uploaded_at=row["uploaded_at"],
            num_pages=row["num_pages"],
            num_chunks=row["num_chunks"],
            status=row["status"],
            extracted=extracted,
            warnings=warnings,
        )

    def save(self, record: DocumentRecord) -> None:
        extracted_json = (
            record.extracted.model_dump_json()
            if record.extracted is not None
            else None
        )
        warnings_json = json.dumps(record.warnings)

        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO documents
                    (id, name, uploaded_at, num_pages, num_chunks, status, extracted, warnings)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.id,
                        record.name,
                        record.uploaded_at,
                        record.num_pages,
                        record.num_chunks,
                        record.status,
                        extracted_json,
                        warnings_json,
                    ),
                )
        finally:
            conn.close()

    def get(self, doc_id: str) -> DocumentRecord:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (doc_id,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            raise NotFoundError(f"Document '{doc_id}' not found.")
        return self._row_to_record(row)

    def list(self) -> list[DocumentRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC"
            ).fetchall()
        finally:
            conn.close()

        return [self._row_to_record(row) for row in rows]