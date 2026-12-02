import json
import re

from app.llm import LLMProtocol, complete_json
from app.models import ExtractedInfo

MAX_EXTRACTION_CHARS = 20_000
HEAD_CHARS = 15_000
TAIL_CHARS = 5_000

EXTRACTION_SYSTEM_PROMPT = """You extract structured data from business documents.
Rules:
- Use ONLY information explicitly stated in the document.
- If a field is not stated, use null (or [] for lists). Never guess or infer.
- Dates must be ISO 8601 (YYYY-MM-DD). If a date is incomplete or ambiguous, use null.
- If the document contradicts itself (for example two different notice periods), set that field to null and describe the conflict in 'inconsistencies'.
- Respond with a single JSON object matching the schema. No prose, no markdown."""


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _prepare_text(full_text: str) -> str:
    if len(full_text) <= MAX_EXTRACTION_CHARS:
        return full_text
    # Contracts place parties/dates near the start and termination/signatures at the end
    return (
        f"{full_text[:HEAD_CHARS]}"
        f"\n...[middle truncated]...\n"
        f"{full_text[-TAIL_CHARS:]}"
    )


def extract_info(
    llm: LLMProtocol, full_text: str
) -> tuple[ExtractedInfo, list[str]]:
    schema_json = json.dumps(ExtractedInfo.model_json_schema(), indent=2)
    doc_text = _prepare_text(full_text)

    user_prompt = (
        f"JSON Schema:\n{schema_json}\n\n"
        f"Document:\n{doc_text}"
    )

    extracted = complete_json(
        llm=llm,
        system=EXTRACTION_SYSTEM_PROMPT,
        user=user_prompt,
        model_cls=ExtractedInfo,
        attempts=2,
    )

    # Programmatic grounding check: discard entity names not present in the source text
    warnings: list[str] = []
    normalized_doc = _normalize_text(full_text)

    for field_name in ("company_name", "employee_name"):
        value = getattr(extracted, field_name)
        if value is not None:
            if _normalize_text(value) not in normalized_doc:
                setattr(extracted, field_name, None)
                warnings.append(
                    f"Removed ungrounded {field_name} '{value}' (not found in document text)."
                )

    return extracted, warnings