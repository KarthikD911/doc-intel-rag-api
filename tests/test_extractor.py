import json

from app.extractor import extract_info
from app.models import ExtractedInfo
from tests.conftest import FakeLLM


def test_extracted_info_validators_clean_junk() -> None:
    info = ExtractedInfo.model_validate(
        {
            "notice_period": "N/A",
            "effective_date": "soon",
            "key_clauses": None,
            "payment_terms": "Not Specified",
            "company_name": "  ABC Technologies  ",
        }
    )
    assert info.notice_period is None
    assert info.effective_date is None
    assert info.key_clauses == []
    assert info.payment_terms is None
    assert info.company_name == "ABC Technologies"

    valid = ExtractedInfo.model_validate({"effective_date": "2026-01-01"})
    assert valid.effective_date == "2026-01-01"


def test_extractor_grounding_removes_hallucinated_employee_name() -> None:
    reply = json.dumps(
        {
            "document_type": "Employment Agreement",
            "company_name": "ABC Technologies",
            "employee_name": "Hallucinated Person",
            "effective_date": "2026-01-01",
            "notice_period": "60 days",
            "key_clauses": ["Confidentiality"],
        }
    )
    llm = FakeLLM([reply])
    doc_text = (
        "Employment Agreement between ABC Technologies and John Doe "
        "effective 2026-01-01 with a 60 days notice period."
    )

    extracted, warnings = extract_info(llm, doc_text)

    assert extracted.company_name == "ABC Technologies"
    assert extracted.employee_name is None
    assert len(warnings) == 1
    assert "Hallucinated Person" in warnings[0]