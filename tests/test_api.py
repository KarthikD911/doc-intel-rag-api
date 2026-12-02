import json

import pymupdf

from app.errors import LLMUnavailableError


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 780), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _extract_reply(**overrides: object) -> str:
    payload = {
        "document_type": "Employment Agreement",
        "company_name": "ABC Technologies",
        "employee_name": "John Doe",
        "effective_date": "2026-01-01",
        "notice_period": "60 days",
        "payment_terms": None,
        "key_responsibilities": ["Build backend APIs"],
        "key_clauses": ["Confidentiality", "Termination"],
        "summary": "Employment contract for John Doe at ABC Technologies.",
        "inconsistencies": [],
    }
    payload.update(overrides)
    return json.dumps(payload)


# Test 1: Upload -> GET /documents/{id} returns metadata; GET /documents lists it (Scenario 1)
def test_upload_and_retrieve_metadata(make_client) -> None:
    client, _ = make_client([_extract_reply()])
    pdf = _make_pdf_bytes(
        "Employment Agreement between ABC Technologies and John Doe effective 2026-01-01. "
        "Notice period is 60 days."
    )

    upload_res = client.post(
        "/documents/upload",
        files={"file": ("employment_john.pdf", pdf, "application/pdf")},
    )
    assert upload_res.status_code == 201
    doc = upload_res.json()
    assert doc["status"] == "processed"
    assert doc["extracted"]["company_name"] == "ABC Technologies"
    assert doc["extracted"]["notice_period"] == "60 days"

    get_res = client.get(f"/documents/{doc['id']}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == doc["id"]

    list_res = client.get("/documents")
    assert list_res.status_code == 200
    ids = [item["id"] for item in list_res.json()]
    assert doc["id"] in ids


# Test 2: Two different uploads both retrievable (Scenario 1)
def test_two_uploads_both_retrievable(make_client) -> None:
    client, _ = make_client(
        [
            _extract_reply(company_name="ABC Technologies", employee_name="John Doe"),
            _extract_reply(
                document_type="Vendor Contract",
                company_name="Meridian Supply",
                employee_name=None,
                notice_period=None,
                payment_terms="Net 30",
            ),
        ]
    )

    res1 = client.post(
        "/documents/upload",
        files={"file": ("john.txt", b"ABC Technologies employs John Doe with 60 days notice.", "text/plain")},
    )
    res2 = client.post(
        "/documents/upload",
        files={"file": ("vendor.txt", b"Meridian Supply invoices are payable Net 30.", "text/plain")},
    )
    assert res1.status_code == 201
    assert res2.status_code == 201

    id1, id2 = res1.json()["id"], res2.json()["id"]
    assert client.get(f"/documents/{id1}").status_code == 200
    assert client.get(f"/documents/{id2}").status_code == 200
    assert len(client.get("/documents").json()) == 2


# Test 3: /ask returns answerable=true, right doc name, page, and chunk_id prefix (Scenarios 2, 8)
def test_ask_answerable_with_verified_source(make_client) -> None:
    chunk_sentence = "Either party may terminate with 60 days written notice."
    ask_reply = json.dumps(
        {
            "answerable": True,
            "answer": "The notice period is 60 days written notice.",
            "citations": [{"source": 1, "quote": chunk_sentence}],
        }
    )
    client, _ = make_client([_extract_reply(), ask_reply])
    pdf = _make_pdf_bytes(f"ABC Technologies and John Doe. {chunk_sentence}")

    up = client.post(
        "/documents/upload",
        files={"file": ("employment_john.pdf", pdf, "application/pdf")},
    )
    doc_id = up.json()["id"]

    res = client.post("/ask", json={"query": "What is the written notice period?"})
    assert res.status_code == 200
    body = res.json()
    assert body["answerable"] is True
    assert "60 days" in body["answer"]
    assert len(body["sources"]) == 1
    src = body["sources"][0]
    assert src["document_name"] == "employment_john.pdf"
    assert src["page"] == 1
    assert src["chunk_id"].startswith(doc_id)
    assert src["quote_verified"] is True


# Test 4: No relevant results -> Gate 1 refuses without calling LLM (Scenario 3)
def test_ask_no_relevant_results_skips_llm(make_client) -> None:
    client, fake_llm = make_client([_extract_reply()])

    up = client.post(
        "/documents/upload",
        files={"file": ("john.txt", b"ABC Technologies employment notice period 60 days.", "text/plain")},
    )
    assert up.status_code == 201
    calls_after_upload = len(fake_llm.calls)

    res = client.post("/ask", json={"query": "masala dosa coconut chutney recipe"})
    assert res.status_code == 200
    body = res.json()
    assert body["answerable"] is False
    assert body["sources"] == []
    assert "couldn't find" in body["answer"].lower()
    # Prove Gate 1 blocked the query before any LLM call occurred
    assert len(fake_llm.calls) == calls_after_upload


# Test 5: Multi-document question returns sources from both documents (Scenario 4)
def test_ask_multi_document_comparison(make_client) -> None:
    ask_reply = json.dumps(
        {
            "answerable": True,
            "answer": "John has a 60 days notice period while Priya has a 90 days notice period.",
            "citations": [
                {"source": 1, "quote": "notice period is 60 days"},
                {"source": 2, "quote": "notice period is 90 days"},
            ],
        }
    )
    client, _ = make_client(
        [
            _extract_reply(company_name="ABC Technologies", employee_name="John Doe", notice_period="60 days"),
            _extract_reply(company_name="Vertex Cloud", employee_name="Priya Sharma", notice_period="90 days"),
            ask_reply,
        ]
    )

    client.post(
        "/documents/upload",
        files={"file": ("john.txt", b"John Doe notice period is 60 days at ABC Technologies.", "text/plain")},
    )
    client.post(
        "/documents/upload",
        files={"file": ("priya.txt", b"Priya Sharma notice period is 90 days at Vertex Cloud.", "text/plain")},
    )

    res = client.post("/ask", json={"query": "Compare the notice period for John and Priya"})
    assert res.status_code == 200
    body = res.json()
    assert body["answerable"] is True
    source_names = {s["document_name"] for s in body["sources"]}
    assert source_names == {"john.txt", "priya.txt"}


# Test 6: Same question in different wording retrieves relevant hits (Scenario 5)
def test_search_different_wording_returns_results(make_client) -> None:
    client, _ = make_client([_extract_reply()])
    client.post(
        "/documents/upload",
        files={
            "file": (
                "john.txt",
                b"Termination clause: notice period for resignation is 60 days written notice.",
                "text/plain",
            )
        },
    )

    res1 = client.post("/search", json={"query": "What is the notice period?"})
    res2 = client.post("/search", json={"query": "How many days notice for resignation?"})
    assert res1.status_code == 200 and len(res1.json()) >= 1
    assert res2.status_code == 200 and len(res2.json()) >= 1


# Test 7: Inconsistent document returns notice_period=null and inconsistencies entry (Scenario 6)
def test_inconsistent_document_metadata(make_client) -> None:
    inconsistent_reply = _extract_reply(
        company_name="NovaTech Labs",
        employee_name="Rahul Verma",
        effective_date=None,
        notice_period=None,
        inconsistencies=["Clause 2 states 30 days notice while Clause 9 states 60 days notice."],
    )
    client, _ = make_client([inconsistent_reply])

    res = client.post(
        "/documents/upload",
        files={
            "file": (
                "inconsistent.txt",
                b"NovaTech Labs and Rahul Verma. Clause 2 says 30 days notice. Clause 9 says 60 days notice.",
                "text/plain",
            )
        },
    )
    assert res.status_code == 201
    extracted = res.json()["extracted"]
    assert extracted["notice_period"] is None
    assert extracted["effective_date"] is None
    assert len(extracted["inconsistencies"]) == 1


# Test 8: Malformed LLM JSON on first attempt, valid on second -> succeeds in 2 calls
def test_malformed_json_retries_and_succeeds(make_client) -> None:
    client, fake_llm = make_client(["not valid json {{{", _extract_reply()])

    res = client.post(
        "/documents/upload",
        files={"file": ("john.txt", b"ABC Technologies employs John Doe with 60 days notice.", "text/plain")},
    )
    assert res.status_code == 201
    assert res.json()["status"] == "processed"
    assert len(fake_llm.calls) == 2


# Test 9: LLM unavailable during upload -> 201 processed_without_metadata & /search still works (Scenario 7)
def test_llm_unavailable_during_upload_still_searchable(make_client) -> None:
    client, _ = make_client([LLMUnavailableError("Provider timeout")])

    up = client.post(
        "/documents/upload",
        files={"file": ("vendor.txt", b"Vendor payment terms are Net 30 with late fee.", "text/plain")},
    )
    assert up.status_code == 201
    doc = up.json()
    assert doc["status"] == "processed_without_metadata"
    assert doc["extracted"] is None
    assert len(doc["warnings"]) >= 1

    search_res = client.post("/search", json={"query": "payment terms Net 30"})
    assert search_res.status_code == 200
    assert len(search_res.json()) == 1
    assert search_res.json()[0]["document_id"] == doc["id"]


# Test 10: LLM unavailable during /ask -> 503 with clean error JSON (Scenario 7)
def test_llm_unavailable_during_ask_returns_503(make_client) -> None:
    client, _ = make_client([_extract_reply(), LLMUnavailableError("Rate limited")])

    client.post(
        "/documents/upload",
        files={"file": ("john.txt", b"ABC Technologies notice period is 60 days.", "text/plain")},
    )

    res = client.post("/ask", json={"query": "What is the notice period?"})
    assert res.status_code == 503
    body = res.json()
    assert body["error"] == "LLMUnavailableError"
    assert "detail" in body


# Test 11: Fabricated quote -> quote_verified=false & supporting_text falls back to real chunk (Scenario 8)
def test_fabricated_quote_falls_back_to_real_chunk(make_client) -> None:
    real_text = "ABC Technologies notice period is 60 days written notice."
    ask_reply = json.dumps(
        {
            "answerable": True,
            "answer": "Notice period is 60 days.",
            "citations": [{"source": 1, "quote": "This quote was completely invented by the model."}],
        }
    )
    client, _ = make_client([_extract_reply(), ask_reply])

    client.post(
        "/documents/upload",
        files={"file": ("john.txt", real_text.encode("utf-8"), "text/plain")},
    )

    res = client.post("/ask", json={"query": "What is the notice period?"})
    assert res.status_code == 200
    src = res.json()["sources"][0]
    assert src["quote_verified"] is False
    assert src["supporting_text"] == real_text


# Test 12: Invalid & empty file uploads return 415 / 422, unknown ID returns 404
def test_invalid_empty_and_missing_errors(make_client) -> None:
    client, _ = make_client([])

    res_exe = client.post(
        "/documents/upload",
        files={"file": ("bad.exe", b"MZ1234", "application/octet-stream")},
    )
    assert res_exe.status_code == 415
    assert res_exe.json()["error"] == "InvalidFileError"

    res_fake_pdf = client.post(
        "/documents/upload",
        files={"file": ("not_a_pdf.pdf", b"Actually plain text", "application/pdf")},
    )
    assert res_fake_pdf.status_code == 415
    assert res_fake_pdf.json()["error"] == "InvalidFileError"

    res_empty = client.post(
        "/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert res_empty.status_code == 422
    assert res_empty.json()["error"] == "EmptyDocumentError"

    res_404 = client.get("/documents/unknown12345")
    assert res_404.status_code == 404
    assert res_404.json()["error"] == "NotFoundError"