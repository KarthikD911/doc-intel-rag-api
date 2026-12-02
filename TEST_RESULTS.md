# Test & Evaluation Results

All automated tests and end-to-end RAG evaluations were executed locally on macOS (Apple Silicon M1, Python 3.11.0).

## 1. Automated Unit & API Integration Tests (`pytest -v`)

Covers PDF/TXT parsing, magic-byte validation, page-aware chunking, metadata grounding, BM25 + RRF hybrid fusion, LLM failure fallbacks, and 3-gate citation verification (runs completely offline with mocked LLM/embedder protocols).

```text
platform darwin -- Python 3.11.0, pytest-9.2.0, pluggy-1.7.0
collected 25 items

tests/test_api.py::test_upload_and_retrieve_metadata PASSED                              [  4%]
tests/test_api.py::test_two_uploads_both_retrievable PASSED                              [  8%]
tests/test_api.py::test_ask_answerable_with_verified_source PASSED                       [ 12%]
tests/test_api.py::test_ask_no_relevant_results_skips_llm PASSED                         [ 16%]
tests/test_api.py::test_ask_multi_document_comparison PASSED                             [ 20%]
tests/test_api.py::test_search_different_wording_returns_results PASSED                  [ 24%]
tests/test_api.py::test_inconsistent_document_metadata PASSED                            [ 28%]
tests/test_api.py::test_malformed_json_retries_and_succeeds PASSED                       [ 32%]
tests/test_api.py::test_llm_unavailable_during_upload_still_searchable PASSED            [ 36%]
tests/test_api.py::test_llm_unavailable_during_ask_returns_503 PASSED                    [ 40%]
tests/test_api.py::test_fabricated_quote_falls_back_to_real_chunk PASSED                 [ 44%]
tests/test_api.py::test_invalid_empty_and_missing_errors PASSED                          [ 48%]
tests/test_chunker.py::test_chunk_text_size_and_overlap PASSED                           [ 52%]
tests/test_chunker.py::test_chunk_pages_preserves_page_numbers_and_ids PASSED            [ 56%]
tests/test_extractor.py::test_extracted_info_validators_clean_junk PASSED                [ 60%]
tests/test_extractor.py::test_extractor_grounding_removes_hallucinated_employee_name PASSED [ 64%]
tests/test_hybrid.py::test_tokenize_removes_stopwords_and_normalizes_plurals PASSED      [ 68%]
tests/test_hybrid.py::test_bm25_matches_exact_terms_and_rejects_off_topic PASSED         [ 72%]
tests/test_hybrid.py::test_rrf_promotes_chunk_ranked_by_both_retrievers PASSED           [ 76%]
tests/test_parser.py::test_parse_valid_multipage_pdf PASSED                              [ 80%]
tests/test_parser.py::test_parse_valid_txt PASSED                                        [ 84%]
tests/test_parser.py::test_parse_rejects_unsupported_extension PASSED                    [ 88%]
tests/test_parser.py::test_parse_rejects_fake_pdf_magic_bytes PASSED                     [ 92%]
tests/test_parser.py::test_parse_rejects_empty_file PASSED                               [ 96%]
tests/test_parser.py::test_parse_rejects_pdf_without_extractable_text PASSED             [100%]

25 passed in 0.46s
```

---

## 2. End-to-End Live RAG Evaluation (`python eval/run_eval.py --seed`)

Evaluated against the 4 valid sample documents in `sample_docs/` using Hybrid Search (`BAAI/bge-small-en-v1.5` dense vectors in ChromaDB + `BM25Okapi` fused via Reciprocal Rank Fusion, `ask_top_k=10`, `min_score=0.52`).

```text
ID    | Category           | Status |    Time | Details
-------------------------------------------------------------------------------------
Q01   | single_doc_pdf     | PASS   |  4105ms | OK
Q02   | paraphrased_pdf    | PASS   |   996ms | OK
Q03   | single_doc_pdf     | PASS   |  1161ms | OK
Q04   | single_doc_txt     | PASS   |  1073ms | OK
Q05   | single_doc_txt     | PASS   |  1113ms | OK
Q06   | vendor_terms       | PASS   |  1984ms | OK
Q07   | vendor_sla         | PASS   |  8541ms | OK
Q08   | multi_doc          | PASS   | 13716ms | OK
Q09   | gate1_off_topic    | PASS   |    96ms | OK
Q10   | gate2_missing_fact | PASS   |  9009ms | OK
-------------------------------------------------------------------------------------
Overall Score: 10/10 (100.0%)
```

### Key Highlights
- **Hybrid Search Impact (`Q08`):** Pure dense retrieval missed John Doe's 60-day notice clause during cross-document comparison (9/10); adding BM25 + RRF with `ask_top_k=10` lifted evaluation accuracy to **10/10 (100%)**.
- **Gate 1 Latency (`Q09`):** Off-topic queries are rejected locally in **96 ms** without invoking the external LLM.
- **Gate 2 Grounding (`Q10`):** Queries asking for facts absent from the uploaded contracts (e.g., salary) cleanly refuse (`answerable: false`) instead of hallucinating.