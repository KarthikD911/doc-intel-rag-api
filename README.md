# Document Intelligence & Semantic Search System

An AI-powered REST API that ingests unstructured business documents (PDF and TXT), extracts schema-validated JSON metadata using an LLM, indexes document chunks locally with semantic embeddings, and answers natural-language questions strictly grounded in the uploaded documents.

## Features

- **Document ingestion (PDF & TXT):** Validates extensions, file size limits, and `%PDF` magic bytes; parses per-page text with PyMuPDF and splits pages into overlapping chunks with exact page numbers.
- **Schema-enforced LLM extraction:** Extracts structured JSON metadata validated against Pydantic v2 schemas, cleans null-like strings (`"N/A"`, `"unknown"`, invalid dates), retries malformed replies with error feedback, and verifies extracted entity names against the source text.
- **Fault-tolerant best-effort ingestion:** Embeddings run locally (`BAAI/bge-small-en-v1.5`), so if the LLM API is down during upload, the document is still chunked, embedded, searchable, and recorded as `processed_without_metadata`.
- **Grounded RAG with 3-gate hallucination prevention:** Enforces a calibrated cosine similarity floor before calling the LLM, explicit model refusal when context is insufficient, and programmatic verbatim quote verification on every citation.
- **Document-level filtering:** Both `/search` and `/ask` accept an optional `document_ids` array to scope retrieval to specific uploaded documents.
- **Offline automated tests:** 22 deterministic `pytest` tests using dependency-injected fakes (`FakeLLM`, `FakeEmbedder`, ephemeral ChromaDB, and temporary SQLite).

---

## Architecture

Two linear pipelines with no agent loop required for core ingestion and QA:

```mermaid
flowchart LR
  subgraph Ingestion
    U[Upload PDF or TXT] --> V[Validate] --> P[Parse pages] --> C[Chunk per page]
    C --> E[Embed chunks] --> VS[(ChromaDB)]
    P --> X[LLM extraction + schema validation + grounding check] --> DB[(SQLite)]
  end
  subgraph Query
    Q[Question] --> QE[Embed query] --> R[Top-k retrieval + score floor]
    VS --> R --> G[LLM answers from context only] --> S[Verify citations] --> A[Answer + sources]
  end
```

---

## Setup & Running Locally

### 1. Create a virtual environment and install dependencies

Requires **Python 3.11+**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your LLM credentials:

```env
LLM_API_KEY=your_api_key_here
# Leave blank for OpenAI, or set an OpenAI-compatible endpoint (e.g. Groq or Gemini):
LLM_BASE_URL=[https://api.groq.com/openai/v1](https://api.groq.com/openai/v1)
LLM_MODEL=openai/gpt-oss-20b
LLM_JSON_MODE=true
MIN_SCORE=0.55
```

### 3. Start the API server

```bash
uvicorn app.main:app --reload --reload-dir app
```

- Server runs at `http://127.0.0.1:8000`
- Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`

### 4. Run the automated test suite (100% offline)

```bash
pytest -v
```

Latest verified test result: **`22 passed in 0.47s`** (no network calls, no API keys required).

---

## Example `curl` Calls

### Upload a document (`POST /documents/upload`)

```bash
curl -X POST "[http://127.0.0.1:8000/documents/upload](http://127.0.0.1:8000/documents/upload)" \
  -F "file=@sample_docs/employment_agreement_john.pdf"
```

### List all uploaded documents (`GET /documents`)

```bash
curl "[http://127.0.0.1:8000/documents](http://127.0.0.1:8000/documents)"
```

### Fetch metadata for one document (`GET /documents/{id}`)

```bash
curl "[http://127.0.0.1:8000/documents/](http://127.0.0.1:8000/documents/)<DOCUMENT_ID>"
```

### Semantic search (`POST /search`)

```bash
curl -X POST "[http://127.0.0.1:8000/search](http://127.0.0.1:8000/search)" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How long must I give before resigning?",
    "top_k": 5
  }'
```

### Semantic search with document-level filtering

```bash
curl -X POST "[http://127.0.0.1:8000/search](http://127.0.0.1:8000/search)" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "payment terms and late fee",
    "top_k": 3,
    "document_ids": ["<VENDOR_DOC_ID>"]
  }'
```

### Grounded question answering (`POST /ask`)

```bash
curl -X POST "[http://127.0.0.1:8000/ask](http://127.0.0.1:8000/ask)" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Compare the notice periods across the uploaded employment agreements."
  }'
```

---

## API Summary

Full request/response schemas and interactive testing are available at **`/docs`** (Swagger UI).

| Method & Path | Description | Success Status |
| :--- | :--- | :---: |
| `POST /documents/upload` | Upload PDF/TXT, chunk, embed, extract metadata, persist | `201 Created` |
| `GET /documents` | List all uploaded documents (newest first) | `200 OK` |
| `GET /documents/{id}` | Retrieve one document record and extracted JSON metadata | `200 OK` (`404` if missing) |
| `POST /search` | Cosine semantic search with `min_score` filter and optional `document_ids` | `200 OK` |
| `POST /ask` | 3-gate grounded RAG QA returning answer, `answerable` flag, and verified citations | `200 OK` (`503` if LLM unavailable) |

All custom domain errors return a uniform JSON shape: `{"error": "<ErrorClass>", "detail": "<message>"}` (`413`, `415`, `422`, `404`, `502`, `503`).

---

## External Services Used

- **LLM API (1 external service):** Accessed through the standard `openai` Python SDK with configurable `LLM_BASE_URL` and `LLM_MODEL`. Tested on a **free-tier** OpenAI-compatible API (e.g., Groq free tier with `openai/gpt-oss-20b` / Google AI Studio Gemini free tier); switching to OpenAI or any compatible provider requires only a `.env` change.
- **Embeddings (Local, zero external API calls):** `BAAI/bge-small-en-v1.5` runs completely locally via `sentence-transformers` (weights cached on disk after first download).

---

## Design Choices

- **Why no LangChain, LlamaIndex, or LangGraph:** The critical requirements here are explicit control over JSON schema validation, retry feedback loops, skipping the LLM when retrieval scores fall below a floor, graceful degradation on LLM outages, and verbatim citation verification. A thin explicit implementation using plain libraries keeps every failure mode visible, debuggable, and testable line by line.
- **Why local embeddings:** Running `BAAI/bge-small-en-v1.5` locally eliminates embedding API costs/latency and keeps ingestion and `/search` operational even during an LLM provider outage.
- **Why ChromaDB + SQLite:** Each store handles what it is best at. ChromaDB performs persistent cosine vector search with metadata filtering (`doc_id`), while SQLite provides zero-setup primary-key lookups (`GET /documents/{id}`) and ordered listings (`GET /documents`). If SQLite persistence fails during upload, newly added vectors are deleted from ChromaDB to prevent orphans.
- **Why extraction is best-effort:** Document searchability should not be blocked by transient LLM outages or rate limits. Indexing happens first; if extraction fails with `LLMUnavailableError` or `LLMResponseError`, the document is saved with `status="processed_without_metadata"` and a warning so search works immediately.
- **Dependency injection & sync routes:** `LLMClient`, `Embedder`, `VectorStore`, and `MetadataDB` are injected via constructors and wired in `app/services.py`. Route handlers use plain `def` (not `async def`) so blocking embedding inference and HTTP SDK calls execute safely in FastAPI's threadpool without stalling the event loop.

---

## Technical Explanations

### 1. Embedding Model Choice

Selected **`BAAI/bge-small-en-v1.5`** via `sentence-transformers`:
- **Quality-to-size ratio:** 384-dimensional normalized vectors with strong English retrieval accuracy for business contracts while requiring only ~130 MB of disk/RAM and running fast on CPU/Apple Silicon.
- **Asymmetric query prefix:** Per BGE model guidance, queries are prefixed with `"Represent this sentence for searching relevant passages: "`, while document chunks are embedded without any prefix.
- **Trade-offs:** Optimized primarily for English text and capped at a 512-token input window (which aligns comfortably with our 800-character chunk size).

### 2. How Chunking Works

One embedding vector should represent one coherent topic rather than an entire multi-clause page or a tiny fragment without context:
- **Per-page chunking:** Each PDF page is chunked independently so every chunk retains an exact 1-based page number for citations (TXT files use `page=None`).
- **Hierarchical splitting:** Text is split on blank lines into paragraphs (`\n\s*\n`), collapsing internal whitespace. Paragraphs exceeding `chunk_size` (800 characters) split on sentence boundaries (`[.!?]\s+`), with a hard character slice fallback for unpunctuated blocks.
- **Greedy packing with word-boundary overlap:** Units are packed up to `800` characters. Each subsequent chunk begins with the trailing `150` characters (`chunk_overlap`) of the previous chunk, trimmed forward to the next word boundary so chunks never start mid-word.
- **Documented trade-off:** Because pages are chunked separately, a single sentence spanning across a page break is split at the page boundary in exchange for exact, unambiguous page citations.

### 3. How Retrieval Relevance Is Determined & Calibrated

1. The query is embedded with the BGE query prefix and L2-normalized.
2. ChromaDB searches the cosine HNSW index (`hnsw:space: cosine`) for the `top_k` nearest chunks (`5` for `/search`, `6` for `/ask`, optionally filtered by `document_ids`).
3. Chroma's cosine distance is converted to similarity via `score = round(1.0 - distance, 4)`.
4. Any hit below `min_score` is discarded.

**Observed calibration on `sample_docs/` (`BAAI/bge-small-en-v1.5`):**

| Query Type | Query | Top-1 Cosine Score |
| :--- | :--- | :---: |
| Relevant | What is John Doe's notice period? | `0.6439` |
| Relevant | How long must I give before resigning? | `0.6875` |
| Relevant | Compare the notice periods across the employment agreements | `0.7061` |
| Relevant | Who owns intellectual property created during employment? | `0.7410` |
| Relevant | What are the delivery obligations for hardware orders? | `0.7694` |
| Relevant | What are the payment terms and late fee in the vendor contract? | `0.7941` |
| Irrelevant | What is the capital city of Brazil? | `0.4291` |
| Irrelevant | What is the recipe for masala dosa? | `0.4489` |
| Irrelevant | Best budget mirrorless camera for wildlife photography | `0.4741` |
| Irrelevant | Who won the 2022 FIFA World Cup? | `0.4780` |
| Irrelevant | How do I configure Docker Compose for Redis? | `0.4916` |

- **Relevant range:** `0.6439 – 0.7941`
- **Irrelevant range:** `0.4291 – 0.4916`
- **Calibrated `MIN_SCORE`:** **`0.55`** (clean margin above irrelevant noise and below relevant paraphrased queries).

### 4. How Hallucinations Are Handled

Eight layers across extraction and QA work together to prevent unsupported claims:
1. **Deterministic decoding:** All LLM calls run at `temperature=0`.
2. **Context-only prompts:** Both extraction and `/ask` system prompts forbid outside knowledge, guessing, or inference, and require reporting contradictions in `inconsistencies`.
3. **Gate 1 — Pre-LLM similarity floor:** If no retrieved chunk meets `min_score` (`0.55`), `/ask` returns the refusal message immediately without calling the LLM.
4. **Nullable extraction schema:** Every field in `ExtractedInfo` accepts `null` (or `[]`), so missing information is always valid.
5. **Pydantic v2 sanitization:** Validators convert `"N/A"`, `"none"`, `"unknown"`, and invalid non-ISO dates to `None`, and coerce `None` list fields to `[]`.
6. **Programmatic entity grounding:** Extracted `company_name` and `employee_name` are normalized and verified as substrings of the source document text; ungrounded names are discarded (`None`) with a warning.
7. **Gate 2 — Model refusal:** If retrieved chunks pass similarity but do not actually answer the question, the LLM returns `answerable: false` and `/ask` returns the standard refusal.
8. **Gate 3 — Citation & verbatim quote verification:** Invalid/out-of-range source numbers are dropped. Each quoted snippet is normalized and verified as a substring of its cited chunk (`quote_verified: true/false`); unverified quotes fall back to the first 300 characters of the real chunk. If zero valid citations remain, `/ask` refuses.

### 5. Limitations

- **No OCR for scanned PDFs:** Image-only PDFs return `422 EmptyDocumentError`.
- **Long-document truncation during extraction:** Documents over 20,000 characters send the first 15,000 and last 5,000 characters to the extraction LLM, so metadata buried strictly in the middle of a very long document could be missed (all pages are still chunked and indexed for search/QA).
- **Vector-only retrieval:** Pure dense semantic search can underperform on exact-token lookups such as bare clause numbers or SKU codes (would benefit from BM25 hybrid search).
- **Synchronous ingestion:** Large uploads block the request until chunking, embedding, and extraction finish.
- **Name-only grounding check:** Programmatic substring verification during extraction currently checks `company_name` and `employee_name`, not free-text fields like `summary` or `key_responsibilities`.
- **Page-boundary sentence splits:** Sentences spanning two PDF pages are split at the page boundary to preserve exact per-page citations.
- **No authentication or multi-tenancy:** Endpoints are open for local/demo usage.
- **No duplicate-upload detection:** Re-uploading the same file creates a new document ID and duplicate vectors.
- **Logical fidelity of quotes:** Verbatim quote verification proves the quote exists in the chunk, not that the LLM's logical conclusion drawn from that quote is infallible.

---

## Evaluation Scenario Map

| # | Evaluation Scenario | Proof / How to Demonstrate |
| :-: | :--- | :--- |
| 1 | Upload two documents, retrieve metadata | `test_upload_and_retrieve_metadata`, `test_two_uploads_both_retrievable`; Swagger upload of `employment_agreement_john.pdf` & `vendor_contract.txt` |
| 2 | Answer exists in document | `test_ask_answerable_with_verified_source`; `/ask` `"What is John Doe's notice period?"` |
| 3 | Answer not in documents | `test_ask_no_relevant_results_skips_llm` (Gate 1); also demo `"What is John Doe's annual salary?"` against `employment_agreement_john.pdf` to show Gate 2 |
| 4 | Retrieval across multiple documents | `test_ask_multi_document_comparison`; `/ask` `"Compare the notice periods of John Doe and Priya Sharma"` |
| 5 | Same question, different wording | `test_search_different_wording_returns_results`; calibration demo: `"What is John Doe's notice period?"` (`0.6439`) vs `"How long must I give before resigning?"` (`0.6875`) |
| 6 | Incomplete or inconsistent document | `test_inconsistent_document_metadata`; upload `sample_docs/inconsistent_agreement.txt` (`notice_period: null`, `effective_date: null`, conflict in `inconsistencies`) |
| 7 | LLM API failure | `test_llm_unavailable_during_upload_still_searchable` (`201 processed_without_metadata` + `/search` works) and `test_llm_unavailable_during_ask_returns_503` (`503`) |
| 8 | Valid source references | `test_ask_answerable_with_verified_source` & `test_fabricated_quote_falls_back_to_real_chunk` (`quote_verified`, `chunk_id` prefix, PDF `page`) |

## Test & Evaluation Results

- **Offline Unit & API Integration Tests (`pytest -v`):** **25/25 passed** in `0.46s`
- **End-to-End Live RAG Evaluation (`python eval/run_eval.py --seed`):** **10/10 (100.0%)**
  - Single-document PDF/TXT & paraphrased queries (`Q01`–`Q07`): **7/7 PASS**
  - Cross-document comparison via Hybrid Search (`Q08`): **PASS**
  - Gate 1 off-topic local refusal (`Q09`): **PASS (`96 ms`, zero LLM calls)**
  - Gate 2 missing-fact refusal (`Q10`): **PASS**

Full test outputs are recorded in [`TEST_RESULTS.md`](./TEST_RESULTS.md).