import argparse
import json
from pathlib import Path
import sys
import re
import time

import httpx

SAMPLE_DOCS_TO_SEED = [
    "employment_agreement_john.pdf",
    "employment_agreement_priya.txt",
    "vendor_contract.txt",
    "inconsistent_agreement.txt",
]


def _normalize_for_match(text: str) -> str:
    # Collapse all Unicode whitespace (including narrow no-break spaces like '1.5\u202f%')
    text = re.sub(r"\s+", " ", text.lower())
    # Remove space immediately before '%' so '1.5 %' matches '1.5%'
    text = re.sub(r"\s+%", "%", text)
    return text.strip()


def _substring_matched(answer: str, pattern: str) -> bool:
    """Support '|' alternatives (e.g. '60|sixty') matched case-insensitively."""
    norm_answer = _normalize_for_match(answer)
    alternatives = [
        _normalize_for_match(alt) for alt in pattern.split("|") if alt.strip()
    ]
    return any(alt in norm_answer for alt in alternatives)


def ensure_sample_docs_uploaded(
    client: httpx.Client, sample_dir: Path, delay_s: float
) -> None:
    """Upload missing valid sample documents so eval can run against a clean DB."""
    existing_res = client.get("/documents")
    existing_res.raise_for_status()
    existing_names = {doc["name"] for doc in existing_res.json()}

    for filename in SAMPLE_DOCS_TO_SEED:
        if filename in existing_names:
            continue
        file_path = sample_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing sample document: {file_path}")

        print(f"Uploading missing sample doc: {filename} ...")
        mime = "application/pdf" if filename.endswith(".pdf") else "text/plain"
        with file_path.open("rb") as fh:
            res = client.post(
                "/documents/upload",
                files={"file": (filename, fh, mime)},
            )
            res.raise_for_status()
        if delay_s > 0:
            time.sleep(delay_s)


def evaluate_case(client: httpx.Client, case: dict) -> dict:
    start = time.perf_counter()
    res = client.post("/ask", json={"query": case["question"]})
    elapsed_ms = int((time.perf_counter() - start) * 1000)

    if res.status_code != 200:
        return {
            "id": case["id"],
            "category": case["category"],
            "passed": False,
            "ms": elapsed_ms,
            "reason": f"HTTP {res.status_code}: {res.text[:120]}",
            "answer": "",
        }

    body = res.json()
    answer = body.get("answer", "")
    answerable = bool(body.get("answerable", False))
    returned_sources = {s["document_name"] for s in body.get("sources", [])}

    reasons: list[str] = []

    # 1. Check answerable flag
    if answerable != case["expected_answerable"]:
        reasons.append(
            f"answerable={answerable} (expected {case['expected_answerable']})"
        )

    # 2. Check expected substrings
    for pattern in case["expected_substrings"]:
        if not _substring_matched(answer, pattern):
            reasons.append(f"missing '{pattern}'")

    # 3. Check expected sources
    expected_sources = set(case["expected_sources"])
    if case["expected_answerable"]:
        missing_sources = expected_sources - returned_sources
        if missing_sources:
            reasons.append(f"missing source(s) {sorted(missing_sources)}")
    else:
        if returned_sources:
            reasons.append(f"expected no sources, got {sorted(returned_sources)}")

    return {
        "id": case["id"],
        "category": case["category"],
        "passed": len(reasons) == 0,
        "ms": elapsed_ms,
        "reason": "; ".join(reasons) if reasons else "OK",
        "answer": answer,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the 10-question RAG evaluation suite against /ask."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Running FastAPI server base URL.",
    )
    parser.add_argument(
        "--questions",
        default="eval/questions.json",
        help="Path to evaluation questions JSON file.",
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Automatically upload missing sample_docs/ before evaluating.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.0,
        help="Seconds to pause between API calls (avoids free-tier rate limits).",
    )
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))

    with httpx.Client(base_url=args.base_url, timeout=60.0) as client:
        if args.seed:
            ensure_sample_docs_uploaded(client, Path("sample_docs"), args.delay)

        results: list[dict] = []
        for idx, case in enumerate(questions):
            results.append(evaluate_case(client, case))
            if args.delay > 0 and idx < len(questions) - 1:
                time.sleep(args.delay)

    # Print formatted pass/fail table
    header = f"{'ID':<5} | {'Category':<18} | {'Status':<6} | {'Time':>7} | Details"
    print("\n" + header)
    print("-" * len(header) + "-" * 30)
    for row in results:
        status_str = "PASS" if row["passed"] else "FAIL"
        print(
            f"{row['id']:<5} | {row['category']:<18} | {status_str:<6} | "
            f"{row['ms']:>5}ms | {row['reason']}"
        )

    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)
    pct = (passed_count / total * 100.0) if total else 0.0
    print("-" * (len(header) + 30))
    print(f"Overall Score: {passed_count}/{total} ({pct:.1f}%)\n")

    # Show failed answers for quick debugging
    failures = [r for r in results if not r["passed"]]
    if failures:
        print("Failed case answers:")
        for row in failures:
            print(f"  [{row['id']}] {row['answer']}")

    return 0 if passed_count == total else 1


if __name__ == "__main__":
    sys.exit(main())