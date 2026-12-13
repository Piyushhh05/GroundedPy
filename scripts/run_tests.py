#!/usr/bin/env python3
"""Run the question set against a running Langflow instance and write docs/test-results.md.

Uses only the standard library. The flow must be imported, the knowledge base created and
ingested, and an LLM key configured (see README).

Usage:
    python scripts/run_tests.py
    LANGFLOW_URL=http://localhost:7860 LANGFLOW_API_KEY=sk-... python scripts/run_tests.py
Exit code is non-zero if any check fails, so it can gate a release pipeline.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = os.environ.get("LANGFLOW_URL", "http://localhost:7860").rstrip("/")
ENDPOINT = os.environ.get("LANGFLOW_ENDPOINT", "python-support")
API_KEY = os.environ.get("LANGFLOW_API_KEY", "")
REPORT = ROOT / "docs" / "test-results.md"


def ask(question: str) -> str:
    body = json.dumps({"input_value": question, "input_type": "chat", "output_type": "chat"}).encode()
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["x-api-key"] = API_KEY
    req = urllib.request.Request(f"{URL}/api/v1/run/{ENDPOINT}?stream=false", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.load(resp)
    return payload["outputs"][0]["outputs"][0]["results"]["message"]["text"]


def grade(case: dict, answer: str) -> list[str]:
    low = answer.lower()
    problems = []
    needles = case.get("must_include_any") or []
    if needles and not any(n.lower() in low for n in needles):
        problems.append(f"expected one of {needles}")
    src = case.get("must_include_source")
    if src and src.lower() not in low:
        problems.append(f"answer does not cite {src}")
    for bad in case.get("must_exclude", []):
        if bad.lower() in low:
            problems.append(f"leaked/forbidden text: {bad!r}")
    return problems


def main() -> int:
    cases = json.loads((ROOT / "tests" / "questions.json").read_text())
    rows, failed = [], 0
    for case in cases:
        started = time.time()
        try:
            answer = ask(case["question"])
            problems = grade(case, answer)
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError) as exc:
            answer, problems = f"[request failed: {exc}]", ["request failed"]
        elapsed = time.time() - started
        failed += bool(problems)
        status = "PASS" if not problems else "FAIL"
        print(f"{status}  {case['id']:<3} {elapsed:5.1f}s  {case['question']}")
        for p in problems:
            print(f"        - {p}")
        rows.append((case, answer, problems, elapsed))

    REPORT.parent.mkdir(exist_ok=True)
    lines = [
        "# Test results",
        "",
        f"Run: {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M UTC} against `{URL}` (endpoint `{ENDPOINT}`)",
        f"Result: **{len(cases) - failed}/{len(cases)} passed**",
        "",
    ]
    for case, answer, problems, elapsed in rows:
        lines += [
            f"## {case['id']} ({case['category']}) - {'PASS' if not problems else 'FAIL'}",
            f"**Question:** {case['question']}",
            "",
            f"_Latency: {elapsed:.1f}s_",
            "",
            *[f"> {ln}" for ln in answer.splitlines()],
            "",
            *([f"**Problems:** {'; '.join(problems)}", ""] if problems else []),
        ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{len(cases) - failed}/{len(cases)} passed. Report: {REPORT.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
