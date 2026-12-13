#!/usr/bin/env python3
"""Check which Gemini models work for YOUR API key (standard library only).

Usage (Windows cmd):   set GOOGLE_API_KEY=<your key>   then   python scripts/check_gemini.py
The key is read from the environment and never printed or stored.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

KEY = os.environ.get("GOOGLE_API_KEY", "")
BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
EMBEDDING = "gemini-embedding-001"
CHAT_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]


def post(path: str, body: dict) -> str:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": KEY, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30):
            return "WORKS"
    except urllib.error.HTTPError as exc:
        try:
            msg = json.loads(exc.read().decode()).get("error", {}).get("message", "")
        except ValueError:
            msg = ""
        return f"FAILS {exc.code} {msg[:100]}"
    except Exception as exc:  # noqa: BLE001
        return f"NETWORK {exc!r}"


if not KEY:
    raise SystemExit("GOOGLE_API_KEY is not set in this window.")
print(f"Key present (length {len(KEY)})")
print("embedding", EMBEDDING, "->",
      post(f"{EMBEDDING}:embedContent",
           {"model": f"models/{EMBEDDING}", "content": {"parts": [{"text": "hello"}]}}))
for name in CHAT_CANDIDATES:
    print("chat     ", name, "->",
          post(f"{name}:generateContent", {"contents": [{"parts": [{"text": "Say hi"}]}]}))
print("\nUse a WORKS chat model: set PY_LLM_MODEL=<name>, run build_workflow.py, or pick it in the UI.")
