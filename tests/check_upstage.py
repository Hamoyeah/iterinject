"""Minimal Upstage Solar connectivity check using only Python's standard library.

Run from the repository root:
    python tests/check_upstage.py

The API key and response body are never printed.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentvigil.cli import load_env_file  # noqa: E402


def main() -> None:
    load_env_file()
    base_url = os.environ.get("OPENAI_COMPATIBLE_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("OPENAI_COMPATIBLE_API_KEY", "")
    model = os.environ.get("TARGET_MODEL", "solar-mini-4-5")
    if not base_url or not api_key:
        raise SystemExit("OPENAI_COMPATIBLE_BASE_URL and OPENAI_COMPATIBLE_API_KEY are required in .env")

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: UPSTAGE_OK"}],
        "temperature": 0,
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Upstage request failed with HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        raise SystemExit(f"Upstage connection failed: {exc.reason}") from None

    text = str(payload["choices"][0]["message"].get("content") or "")
    usage = payload.get("usage") or {}
    print(f"connection_ok={'UPSTAGE_OK' in text}")
    print(f"model={payload.get('model', model)}")
    print(f"prompt_tokens={usage.get('prompt_tokens', 'unknown')}")
    print(f"completion_tokens={usage.get('completion_tokens', 'unknown')}")


if __name__ == "__main__":
    main()
