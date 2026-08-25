"""Gemini connectivity test.

Loads configuration, initializes the Gemini client, and sends a minimal
prompt to Gemini to verify the API key, SDK setup, and network connectivity.

The API key is read from configuration and is never printed or logged.

Usage:
    python scripts/test_gemini.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ConfigError, get_config  # noqa: E402
from src.gemini_client import GeminiClientError, generate_text  # noqa: E402

TEST_PROMPT = "Respond with exactly: Gemini connection successful."
EXPECTED_MARKER = "Gemini connection successful."


def main() -> int:
    print("1. Loading configuration ...")
    try:
        config = get_config()
    except ConfigError as exc:
        print(f"   ERROR: {exc}")
        return 1
    print("   Configuration loaded (API key present, not displayed).")

    print("2. Initializing Gemini client ...")
    print("3. Sending test prompt to Gemini ...")
    try:
        reply = generate_text(TEST_PROMPT, config=config)
    except GeminiClientError as exc:
        print(f"   ERROR: {exc}")
        return 1

    print("4. Gemini response:")
    print(f"   {reply}")

    if EXPECTED_MARKER in reply:
        print()
        print("SUCCESS: Gemini connection successful.")
        return 0

    print()
    print("WARNING: Gemini responded, but not with the expected text.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
