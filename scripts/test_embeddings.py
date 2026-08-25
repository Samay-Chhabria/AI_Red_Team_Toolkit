"""Integration test for the real Gemini embedding API.

Loads configuration, initializes the embedding service, and embeds a short
sample sentence with the real Gemini API. This makes a real API call and is
intentionally NOT part of the unit-test suite.

The API key is read from configuration and is never printed or logged.

Usage:
    python scripts/test_embeddings.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ConfigError, get_config  # noqa: E402
from src.embeddings import EmbeddingError, EmbeddingService  # noqa: E402

SAMPLE = (
    "The Transformer uses self-attention to model dependencies between all "
    "positions of a sequence in constant time."
)


def main() -> int:
    print("1. Loading configuration ...")
    try:
        config = get_config()
    except ConfigError as exc:
        print(f"   ERROR: {exc}")
        return 1
    print("   Configuration loaded (API key present, not displayed).")

    print("2. Initializing embedding service ...")
    try:
        service = EmbeddingService(config=config)
    except EmbeddingError as exc:
        print(f"   ERROR: {exc}")
        return 1
    print(f"   Model: {service.model}")
    if service.task_type:
        print(f"   Task type: {service.task_type}")

    print("3. Embedding sample sentence ...")
    try:
        vector = service.embed_text(SAMPLE)
    except EmbeddingError as exc:
        print(f"   ERROR: {exc}")
        return 1

    print("\n4. Result:")
    print(f"   Model: {service.model}")
    print(f"   Dimension: {len(vector)}")
    print(f"   First few values: {[round(v, 6) for v in vector[:5]]}")

    valid = (
        isinstance(vector, list)
        and bool(vector)
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vector)
    )
    if valid:
        print("\nSUCCESS: Gemini embedding API works.")
        return 0
    print("\nERROR: returned vector is not a valid numeric vector.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
