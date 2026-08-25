"""Inspect the shared multimodal vector store.

Loads and validates ``data/vector_store/`` (index.faiss, metadata.json,
store_info.json) and prints a report: index type, vector count, dimension,
similarity metric, per-content-type counts, metadata entry count and a
PASS/FAIL validation verdict.

Usage:
    python scripts/inspect_vector_store.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vector_store import CONTENT_TYPES, MultimodalVectorStore, VectorStoreError  # noqa: E402

VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"


def main() -> int:
    print("=" * 50)
    print("VECTOR STORE REPORT")
    print("=" * 50)

    try:
        store = MultimodalVectorStore.load(VECTOR_STORE_DIR)
    except VectorStoreError as exc:
        print(f"\nERROR: {exc}")
        return 1

    content_types = store.content_types

    print(f"\nIndex type: {store.index_type}")
    print(f"Vector count: {store.vector_count}")
    print(f"Dimension: {store.dimension}")
    print(f"Similarity: {store.similarity_metric}")
    print(f"Embedding model: {store.embedding_model}")
    print(f"Source: {store.source}")
    print("\nContent types:")
    for content_type in CONTENT_TYPES:
        print(f"  {content_type}: {content_types.get(content_type, 0)}")

    print(f"\nMetadata entries: {len(store.metadata)}")

    problems: list[str] = []
    if store.vector_count == 0:
        problems.append("index is empty")
    for content_type in CONTENT_TYPES:
        if content_types.get(content_type, 0) == 0:
            print(f"\nWARNING: no vectors for content type '{content_type}'.")
    if len(store.metadata) != store.vector_count:
        problems.append("metadata count does not match vector count")

    if problems:
        print("\nValidation: FAIL")
        for problem in problems:
            print(f"  ! {problem}")
        return 1

    print("\nValidation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
