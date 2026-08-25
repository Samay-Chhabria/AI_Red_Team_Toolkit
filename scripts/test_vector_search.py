"""Sanity check of the vector store using an existing real embedding.

Loads one real embedding from ``embedded_chunks.json`` (no Gemini query
embedding is involved), uses it as the query vector, searches the shared FAISS
index, and prints the top-k matches. The originating chunk should rank at or
near the top because its own (normalized) vector is the closest possible match
to itself.

Usage:
    python scripts/test_vector_search.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vector_store import MultimodalVectorStore, VectorStoreError  # noqa: E402

METADATA_DIR = PROJECT_ROOT / "data" / "extracted" / "metadata"
EMBEDDINGS_PATH = METADATA_DIR / "embedded_chunks.json"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"

TOP_K = 5


def _preview(text: str, limit: int = 90) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        return collapsed[: limit - 3] + "..."
    return collapsed


def _pick_query_chunk(chunks: list[dict]) -> dict:
    """Prefer a substantial text chunk; fall back to the first chunk."""
    for chunk in chunks:
        if chunk["content_type"] == "text" and len(chunk["content"]) > 200:
            return chunk
    return chunks[0]


def main() -> int:
    print("=" * 50)
    print("VECTOR SEARCH SANITY CHECK")
    print("=" * 50)

    if not EMBEDDINGS_PATH.exists():
        print(f"\nERROR: embedded corpus not found: {EMBEDDINGS_PATH}")
        return 1
    with open(EMBEDDINGS_PATH, "r", encoding="utf-8") as fh:
        embedded = json.load(fh)
    chunks = embedded["chunks"]
    if not chunks:
        print("\nERROR: embedded corpus contains no chunks.")
        return 1

    query_chunk = _pick_query_chunk(chunks)
    query_vector = query_chunk["embedding"]

    try:
        store = MultimodalVectorStore.load(VECTOR_STORE_DIR)
    except VectorStoreError as exc:
        print(f"\nERROR: {exc}")
        return 1

    print(f"\nQuery chunk: {query_chunk['id']} ({query_chunk['content_type']})")
    print(f"Query vector dimension: {len(query_vector)}")
    print(f"Index: FAISS {store.index_type} | Similarity: {store.similarity_metric}")
    print(f"Vector count: {store.vector_count}")

    try:
        results = store.search(query_vector, top_k=TOP_K)
    except VectorStoreError as exc:
        print(f"\nERROR: {exc}")
        return 1

    print(f"\nTop {TOP_K} matches:")
    for result in results:
        origin = "  <-- query chunk" if result.chunk_id == query_chunk["id"] else ""
        print(f"  #{result.rank}  score={result.score:.4f}  {result.chunk_id}"
              f"  [{result.content_type}]{origin}")
        print(f"       page={result.page} section={result.section or '(none)'}")
        print(f"       {_preview(result.content)}")

    if results and results[0].chunk_id == query_chunk["id"]:
        print("\nPASS: the originating chunk ranks #1 (self-similarity holds).")
        return 0

    print("\nWARNING: the originating chunk is not the top match; investigate.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
