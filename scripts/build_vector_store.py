"""Build the shared multimodal FAISS vector store.

Reads ``data/extracted/metadata/embedded_chunks.json``, validates every
embedding, determines the dimension from the data, L2-normalizes all vectors,
and inserts ALL of them (text, headings, tables, figures, charts) into ONE
``faiss.IndexFlatIP`` index. The index, the position->chunk metadata mapping and
the store information are saved under ``data/vector_store/``.

The build is deterministic and idempotent: every run recreates the store from
``embedded_chunks.json`` from scratch, so re-running never appends duplicates.

Usage:
    python scripts/build_vector_store.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import EmbeddedCorpus  # noqa: E402
from src.vector_store import (  # noqa: E402
    CONTENT_TYPES,
    MultimodalVectorStore,
    VectorStoreError,
)

METADATA_DIR = PROJECT_ROOT / "data" / "extracted" / "metadata"
EMBEDDINGS_PATH = METADATA_DIR / "embedded_chunks.json"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"


def main() -> int:
    print("=" * 50)
    print("BUILDING MULTIMODAL VECTOR STORE")
    print("=" * 50)

    if not EMBEDDINGS_PATH.exists():
        print(f"\nERROR: embedded corpus not found: {EMBEDDINGS_PATH}")
        print("Run: python scripts/create_embeddings.py")
        return 1

    try:
        with open(EMBEDDINGS_PATH, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"\nERROR: failed to read embedded corpus: {exc}")
        return 1

    try:
        corpus = EmbeddedCorpus.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - surface schema failures
        print(f"\nERROR: embedded corpus failed validation: {exc}")
        return 1

    print(f"\nSource:")
    print(f"{EMBEDDINGS_PATH.name}")
    print(f"\nEmbedding model: {corpus.embedding_model}")
    print(f"Dimension: {corpus.embedding_dimension}")

    try:
        store = MultimodalVectorStore.build(
            corpus.chunks,
            source=corpus.source,
            embedding_model=corpus.embedding_model,
        )
    except VectorStoreError as exc:
        print(f"\nERROR: {exc}")
        return 1

    counts = Counter(chunk.content_type.value for chunk in corpus.chunks)
    print(f"\nVectors: {store.vector_count}")
    print("Content types:")
    for content_type in CONTENT_TYPES:
        print(f"  {content_type}: {counts.get(content_type, 0)}")

    print(f"\nIndex:")
    print(f"FAISS {store.index_type}")
    print(f"Similarity:")
    print(store.similarity_metric)

    try:
        store.save(VECTOR_STORE_DIR)
    except VectorStoreError as exc:
        print(f"\nERROR: failed to save vector store: {exc}")
        return 1

    print("\nSaved:")
    print(f"{VECTOR_STORE_DIR / 'index.faiss'}")
    print(f"{VECTOR_STORE_DIR / 'metadata.json'}")
    print(f"{VECTOR_STORE_DIR / 'store_info.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
