"""Create retrieval chunks from the unified document corpus.

Reads ``data/extracted/metadata/unified_documents.json``, chunks every document
according to its modality (structure-aware text chunking; tables, figures and
charts kept intact), validates the result, and writes
``data/extracted/metadata/chunks.json``.

This stage makes no Gemini API calls and computes no embeddings.

Usage:
    python scripts/create_chunks.py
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

from src.chunk_schema import ChunksCorpus  # noqa: E402
from src.chunker import ChunkConfig, create_chunks  # noqa: E402
from src.config import get_config  # noqa: E402
from src.document_schema import UnifiedCorpus  # noqa: E402

METADATA_DIR = PROJECT_ROOT / "data" / "extracted" / "metadata"
UNIFIED_PATH = METADATA_DIR / "unified_documents.json"
OUTPUT_PATH = METADATA_DIR / "chunks.json"


def main() -> int:
    print("=" * 50)
    print("CHUNKING")
    print("=" * 50)

    if not UNIFIED_PATH.exists():
        print(f"ERROR: unified corpus not found: {UNIFIED_PATH}")
        print("Run: python scripts/build_documents.py")
        return 1

    try:
        with open(UNIFIED_PATH, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: failed to read unified corpus: {exc}")
        return 1

    try:
        corpus = UnifiedCorpus.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - surface schema failures
        print(f"ERROR: unified corpus failed validation: {exc}")
        return 1

    config = get_config()
    chunk_config = ChunkConfig(
        chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap
    )

    chunks = create_chunks(corpus.documents, chunk_config)

    problems: list[str] = []
    for chunk in chunks:
        problems.extend(chunk.issues())
    if problems:
        print(f"\nWARNING: {len(problems)} chunk validation problem(s):")
        for problem in problems:
            print(f"  ! {problem}")

    chunks_corpus = ChunksCorpus(
        source=corpus.source,
        chunk_count=len(chunks),
        configuration={
            "chunk_size": chunk_config.chunk_size,
            "chunk_overlap": chunk_config.chunk_overlap,
        },
        chunks=chunks,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(chunks_corpus.model_dump(mode="json"), fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    counts = Counter(chunk.content_type.value for chunk in chunks)
    text_chunks = [c for c in chunks if c.content_type.value == "text"]
    avg_chars = (
        round(sum(len(c.content) for c in text_chunks) / len(text_chunks))
        if text_chunks
        else 0
    )

    print(f"\nSource: {corpus.source}")
    print(f"Total chunks: {len(chunks)}")
    print("By type:")
    for content_type in ("text", "heading", "table", "figure", "chart"):
        print(f"  {content_type}: {counts.get(content_type, 0)}")
    print(f"Average text chunk size: ~{avg_chars} characters")

    print(f"\nOutput:")
    print(f"{OUTPUT_PATH}")

    if problems:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
