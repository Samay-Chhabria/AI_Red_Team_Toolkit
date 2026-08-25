"""Inspect the embedded corpus.

Loads ``data/extracted/metadata/embedded_chunks.json``, validates it against the
:class:`src.embeddings.EmbeddedCorpus` schema, and prints a summary: model,
dimension, per-content-type counts, missing/invalid embeddings, a small sample
preview per modality, and a technical semantic sanity check (one text, one
table and one figure chunk sharing the same model/dimension).

Does not print full vectors, only a small preview.

Usage:
    python scripts/inspect_embeddings.py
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

EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "extracted" / "metadata" / "embedded_chunks.json"

CONTENT_TYPES = ("text", "heading", "table", "figure", "chart")


def _preview_vector(vector: list[float], limit: int = 6) -> str:
    shown = ", ".join(f"{value:.6f}" for value in vector[:limit])
    if len(vector) > limit:
        return f"[{shown}, ...] ({len(vector)} values)"
    return f"[{shown}]"


def _preview_text(text: str, limit: int = 120) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        return collapsed[: limit - 3] + "..."
    return collapsed


def _find(chunks: list[dict], content_type: str) -> dict | None:
    return next((c for c in chunks if c["content_type"] == content_type), None)


def _sanity_check(corpus: EmbeddedCorpus, chunks: list[dict]) -> None:
    """Technical check: text/table/figure share model, dimension and valid vectors."""
    print("SEMANTIC SANITY CHECK (technical, not a quality claim)")
    print("--------------------------------------------------")

    text = _find(chunks, "text")
    table = _find(chunks, "table")
    figure = _find(chunks, "figure")
    samples = [sample for sample in (text, table, figure) if sample is not None]

    if len(samples) < 3:
        print("  WARNING: not enough modalities embedded for a full sanity check.")
        return

    problems: list[str] = []
    for sample in samples:
        vector = sample["embedding"]
        if not isinstance(vector, list) or not vector:
            problems.append(f"{sample['id']}: embedding missing/empty")
        elif len(vector) != corpus.embedding_dimension:
            problems.append(
                f"{sample['id']}: dimension {len(vector)} != {corpus.embedding_dimension}"
            )
        elif not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in vector
        ):
            problems.append(f"{sample['id']}: non-numeric vector values")

    print(
        "  Same configured model for text, table and figure: "
        f"'{corpus.embedding_model}'"
    )
    print(
        "  Same dimension across text, table and figure: "
        f"{corpus.embedding_dimension}"
    )
    if problems:
        print("  FAILED:")
        for problem in problems:
            print(f"    ! {problem}")
    else:
        print("  PASSED (valid numeric vectors, consistent model and dimension).")
    print()


def main() -> int:
    print("=" * 50)
    print("EMBEDDING REPORT")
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

    chunks = corpus.chunks
    chunk_dicts = [chunk.model_dump(mode="json") for chunk in chunks]

    counts = Counter(chunk.content_type.value for chunk in chunks)

    missing: list[str] = []
    invalid: list[str] = []
    for chunk in chunks:
        vector = chunk.embedding
        if not vector:
            missing.append(chunk.id)
        elif not chunk.valid:
            invalid.append(chunk.id)

    print(f"\nModel: {corpus.embedding_model}")
    print(f"Dimension: {corpus.embedding_dimension}")
    print(f"Total chunks: {len(chunks)}")
    print("\nBy content type:")
    for content_type in CONTENT_TYPES:
        print(f"  {content_type}: {counts.get(content_type, 0)}")

    print(f"\nMissing embeddings: {len(missing)}")
    for chunk_id in missing:
        print(f"  ! {chunk_id}")
    print(f"Invalid embeddings: {len(invalid)}")
    for chunk_id in invalid:
        print(f"  ! {chunk_id}")

    print("\n" + "-" * 50)
    print("SAMPLE")
    print("-" * 50)

    for label, content_type in (("Text", "text"), ("Table", "table"), ("Figure", "figure")):
        sample = _find(chunk_dicts, content_type)
        if sample is None:
            print(f"\n[{label}] (no {content_type} chunks)")
            continue
        vector = sample["embedding"]
        print(f"\n[{label}]")
        print(f"ID: {sample['id']}")
        print(f"Embedding dimension: {len(vector)}")
        print(f"First few values: {_preview_vector(vector)}")
        print(f"Content preview: {_preview_text(sample['content'])}")

    print()
    _sanity_check(corpus, chunk_dicts)

    if missing or invalid:
        print("ERROR: embedded corpus has missing or invalid embeddings.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
