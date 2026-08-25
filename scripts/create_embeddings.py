"""Generate Gemini embeddings for every retrieval chunk.

Reads ``data/extracted/metadata/chunks.json``, embeds every chunk (text,
heading, table, figure and chart) through the single shared
:class:`src.embeddings.EmbeddingService`, preserves all chunk metadata, and
writes ``data/extracted/metadata/embedded_chunks.json``.

The run is resumable: embeddings already saved for the same chunk id AND the
same embedding model are reused. ``--force`` regenerates everything.

Usage:
    python scripts/create_embeddings.py [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunk_schema import ChunksCorpus  # noqa: E402
from src.config import ConfigError, get_config  # noqa: E402
from src.embeddings import (  # noqa: E402
    EmbeddedChunk,
    EmbeddedCorpus,
    EmbeddingError,
    EmbeddingService,
    load_embedded_corpus,
    reusable_embeddings,
)

METADATA_DIR = PROJECT_ROOT / "data" / "extracted" / "metadata"
CHUNKS_PATH = METADATA_DIR / "chunks.json"
OUTPUT_PATH = METADATA_DIR / "embedded_chunks.json"

#: All supported content types, in a stable display order.
CONTENT_TYPES = ("text", "heading", "table", "figure", "chart")


def _preview(text: str, limit: int = 60) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        return collapsed[: limit - 3] + "..."
    return collapsed


def _write_corpus(
    path: Path,
    *,
    source: str,
    model: str,
    dimension: int,
    embedded: list[dict],
) -> None:
    corpus = EmbeddedCorpus(
        source=source,
        embedding_model=model,
        embedding_dimension=dimension,
        chunk_count=len(embedded),
        chunks=[EmbeddedChunk.model_validate(item) for item in embedded],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(corpus.model_dump(mode="json"), fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="regenerate all embeddings, ignoring existing ones",
    )
    args = parser.parse_args(argv)

    print("=" * 50)
    print("GEMINI EMBEDDING GENERATION")
    print("=" * 50)

    if not CHUNKS_PATH.exists():
        print(f"\nERROR: chunks not found: {CHUNKS_PATH}")
        print("Run: python scripts/create_chunks.py")
        return 1

    try:
        with open(CHUNKS_PATH, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"\nERROR: failed to read chunks: {exc}")
        return 1

    try:
        corpus = ChunksCorpus.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - surface schema failures
        print(f"\nERROR: chunks failed validation: {exc}")
        return 1

    try:
        config = get_config()
    except ConfigError as exc:
        print(f"\nERROR: {exc}")
        return 1

    chunks = corpus.chunks
    model = config.embedding_model
    task_type = config.embedding_task_type
    batch_size = config.embedding_batch_size

    print(f"\nChunks found: {len(chunks)}")
    print(f"Embedding model: {model}")
    if task_type:
        print(f"Task type: {task_type}")
    print(f"Batch size: {batch_size}")

    # --- Resumability: reuse existing embeddings for the same model.
    existing = load_embedded_corpus(OUTPUT_PATH)
    reuse: dict[str, list[float]] = {}
    if existing is not None:
        if existing.embedding_model != model:
            print(
                f"\nWARNING: existing embeddings were created with "
                f"'{existing.embedding_model}', but '{model}' is configured."
            )
            print("         They will NOT be reused; regenerating all embeddings.")
        elif args.force:
            print("\nWARNING: --force requested; regenerating all embeddings.")
        else:
            reuse = reusable_embeddings(existing, model)
            print(f"\nReusing {len(reuse)} existing embedding(s) for the same model.")

    missing = [chunk for chunk in chunks if chunk.id not in reuse]
    print(f"\nTo embed: {len(missing)}")

    if not missing and reuse:
        print("\nNothing to embed; all chunks already embedded.")
        dimension = _dimension_of(reuse)
        embedded = _merged_entries(chunks, reuse)
        _write_corpus(
            OUTPUT_PATH,
            source=corpus.source,
            model=model,
            dimension=dimension,
            embedded=embedded,
        )
        _print_summary(chunks, reuse, {}, dimension=dimension, reused=len(reuse))
        print(f"\nOutput:")
        print(f"{OUTPUT_PATH}")
        return 0

    service = EmbeddingService(config=config)

    vectors_by_id: dict[str, list[float]] = dict(reuse)
    failed: list[tuple[str, str]] = []
    dimension = _dimension_of(reuse)

    total = len(missing)
    print("\nProcessing:")
    for start in range(0, total, batch_size):
        batch = missing[start : start + batch_size]
        texts = [chunk.content for chunk in batch]
        try:
            result = service.embed_documents(texts)
        except EmbeddingError as exc:
            print(f"  [{start + 1}/{total}] FATAL batch error: {exc}")
            failed.extend((chunk.id, str(exc)) for chunk in batch)
            continue

        failed_by_index = dict(result.failed)
        for position, (chunk, vector) in enumerate(zip(batch, result.embeddings)):
            if vector is None:
                reason = failed_by_index.get(position, "unknown embedding failure")
                failed.append((chunk.id, reason))
                continue
            if dimension is None:
                dimension = len(vector)
            elif len(vector) != dimension:
                print(
                    f"\nFATAL: chunk {chunk.id!r} has dimension {len(vector)}, "
                    f"expected {dimension}. Stopping."
                )
                return 1
            vectors_by_id[chunk.id] = vector

        checkpoint = _merged_entries(chunks, vectors_by_id)
        if checkpoint:
            _write_corpus(
                OUTPUT_PATH,
                source=corpus.source,
                model=model,
                dimension=dimension,
                embedded=checkpoint,
            )
        print(f"  [{start + len(batch)}/{total}] embedded {len(batch)} chunk(s); "
              f"{len(failed)} failed so far")

    # --- Final write and summary.
    embedded_entries = _merged_entries(chunks, vectors_by_id)
    if dimension is not None and embedded_entries:
        _write_corpus(
            OUTPUT_PATH,
            source=corpus.source,
            model=model,
            dimension=dimension,
            embedded=embedded_entries,
        )

    print("\nCompleted.")
    print(f"Successful: {len(vectors_by_id)}")
    print(f"Failed: {len(failed)}")
    if dimension is not None:
        print(f"Embedding dimension: {dimension}")
    else:
        print("Embedding dimension: (none embedded)")
    print(f"Reused: {len(reuse)}")
    print(f"\nOutput:")
    print(f"{OUTPUT_PATH}")

    for chunk_id, reason in failed:
        print(f"  ! failed {chunk_id}: {_preview(reason, 200)}")

    _print_summary(
        chunks,
        vectors_by_id,
        failed,
        dimension=dimension,
        reused=len(reuse),
    )

    if failed:
        print("\nERROR: some chunks could not be embedded (see above).")
        return 1
    if dimension is None:
        print("\nERROR: no embeddings were generated.")
        return 1
    return 0


def _dimension_of(vectors: dict[str, list[float]]) -> int | None:
    for vector in vectors.values():
        return len(vector)
    return None


def _merged_entries(
    chunks: list, vectors_by_id: dict[str, list[float]]
) -> list[dict]:
    """Rebuild corpus entries in source order for the currently known vectors."""
    entries: list[dict] = []
    for chunk in chunks:
        vector = vectors_by_id.get(chunk.id)
        if vector is None:
            continue
        item = chunk.model_dump(mode="json")
        item["embedding"] = vector
        entries.append(item)
    return entries


def _print_summary(
    chunks: list,
    vectors_by_id: dict[str, list[float]],
    failed: list[tuple[str, str]],
    *,
    dimension: int | None,
    reused: int,
) -> None:
    totals = Counter(chunk.content_type.value for chunk in chunks)
    embedded = Counter(
        chunk.content_type.value for chunk in chunks if chunk.id in vectors_by_id
    )
    print("\nBy content type:")
    for content_type in CONTENT_TYPES:
        total = totals.get(content_type, 0)
        done = embedded.get(content_type, 0)
        status = "OK" if total and done == total else ("--" if total == 0 else "MISSING")
        print(f"  {content_type}: total = {total}, embedded = {done}  [{status}]")

    missing_types = [
        content_type
        for content_type in CONTENT_TYPES
        if totals.get(content_type, 0) > 0 and embedded.get(content_type, 0) == 0
    ]
    if missing_types:
        print(
            f"\nWARNING: no embeddings for content type(s): {', '.join(missing_types)}. "
            "Investigate before marking this stage complete."
        )

    if dimension is not None:
        bad = [
            chunk.id
            for chunk in chunks
            if chunk.id in vectors_by_id
            and len(vectors_by_id[chunk.id]) != dimension
        ]
        if bad:
            print(f"\nFATAL: dimension mismatch for chunks: {', '.join(bad)}")


if __name__ == "__main__":
    raise SystemExit(main())
