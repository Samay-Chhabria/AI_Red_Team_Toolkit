"""Inspect the chunked corpus.

Prints a summary and a few representative chunks per modality. Does not print
the complete corpus.

Usage:
    python scripts/inspect_chunks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CHUNKS_PATH = PROJECT_ROOT / "data" / "extracted" / "metadata" / "chunks.json"

#: ~characters per token used to convert lengths (same approximation as the chunker).
CHARS_PER_TOKEN = 4.0


def _preview(text: str, limit: int = 220) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        return collapsed[: limit - 3] + "..."
    return collapsed


def _find(chunks: list[dict], content_type: str, predicate) -> dict | None:
    return next(
        (c for c in chunks if c["content_type"] == content_type and predicate(c)),
        None,
    )


def _print_chunk(chunk: dict, label: str) -> None:
    print(f"  [{label}]")
    print(f"  ID: {chunk['id']}")
    print(f"  Type: {chunk['content_type']}")
    print(f"  Page: {chunk['page']}")
    section = chunk.get("section") or "(none)"
    subsection = chunk.get("subsection")
    if subsection:
        section = f"{section} / {subsection}"
    print(f"  Section: {section}")
    print(f"  Content preview: {_preview(chunk['content'])}")
    print()


def main() -> int:
    print("=" * 50)
    print("CHUNKING REPORT")
    print("=" * 50)

    if not CHUNKS_PATH.exists():
        print(f"ERROR: chunks not found: {CHUNKS_PATH}")
        print("Run: python scripts/create_chunks.py")
        return 1

    with open(CHUNKS_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    chunks = data["chunks"]
    counts: dict[str, int] = {}
    for chunk in chunks:
        counts[chunk["content_type"]] = counts.get(chunk["content_type"], 0) + 1

    text_chunks = [c for c in chunks if c["content_type"] == "text"]
    avg_chars = (
        round(sum(len(c["content"]) for c in text_chunks) / len(text_chunks))
        if text_chunks
        else 0
    )
    avg_tokens = round(avg_chars / CHARS_PER_TOKEN)

    print(f"\nTotal chunks: {len(chunks)}")
    print("\nBy type:")
    for content_type in ("text", "heading", "table", "figure", "chart"):
        print(f"  {content_type}: {counts.get(content_type, 0)}")
    print(f"\nAverage text chunk size:")
    print(f"  ~{avg_chars} characters (~{avg_tokens} tokens)")

    configuration = data.get("configuration", {})
    print("\nConfiguration:")
    print(f"  chunk size: {configuration.get('chunk_size', '?')}")
    print(f"  overlap: {configuration.get('chunk_overlap', '?')}")

    print("\n" + "-" * 50)
    print("SAMPLE CHUNKS")
    print("-" * 50)

    multi_head = _find(
        chunks,
        "text",
        lambda c: "Multi-Head Attention" in (c.get("subsection") or c.get("section") or ""),
    )
    if multi_head:
        _print_chunk(multi_head, "Text chunk from the Multi-Head Attention section")

    bleu_table = _find(chunks, "table", lambda c: "BLEU" in c["content"])
    if bleu_table:
        _print_chunk(bleu_table, "Table chunk containing BLEU/results")

    architecture_figure = _find(
        chunks,
        "figure",
        lambda c: "architecture" in (c.get("caption") or "").lower()
        or c.get("metadata", {}).get("visual_type") == "architecture_diagram",
    )
    if architecture_figure:
        _print_chunk(
            architecture_figure, "Transformer architecture figure chunk"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
