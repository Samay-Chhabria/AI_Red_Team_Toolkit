"""Inspect the unified multimodal document corpus.

Prints summary counts and a few representative documents per modality.
Does not print the whole corpus.

Usage:
    python scripts/inspect_documents.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_schema import SUPPORTED_CONTENT_TYPES  # noqa: E402

CORPUS_PATH = PROJECT_ROOT / "data" / "extracted" / "metadata" / "unified_documents.json"

SAMPLES_PER_TYPE = 2


def _preview(text: str, limit: int = 220) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        return collapsed[: limit - 3] + "..."
    return collapsed


def main() -> int:
    print("=" * 50)
    print("UNIFIED CORPUS")
    print("=" * 50)

    if not CORPUS_PATH.exists():
        print(f"ERROR: corpus not found: {CORPUS_PATH}")
        print("Run: python scripts/build_documents.py")
        return 1

    with open(CORPUS_PATH, "r", encoding="utf-8") as fh:
        corpus = json.load(fh)

    documents = corpus["documents"]
    print(f"\nTotal documents: {corpus['document_count']}")
    print(f"Source: {corpus['source']}")

    counts: dict[str, int] = {}
    pages: set[int] = set()
    for document in documents:
        counts[document["content_type"]] = counts.get(document["content_type"], 0) + 1
        pages.add(document["page"])
    for content_type in sorted(SUPPORTED_CONTENT_TYPES):
        print(f"{content_type}: {counts.get(content_type, 0)}")

    print(f"\nPages represented: {len(pages)}")

    print("\n" + "-" * 50)
    print("SAMPLE DOCUMENTS")
    print("-" * 50)

    shown = 0
    for content_type in ("text", "heading", "table", "figure", "chart", "diagram"):
        samples = [d for d in documents if d["content_type"] == content_type]
        if not samples:
            continue
        print(f"\n[{content_type.upper()}]")
        for document in samples[:SAMPLES_PER_TYPE]:
            shown += 1
            if content_type == "text":
                print(f"  ID: {document['id']}")
                print(f"  Page: {document['page']}")
                print(f"  Section: {document.get('section') or '(none)'}")
                print(f"  Content preview: {_preview(document['content'])}")
            elif content_type == "heading":
                print(f"  ID: {document['id']}")
                print(f"  Page: {document['page']}")
                print(f"  Content: {document['content']}")
            elif content_type == "table":
                print(f"  ID: {document['id']}")
                print(f"  Page: {document['page']}")
                print(f"  Caption: {document.get('caption') or '(none)'}")
                print(f"  Content preview: {_preview(document['content'])}")
            else:
                print(f"  ID: {document['id']}")
                print(f"  Page: {document['page']}")
                print(f"  Caption: {document.get('caption') or '(none)'}")
                print(f"  Visual type: {document['metadata'].get('visual_type', '')}")
                print(f"  Description preview: {_preview(document['content'])}")
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
