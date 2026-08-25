"""Build the unified multimodal document corpus.

Loads ``extraction.json`` and ``visual_descriptions.json``, normalizes every
text / heading / table / figure into the shared :class:`MultimodalDocument`
schema, validates the result, and saves it to
``data/extracted/metadata/unified_documents.json``.

This stage makes no Gemini API calls and computes no embeddings.

Usage:
    python scripts/build_documents.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_builder import DocumentBuildError, build_documents  # noqa: E402
from src.document_schema import SUPPORTED_CONTENT_TYPES, UnifiedCorpus  # noqa: E402

METADATA_DIR = PROJECT_ROOT / "data" / "extracted" / "metadata"
EXTRACTION_PATH = METADATA_DIR / "extraction.json"
VISUAL_DESCRIPTIONS_PATH = METADATA_DIR / "visual_descriptions.json"
OUTPUT_PATH = METADATA_DIR / "unified_documents.json"

REQUIRED_FILES = {
    "extraction manifest": EXTRACTION_PATH,
    "visual descriptions": VISUAL_DESCRIPTIONS_PATH,
}


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    print("=" * 50)
    print("UNIFIED DOCUMENT BUILD")
    print("=" * 50)

    missing = [name for name, path in REQUIRED_FILES.items() if not path.exists()]
    if missing:
        for name in missing:
            print(f"ERROR: missing required file: {REQUIRED_FILES[name]}")
        return 1

    try:
        extraction_manifest = _load_json(EXTRACTION_PATH)
        visual_descriptions = _load_json(VISUAL_DESCRIPTIONS_PATH)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: failed to load input files: {exc}")
        return 1

    try:
        result = build_documents(extraction_manifest, visual_descriptions)
    except DocumentBuildError as exc:
        print(f"ERROR: {exc}")
        return 1

    source = extraction_manifest.get("source_name", "")
    print(f"\nSource:")
    print(f"{source}")

    counts: dict[str, int] = {}
    for document in result.documents:
        counts[document.content_type.value] = (
            counts.get(document.content_type.value, 0) + 1
        )

    print(f"\nDocuments created:")
    for document in result.documents:
        print(f"  {document.id}  ({document.content_type.value})")

    print(f"\nBy type:")
    for content_type in sorted(SUPPORTED_CONTENT_TYPES):
        print(f"  {content_type}: {counts.get(content_type, 0)}")

    print(f"\nDocuments with missing content:")
    if result.issues:
        for issue in result.issues:
            print(f"  ! {issue}")
    else:
        print("  (none)")

    corpus = UnifiedCorpus(
        source=source, document_count=len(result.documents), documents=result.documents
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(corpus.model_dump(mode="json"), fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"\nOutput:")
    print(f"{OUTPUT_PATH}")

    if result.issues:
        print("\nWARNING: one or more documents failed modality-specific validation.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
