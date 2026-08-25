"""Generate Gemini visual descriptions for every extracted figure.

Loads the extraction manifest, sends each figure image to the Gemini vision
model, and saves structured descriptions to
``data/extracted/metadata/visual_descriptions.json``.

This is the ONLY stage that makes Gemini vision API calls. Everything after
this (document normalization, embeddings, retrieval) consumes the saved file.

Usage:
    python scripts/generate_visual_descriptions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ConfigError, get_config  # noqa: E402
from src.vision_processor import (  # noqa: E402
    VisualDescriptionError,
    build_visual_descriptions_manifest,
    describe_figures,
)

EXTRACTION_PATH = PROJECT_ROOT / "data" / "extracted" / "metadata" / "extraction.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "extracted" / "metadata" / "visual_descriptions.json"


def _load_manifest() -> dict:
    if not EXTRACTION_PATH.exists():
        raise FileNotFoundError(f"Extraction manifest not found: {EXTRACTION_PATH}")
    with open(EXTRACTION_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    print("=" * 50)
    print("VISUAL DESCRIPTION GENERATION")
    print("=" * 50)

    try:
        config = get_config()
        manifest = _load_manifest()
    except (ConfigError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1

    figures = manifest.get("figures", [])
    print(f"\nSource: {manifest.get('source_name', '')}")
    print(f"Figures found: {len(figures)}")

    model = config.vision_model or config.text_generation_model
    print(f"Vision model: {model}")

    print("\nDescribing figures ...")
    try:
        descriptions, errors = describe_figures(figures, model=model)
    except VisualDescriptionError as exc:
        print(f"ERROR: {exc}")
        return 1

    for desc in descriptions:
        print(f"  ok  {desc['figure_id']} ({desc['visual_type']})")

    for error in errors:
        print(f"  FAIL  {error}")

    if not descriptions:
        print("\nERROR: no figures could be described.")
        return 1

    output_manifest = build_visual_descriptions_manifest(
        manifest, descriptions, model=model
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(output_manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"\nDescriptions saved: {len(descriptions)}")
    print(f"Errors: {len(errors)}")
    print(f"Output: {OUTPUT_PATH}")

    if errors:
        print("\nWARNING: some figures failed and are NOT in the output.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
