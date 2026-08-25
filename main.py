"""Application entry point for the multimodal RAG project.

Verifies the project is wired together correctly (all core modules import)
and that configuration can be resolved. Later this module will orchestrate
the full ingest -> retrieve -> generate pipeline.
"""

from __future__ import annotations

import importlib

from src.config import ConfigError, get_config

CORE_MODULES = (
    "src.config",
    "src.gemini_client",
    "src.pdf_processor",
    "src.vision_processor",
    "src.document_schema",
    "src.document_builder",
    "src.chunker",
    "src.embeddings",
    "src.vector_store",
    "src.retriever",
    "src.generator",
    "src.pipeline",
)


def main() -> None:
    print("Verifying project imports ...")
    for module in CORE_MODULES:
        importlib.import_module(module)
        print(f"  ok  {module}")

    print("Checking configuration ...")
    try:
        config = get_config()
    except ConfigError as exc:
        print(f"  note: {exc}")
    else:
        print("  ok  GEMINI_API_KEY is configured.")
        _ = config  # keep the resolved config available for future wiring

    print()
    print("Multimodal RAG project initialized successfully.")


if __name__ == "__main__":
    main()
