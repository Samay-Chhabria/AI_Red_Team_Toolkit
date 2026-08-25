"""CLI entry point for ingesting the paper into the vector store.

Future responsibility:
- Run the full ingest pipeline (extract, chunk, embed, store) from the CLI,
  e.g. ``python scripts/ingest.py``.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Ingestion is implemented in a later step.")


if __name__ == "__main__":
    main()
