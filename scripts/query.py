"""CLI entry point for asking questions against the ingested paper.

Future responsibility:
- Accept a user query, run retrieval, and print a grounded answer with
  citations, e.g. ``python scripts/query.py "What is multi-head attention?"``.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Querying is implemented in a later step.")


if __name__ == "__main__":
    main()
