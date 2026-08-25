"""Unit tests for the unified document builder.

These tests never call the Gemini API and never touch the real extraction
output; they feed synthetic manifests straight into
:func:`src.document_builder.build_documents`.

Run with:
    python -m unittest tests.test_document_builder -v
"""

from __future__ import annotations

import unittest

from src.document_builder import (
    DocumentBuildError,
    build_documents,
)
from src.document_schema import (
    BuildResult,
    ContentType,
    MultimodalDocument,
    UnifiedCorpus,
)


def _fake_manifest() -> dict:
    """A minimal manifest covering every modality."""
    return {
        "schema_version": 1,
        "source_pdf": "data/paper/paper.pdf",
        "source_name": "paper.pdf",
        "document": {"title": "Test Paper", "authors": ["A. Author"], "page_count": 1},
        "pages": [
            {
                "page": 1,
                "text": "Body text introducing the key idea.",
                "headings": [
                    {
                        "page": 1,
                        "number": "1",
                        "title": "Introduction",
                        "level": 1,
                        "text": "1 Introduction",
                        "y0": 100.0,
                    },
                    {
                        "page": 1,
                        "number": "1.1",
                        "title": "Background",
                        "level": 2,
                        "text": "1.1 Background",
                        "y0": 200.0,
                    },
                ],
            }
        ],
        "headings": [
            {
                "page": 1,
                "number": "1",
                "title": "Introduction",
                "level": 1,
                "text": "1 Introduction",
                "y0": 100.0,
            },
            {
                "page": 1,
                "number": "1.1",
                "title": "Background",
                "level": 2,
                "text": "1.1 Background",
                "y0": 200.0,
            },
        ],
        "tables": [
            {
                "id": "table-1",
                "page": 1,
                "number": "Table 1",
                "caption": "Table 1: Example table.",
                "headers": [["Model", "BLEU"]],
                "rows": [{"group": "", "cells": ["A", "27.3"]}],
                "text": "Table 1: Example table.\nModel | BLEU\nA | 27.3",
                "bbox": [0.0, 0.0, 100.0, 100.0],
            }
        ],
        "figures": [
            {
                "id": "figure-1",
                "page": 1,
                "number": "Figure 1",
                "caption": "Figure 1: Architecture diagram.",
                "content_type": "figure",
                "visual_type": "diagram",
                "bbox": [0.0, 0.0, 100.0, 100.0],
                "image_path": "data/extracted/images/page_01_figure_01.png",
                "context": {"section": "", "snippet": ""},
            }
        ],
    }


def _fake_visual_descriptions() -> dict:
    return {
        "schema_version": 1,
        "source_pdf": "data/paper/paper.pdf",
        "source_name": "paper.pdf",
        "model": "gemini-test",
        "descriptions": [
            {
                "figure_id": "figure-1",
                "page": 1,
                "number": "Figure 1",
                "caption": "Figure 1: Architecture diagram.",
                "image_path": "data/extracted/images/page_01_figure_01.png",
                "description": "A diagram of the encoder-decoder stack.",
                "key_concepts": ["Encoder", "Decoder"],
                "relationships": ["Encoder feeds the decoder."],
                "visual_type": "diagram",
            }
        ],
    }


class BuildDocumentsTest(unittest.TestCase):
    """Tests for :func:`build_documents` with synthetic manifests."""

    def _by_type(self, result: BuildResult) -> dict[str, list[MultimodalDocument]]:
        grouped: dict[str, list[MultimodalDocument]] = {}
        for document in result.documents:
            grouped.setdefault(document.content_type.value, []).append(document)
        return grouped

    def test_builds_every_modality(self) -> None:
        result = build_documents(_fake_manifest(), _fake_visual_descriptions())
        self.assertIsInstance(result, BuildResult)
        grouped = self._by_type(result)
        self.assertEqual(len(grouped["text"]), 1)
        self.assertEqual(len(grouped["heading"]), 2)
        self.assertEqual(len(grouped["table"]), 1)
        self.assertEqual(len(grouped["diagram"]), 1)
        self.assertEqual(result.issues, [])

    def test_text_document_fields(self) -> None:
        result = build_documents(_fake_manifest())
        text = self._by_type(result)["text"][0]
        self.assertEqual(text.id, "text-page-01-01")
        self.assertEqual(text.page, 1)
        self.assertEqual(text.source, "paper.pdf")
        self.assertEqual(text.content_type, ContentType.TEXT)
        self.assertIn("key idea", text.content)

    def test_heading_section_assignment(self) -> None:
        result = build_documents(_fake_manifest())
        headings = self._by_type(result)["heading"]
        by_id = {h.id: h for h in headings}
        self.assertEqual(by_id["heading-1"].section, "1 Introduction")
        self.assertEqual(by_id["heading-1"].subsection, "")
        self.assertEqual(by_id["heading-1.1"].section, "1 Introduction")
        self.assertEqual(by_id["heading-1.1"].subsection, "1.1 Background")

    def test_unnumbered_heading_id_uses_title_slug(self) -> None:
        manifest = _fake_manifest()
        manifest["headings"] = [
            {
                "page": 1,
                "number": "Abstract",
                "title": "Abstract",
                "level": 1,
                "text": "Abstract",
                "y0": 50.0,
            }
        ]
        result = build_documents(manifest)
        self.assertEqual(
            self._by_type(result)["heading"][0].id, "heading-abstract"
        )

    def test_table_preserves_structured_metadata(self) -> None:
        result = build_documents(_fake_manifest())
        table = self._by_type(result)["table"][0]
        self.assertEqual(table.id, "table-1")
        self.assertEqual(table.content_type, ContentType.TABLE)
        self.assertEqual(table.caption, "Table 1: Example table.")
        self.assertEqual(table.title, "Table 1")
        self.assertEqual(table.metadata["headers"], [["Model", "BLEU"]])
        self.assertEqual(table.metadata["rows"], [{"group": "", "cells": ["A", "27.3"]}])
        self.assertIn("27.3", table.content)

    def test_figure_merges_gemini_description(self) -> None:
        result = build_documents(_fake_manifest(), _fake_visual_descriptions())
        figure = self._by_type(result)["diagram"][0]
        self.assertEqual(figure.id, "figure-1")
        self.assertEqual(figure.content_type, ContentType.DIAGRAM)
        self.assertIn("encoder-decoder stack", figure.content)
        self.assertIn("Visual description:", figure.content)
        self.assertEqual(
            figure.metadata["image_path"], "data/extracted/images/page_01_figure_01.png"
        )
        self.assertEqual(figure.metadata["visual_type"], "diagram")
        self.assertEqual(figure.metadata["key_concepts"], ["Encoder", "Decoder"])

    def test_figure_missing_description_reports_issue(self) -> None:
        result = build_documents(_fake_manifest())
        figure = self._by_type(result)["diagram"][0]
        self.assertEqual(figure.content, "Figure 1: Architecture diagram.")
        self.assertTrue(
            any("no Gemini visual description found" in issue for issue in result.issues)
        )

    def test_empty_manifest_requires_source(self) -> None:
        with self.assertRaises(DocumentBuildError):
            build_documents({})

    def test_non_dict_manifest_raises(self) -> None:
        with self.assertRaises(DocumentBuildError):
            build_documents([])  # type: ignore[arg-type]

    def test_build_result_folds_into_unified_corpus(self) -> None:
        result = build_documents(_fake_manifest(), _fake_visual_descriptions())
        corpus = UnifiedCorpus(
            source="paper.pdf",
            document_count=len(result.documents),
            documents=result.documents,
        )
        self.assertEqual(corpus.document_count, 5)
        serialized = corpus.model_dump(mode="json")
        self.assertEqual(len(serialized["documents"]), 5)


class MultimodalDocumentValidationTest(unittest.TestCase):
    """Reachable schema-level modality checks.

    ``content`` is validated non-empty at construction, so whitespace-only or
    empty content can never reach :meth:`MultimodalDocument.issues`; empty
    sources are rejected by the builder before a document is created.
    """

    def _document(self, **overrides: object) -> MultimodalDocument:
        base: dict[str, object] = {
            "id": "test-1",
            "content": "Some content",
            "content_type": ContentType.TEXT,
            "page": 1,
            "source": "paper.pdf",
        }
        base.update(overrides)
        return MultimodalDocument(**base)  # type: ignore[arg-type]

    def test_text_document_with_content_passes(self) -> None:
        self.assertEqual(self._document().issues(), [])

    def test_figure_requires_image_path(self) -> None:
        document = self._document(content_type=ContentType.FIGURE, metadata={})
        self.assertTrue(any("image_path" in issue for issue in document.issues()))

    def test_figure_requires_visual_description(self) -> None:
        document = self._document(
            content_type=ContentType.FIGURE,
            metadata={"image_path": "data/images/fig.png"},
        )
        self.assertTrue(any("visual description" in issue for issue in document.issues()))

    def test_figure_with_image_path_and_description_passes(self) -> None:
        document = self._document(
            content_type=ContentType.FIGURE,
            metadata={"image_path": "data/images/fig.png", "description": "A plot."},
        )
        self.assertEqual(document.issues(), [])

    def test_heading_requires_heading_text(self) -> None:
        document = self._document(content_type=ContentType.HEADING, metadata={})
        self.assertTrue(any("heading text" in issue for issue in document.issues()))

    def test_empty_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._document(id="   ")

    def test_non_positive_page_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._document(page=0)

    def test_invalid_content_type_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._document(content_type="audio")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
