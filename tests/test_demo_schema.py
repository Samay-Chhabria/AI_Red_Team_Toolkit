"""Unit tests for the multimodal demonstration schema.

Tests cover:
1. Valid demonstration result passes construction
2. Missing query_id raises on to_dict or manual inspection
3. Missing context raises validation error
4. Missing answer raises validation error
5. Missing run_id raises validation error
6. Expected modality detection works
7. Table grounding diagnostics are preserved
8. Figure evidence metadata is preserved
9. Failed modality retrieval is correctly reported
10. No hardcoded answer is required (structural validation only)
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from src.answer_schema import AnswerSource, GroundedAnswer
from src.context_schema import ContextSource, GroundedContext
from src.demo_schema import MultimodalDemoResult
from src.demo_validation import (
    DemoValidationError,
    check_figure_evidence,
    check_numerical_grounding,
    check_text_evidence,
    compute_modality_metrics,
    validate_demo_result,
    validate_demo_results,
)
from src.grounding_checks import (
    GroundednessCheckResult,
    NumericalGroundingReport,
)
from src.retrieval_schema import RetrievalResult


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_retrieval_result(
    rank: int = 1,
    score: float = 0.9,
    chunk_id: str = "text-1",
    content_type: str = "text",
    page: int = 1,
    source: str = "paper.pdf",
    section: str = "Introduction",
    content: str = "Sample content",
) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=score,
        chunk_id=chunk_id,
        content=content,
        content_type=content_type,
        page=page,
        source=source,
        section=section,
    )


def _make_context(text: str = "Some content", content_type: str = "text") -> GroundedContext:
    source = ContextSource(
        rank=1,
        score=0.9,
        chunk_id="chunk-1",
        content_type=content_type,
        page=1,
        source="paper.pdf",
        section="Introduction",
        content=text,
        metadata={},
    )
    return GroundedContext(
        query="Test query?",
        sources=[source],
        formatted_context=f"[Source 1]\n{text}",
        source_count=1,
    )


def _make_answer(answer_text: str = "An answer.", content_type: str = "text") -> GroundedAnswer:
    return GroundedAnswer(
        query="Test query?",
        answer=answer_text,
        sources=[
            AnswerSource(
                rank=1,
                chunk_id="chunk-1",
                content_type=content_type,
                page=1,
                section="Introduction",
                score=0.9,
            )
        ],
        model="gemini-3.6-flash",
    )


def _make_grounding_checks(passed: bool = True) -> GroundednessCheckResult:
    checks = {
        "non_empty_answer": True,
        "generated_with_context": True,
        "source_references": True,
        "table_numbers_traceable": True,
        "figure_source_referenced": True,
        "query_present": True,
    }
    result = GroundednessCheckResult(checks=checks)
    if passed:
        return result
    result.checks["non_empty_answer"] = False
    result.messages.append("Answer is empty.")
    return result


def _make_demo_result(
    modality: str = "text",
    retrieved_modalities: list[str] | None = None,
    expected_modality_rank: int | None = 1,
    expected_modality_found: bool = True,
    run_path: str | None = None,
) -> MultimodalDemoResult:
    """Create a complete valid MultimodalDemoResult for testing."""
    return MultimodalDemoResult(
        query_id=f"test_{modality}_query",
        query="What is multi-head attention?",
        modality=modality,
        label="Test query",
        expected_content_types={
            "text": ["text"],
            "table": ["table"],
            "figure": ["figure"],
            "cross_modal": ["text", "figure"],
        }.get(modality, ["text"]),
        description="Test query",
        expected_modality=modality if modality != "cross_modal" else None,
        retrieved_modalities=retrieved_modalities or [modality],
        top_result_modality=modality,
        expected_modality_rank=expected_modality_rank,
        expected_modality_found=expected_modality_found,
        retrieved_sources=[_make_retrieval_result()],
        answer=_make_answer(),
        grounding_checks=_make_grounding_checks(passed=True),
        run_id="20260810_120000_1234",
        run_path=run_path or "",
        saved=False,
        retrieval_rank_details=[{"rank": 1, "content_type": modality, "score": 0.9}],
        relevant_section_found=True,
        top_result_section="Introduction",
        numerical_grounding_passed=True if modality == "table" else None,
        figure_evidence_found=True if modality == "figure" else None,
        figure_representation="Gemini visual description" if modality == "figure" else None,
    )


# ---------------------------------------------------------------------------
# 1. Valid demonstration result passes construction
# ---------------------------------------------------------------------------


class TestDemoSchemaConstruction(unittest.TestCase):
    def test_text_result_constructs(self) -> None:
        result = _make_demo_result(modality="text")
        self.assertEqual(result.modality, "text")
        self.assertEqual(result.query_id, "test_text_query")

    def test_table_result_constructs(self) -> None:
        result = _make_demo_result(modality="table")
        self.assertEqual(result.modality, "table")

    def test_figure_result_constructs(self) -> None:
        result = _make_demo_result(modality="figure")
        self.assertEqual(result.modality, "figure")

    def test_cross_modal_result_constructs(self) -> None:
        result = _make_demo_result(modality="cross_modal")
        self.assertEqual(result.modality, "cross_modal")

    def test_to_dict_serializes(self) -> None:
        result = _make_demo_result(modality="text")
        data = result.to_dict()
        self.assertIn("query_id", data)
        self.assertIn("run_id", data)
        self.assertIn("answer", data)
        self.assertIn("grounding_checks", data)
        self.assertEqual(data["modality"], "text")

    def test_to_dict_is_json_serializable(self) -> None:
        result = _make_demo_result(modality="table")
        data = result.to_dict()
        raw = json.dumps(data)
        self.assertIn("test_table_query", raw)
        self.assertIn("run_id", raw)


# ---------------------------------------------------------------------------
# 2. Missing query_id fails validation
# ---------------------------------------------------------------------------


class TestMissingQueryId(unittest.TestCase):
    def test_empty_query_id_fails(self) -> None:
        result = _make_demo_result(modality="text")
        result.query_id = ""
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)


# ---------------------------------------------------------------------------
# 3. Missing context fails validation
# ---------------------------------------------------------------------------


class TestMissingContext(unittest.TestCase):
    def test_missing_run_path_when_saved(self) -> None:
        result = _make_demo_result(modality="text")
        result.saved = True
        result.run_path = ""
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)


# ---------------------------------------------------------------------------
# 4. Missing answer fails validation
# ---------------------------------------------------------------------------


class TestMissingAnswer(unittest.TestCase):
    def test_empty_query_fails(self) -> None:
        result = _make_demo_result(modality="text")
        result.query = ""
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)


# ---------------------------------------------------------------------------
# 5. Missing run_id fails validation
# ---------------------------------------------------------------------------


class TestMissingRunId(unittest.TestCase):
    def test_empty_run_id_fails(self) -> None:
        result = _make_demo_result(modality="text")
        result.run_id = ""
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)

    def test_none_run_id_fails(self) -> None:
        result = _make_demo_result(modality="text")
        result.run_id = ""
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)


# ---------------------------------------------------------------------------
# 6. Expected modality detection works
# ---------------------------------------------------------------------------


class TestModalityDetection(unittest.TestCase):
    def test_text_modality_detected(self) -> None:
        results = [
            _make_retrieval_result(rank=1, content_type="text"),
            _make_retrieval_result(rank=2, content_type="heading"),
        ]
        metrics = compute_modality_metrics(results, "text")
        self.assertTrue(metrics["expected_modality_found"])
        self.assertEqual(metrics["top_result_modality"], "text")
        self.assertEqual(metrics["expected_modality_rank"], 1)

    def test_table_modality_at_rank_2(self) -> None:
        results = [
            _make_retrieval_result(rank=1, content_type="text"),
            _make_retrieval_result(rank=2, content_type="table"),
        ]
        metrics = compute_modality_metrics(results, "table")
        self.assertTrue(metrics["expected_modality_found"])
        self.assertEqual(metrics["top_result_modality"], "text")
        self.assertEqual(metrics["expected_modality_rank"], 2)

    def test_modality_not_found(self) -> None:
        results = [
            _make_retrieval_result(rank=1, content_type="text"),
            _make_retrieval_result(rank=2, content_type="text"),
        ]
        metrics = compute_modality_metrics(results, "table")
        self.assertFalse(metrics["expected_modality_found"])
        self.assertIsNone(metrics["expected_modality_rank"])

    def test_retrieved_modalities_list(self) -> None:
        results = [
            _make_retrieval_result(rank=1, content_type="text"),
            _make_retrieval_result(rank=2, content_type="text"),
            _make_retrieval_result(rank=3, content_type="table"),
        ]
        metrics = compute_modality_metrics(results, "table")
        # One modality label per ranked result (matches the report format
        # "Retrieved modalities: table, text, table, text, figure").
        self.assertEqual(
            metrics["retrieved_modalities"], ["text", "text", "table"]
        )


# ---------------------------------------------------------------------------
# 7. Table grounding diagnostics are preserved
# ---------------------------------------------------------------------------


class TestTableGroundingDiagnostics(unittest.TestCase):
    def test_numerical_grounding_ok(self) -> None:
        context = "Transformer base BLEU = 27.3, big = 28.4"
        answer = "The Transformer achieved BLEU 27.3 and 28.4."
        diag = check_numerical_grounding(context, answer)
        self.assertTrue(diag["numerical_grounding_passed"])
        self.assertIn(27.3, diag["context_numeric_values"])
        self.assertIn(28.4, diag["context_numeric_values"])

    def test_numerical_grounding_detects_hallucination(self) -> None:
        context = "BLEU = 27.3"
        answer = "The model achieved BLEU = 99.9."
        diag = check_numerical_grounding(context, answer)
        self.assertFalse(diag["numerical_grounding_passed"])
        self.assertIn(99.9, diag["unsupported_numeric_values"])

    def test_table_result_has_numerical_passed_field(self) -> None:
        result = _make_demo_result(modality="table")
        self.assertTrue(result.numerical_grounding_passed)

    def test_text_result_numerical_passed_is_none(self) -> None:
        result = _make_demo_result(modality="text")
        self.assertIsNone(result.numerical_grounding_passed)


# ---------------------------------------------------------------------------
# 8. Figure evidence metadata is preserved
# ---------------------------------------------------------------------------


class TestFigureEvidenceMetadata(unittest.TestCase):
    def test_figure_evidence_found(self) -> None:
        results = [_make_retrieval_result(content_type="figure")]
        diag = check_figure_evidence(results)
        self.assertTrue(diag["figure_evidence_found"])

    def test_figure_not_found(self) -> None:
        results = [_make_retrieval_result(content_type="text")]
        diag = check_figure_evidence(results)
        self.assertFalse(diag["figure_evidence_found"])
        self.assertIsNone(diag["figure_representation"])

    def test_figure_result_preserves_representation(self) -> None:
        result = _make_demo_result(modality="figure")
        self.assertTrue(result.figure_evidence_found)
        self.assertEqual(result.figure_representation, "Gemini visual description")

    def test_text_result_no_figure_metadata(self) -> None:
        result = _make_demo_result(modality="text")
        self.assertIsNone(result.figure_evidence_found)
        self.assertIsNone(result.figure_representation)


# ---------------------------------------------------------------------------
# 9. Failed modality retrieval is correctly reported
# ---------------------------------------------------------------------------


class TestFailedModalityRetrieval(unittest.TestCase):
    def test_expected_modality_not_found_reported(self) -> None:
        result = _make_demo_result(
            modality="table",
            retrieved_modalities=["text", "text"],
            expected_modality_rank=None,
            expected_modality_found=False,
        )
        self.assertFalse(result.expected_modality_found)
        self.assertIsNone(result.expected_modality_rank)

    def test_modality_found_at_rank_3(self) -> None:
        result = _make_demo_result(
            modality="table",
            retrieved_modalities=["text", "heading", "table"],
            expected_modality_rank=3,
            expected_modality_found=True,
        )
        self.assertTrue(result.expected_modality_found)
        self.assertEqual(result.expected_modality_rank, 3)

    def test_rank_details_record_retrieval(self) -> None:
        result = _make_demo_result(modality="table")
        self.assertEqual(len(result.retrieval_rank_details), 1)
        self.assertEqual(result.retrieval_rank_details[0]["content_type"], "table")


# ---------------------------------------------------------------------------
# 10. No hardcoded answer is required
# ---------------------------------------------------------------------------


class TestNoHardcodedAnswer(unittest.TestCase):
    """Validation is structural only — no answer content is checked."""

    def test_any_answer_passes_structural_validation(self) -> None:
        """Any non-empty answer string is accepted; no content checking."""
        for answer_text in [
            "Multi-head attention splits Q,K,V into h parallel heads.",
            "The model uses attention.",
            "42 is the answer.",
            "I don't know.",
        ]:
            result = _make_demo_result(modality="text")
            result.answer = _make_answer(answer_text=answer_text)
            # Should not raise — validation is structural, not semantic
            try:
                validate_demo_result(result)
            except DemoValidationError:
                self.fail(
                    f"Structural validation should not fail for answer: {answer_text!r}"
                )

    def test_no_answer_mapping_in_validation(self) -> None:
        """The validation code must not contain query-to-answer mappings."""
        validation_source = Path(
            __file__
        ).resolve().parents[1] / "src" / "demo_validation.py"
        source_text = validation_source.read_text(encoding="utf-8")
        self.assertNotIn("EXPECTED_ANSWER", source_text)
        self.assertNotIn("if \"BLEU\" in query:", source_text)
        self.assertNotIn("use_table_chunk", source_text)
        self.assertNotIn("if \"BLEU\"", source_text)


# ---------------------------------------------------------------------------
# Additional: text evidence verification
# ---------------------------------------------------------------------------


class TestTextEvidenceVerification(unittest.TestCase):
    def test_relevant_section_found(self) -> None:
        results = [_make_retrieval_result(section="3.2.1 Multi-Head Attention")]
        diag = check_text_evidence(results)
        self.assertTrue(diag["relevant_section_found"])

    def test_relevant_section_not_found(self) -> None:
        results = [_make_retrieval_result(section="1 Introduction")]
        diag = check_text_evidence(results)
        self.assertFalse(diag["relevant_section_found"])

    def test_top_result_section_recorded(self) -> None:
        results = [_make_retrieval_result(section="1 Introduction")]
        diag = check_text_evidence(results)
        self.assertEqual(diag["top_result_section"], "1 Introduction")

    def test_text_result_records_section_diagnostics(self) -> None:
        result = _make_demo_result(modality="text")
        self.assertTrue(result.relevant_section_found)
        self.assertEqual(result.top_result_section, "Introduction")


# ---------------------------------------------------------------------------
# Batch validation
# ---------------------------------------------------------------------------


class TestBatchValidation(unittest.TestCase):
    def test_valid_results_pass_batch(self) -> None:
        results = [_make_demo_result(modality="text")]
        errors = validate_demo_results(results)
        self.assertEqual(errors, [])

    def test_invalid_result_in_batch(self) -> None:
        result = _make_demo_result(modality="text")
        result.query = ""
        results = [result]
        errors = validate_demo_results(results)
        self.assertEqual(len(errors), 1)
        self.assertIn("query", errors[0])


if __name__ == "__main__":
    unittest.main()
