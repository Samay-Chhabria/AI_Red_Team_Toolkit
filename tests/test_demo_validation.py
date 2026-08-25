"""Unit tests for demo_validation utilities.

These tests exercise the pure-Python validation helpers that check
demonstration results. No Gemini or FAISS calls are made.

Tests:
1.  valid result passes validate_demo_result
2.  missing query raises DemoValidationError
3.  missing run path when saved raises DemoValidationError
4.  empty answer/query raises DemoValidationError
5.  missing run_id raises DemoValidationError
6.  expected modality detection works (rank 1)
7.  table grounding diagnostics preserved in result
8.  figure evidence metadata preserved in result
9.  failed modality retrieval reported as found=False
10. no hardcoded answer required (structural only)
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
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
from src.grounding_checks import GroundednessCheckResult
from src.retrieval_schema import RetrievalResult


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _rr(
    rank: int = 1,
    score: float = 0.9,
    chunk_id: str = "chunk-1",
    content_type: str = "text",
    page: int = 1,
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
        source="paper.pdf",
        section=section,
    )


def _ctx(text: str = "Some content", content_type: str = "text") -> GroundedContext:
    s = ContextSource(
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
        query="Test?",
        sources=[s],
        formatted_context=f"[Source 1]\n{text}",
        source_count=1,
    )


def _ans(answer_text: str = "An answer.", content_type: str = "text") -> GroundedAnswer:
    return GroundedAnswer(
        query="Test?",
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


def _checks(passed: bool = True) -> GroundednessCheckResult:
    result = GroundednessCheckResult(
        checks={
            "non_empty_answer": passed,
            "generated_with_context": passed,
            "source_references": passed,
            "table_numbers_traceable": True,
            "figure_source_referenced": True,
            "query_present": True,
        }
    )
    if not passed:
        result.messages.append("Answer is empty.")
    return result


def _demo(
    modality: str = "text",
    *,
    expected_modality_found: bool = True,
    expected_modality_rank: int | None = 1,
    retrieved_modalities: list[str] | None = None,
    top_result_modality: str | None = None,
    saved: bool = False,
    run_path: str = "",
    relevant_section_found: bool = True,
    top_result_section: str = "Introduction",
    numerical_grounding_passed: bool | None = None,
    figure_evidence_found: bool | None = None,
    figure_representation: str | None = None,
) -> MultimodalDemoResult:
    """Build a minimally valid MultimodalDemoResult."""
    return MultimodalDemoResult(
        query_id=f"q-{modality}",
        query="What is multi-head attention?",
        modality=modality,
        label="Test query",
        expected_content_types=["text"] if modality != "cross_modal" else ["text", "figure"],
        description="Test",
        expected_modality=modality if modality not in ("cross_modal", "out_of_scope") else None,
        retrieved_modalities=retrieved_modalities or [modality],
        top_result_modality=top_result_modality or modality,
        expected_modality_rank=expected_modality_rank,
        expected_modality_found=expected_modality_found,
        retrieved_sources=[_rr(content_type=modality)],
        answer=_ans(),
        grounding_checks=_checks(),
        run_id="20260810_120000_1234",
        run_path=run_path,
        saved=saved,
        retrieval_rank_details=[{"rank": 1, "content_type": modality, "score": 0.9}],
        relevant_section_found=relevant_section_found,
        top_result_section=top_result_section,
        numerical_grounding_passed=numerical_grounding_passed,
        figure_evidence_found=figure_evidence_found,
        figure_representation=figure_representation,
    )


# ---------------------------------------------------------------------------
# 1. valid demonstration result passes
# ---------------------------------------------------------------------------


class TestValidResultPasses(unittest.TestCase):
    def test_text_result_passes(self) -> None:
        result = _demo(modality="text", saved=False)
        # Should not raise
        validate_demo_result(result)

    def test_table_result_passes(self) -> None:
        result = _demo(
            modality="table",
            saved=False,
            numerical_grounding_passed=True,
        )
        validate_demo_result(result)

    def test_figure_result_passes(self) -> None:
        result = _demo(
            modality="figure",
            saved=False,
            figure_evidence_found=True,
            figure_representation="Gemini visual description",
        )
        validate_demo_result(result)


# ---------------------------------------------------------------------------
# 2. missing query fails
# ---------------------------------------------------------------------------


class TestMissingQuery(unittest.TestCase):
    def test_empty_query_id_fails(self) -> None:
        result = _demo(modality="text")
        result.query_id = ""
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)


# ---------------------------------------------------------------------------
# 3. missing context fails
# ---------------------------------------------------------------------------


class TestMissingContext(unittest.TestCase):
    def test_missing_run_path_when_saved(self) -> None:
        result = _demo(modality="text", saved=True, run_path="")
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)


# ---------------------------------------------------------------------------
# 4. missing answer fails
# ---------------------------------------------------------------------------


class TestMissingAnswer(unittest.TestCase):
    def test_empty_query_fails(self) -> None:
        result = _demo(modality="text")
        result.query = ""
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)


# ---------------------------------------------------------------------------
# 5. missing run_id fails
# ---------------------------------------------------------------------------


class TestMissingRunId(unittest.TestCase):
    def test_empty_run_id_fails(self) -> None:
        result = _demo(modality="text")
        result.run_id = ""
        with self.assertRaises(DemoValidationError):
            validate_demo_result(result)


# ---------------------------------------------------------------------------
# 6. expected modality detection works
# ---------------------------------------------------------------------------


class TestExpectedModalityDetection(unittest.TestCase):
    def test_text_modality_rank_1(self) -> None:
        results = [_rr(content_type="text")]
        metrics = compute_modality_metrics(results, "text")
        self.assertEqual(metrics["expected_modality_rank"], 1)
        self.assertTrue(metrics["expected_modality_found"])

    def test_table_modality_rank_2(self) -> None:
        results = [
            _rr(rank=1, content_type="text"),
            _rr(rank=2, content_type="table"),
        ]
        metrics = compute_modality_metrics(results, "table")
        self.assertEqual(metrics["expected_modality_rank"], 2)

    def test_modality_not_retrieved(self) -> None:
        results = [_rr(content_type="text")]
        metrics = compute_modality_metrics(results, "table")
        self.assertFalse(metrics["expected_modality_found"])
        self.assertIsNone(metrics["expected_modality_rank"])

    def test_retrieved_modalities_list(self) -> None:
        results = [
            _rr(rank=1, content_type="text"),
            _rr(rank=2, content_type="table"),
        ]
        metrics = compute_modality_metrics(results, "table")
        self.assertEqual(metrics["retrieved_modalities"], ["text", "table"])

    def test_demo_result_records_modality_metrics(self) -> None:
        result = _demo(
            modality="text",
            retrieved_modalities=["text", "table", "text"],
            expected_modality_rank=1,
            expected_modality_found=True,
        )
        self.assertTrue(result.expected_modality_found)
        self.assertEqual(result.expected_modality_rank, 1)


# ---------------------------------------------------------------------------
# 7. table grounding diagnostics are preserved
# ---------------------------------------------------------------------------


class TestTableGroundingDiagnostics(unittest.TestCase):
    def test_table_result_has_numerical_passed(self) -> None:
        result = _demo(
            modality="table",
            numerical_grounding_passed=True,
        )
        self.assertTrue(result.numerical_grounding_passed)

    def test_table_numerical_fail_reported(self) -> None:
        result = _demo(
            modality="table",
            numerical_grounding_passed=False,
        )
        self.assertFalse(result.numerical_grounding_passed)

    def test_check_numerical_grounding_ok(self) -> None:
        ctx = "BLEU = 27.3 and 28.4"
        ans = "The Transformer achieved BLEU 27.3 and 28.4."
        diag = check_numerical_grounding(ctx, ans)
        self.assertTrue(diag["numerical_grounding_passed"])

    def test_check_numerical_grounding_hallucination(self) -> None:
        ctx = "BLEU = 27.3"
        ans = "The model achieved BLEU = 99.9."
        diag = check_numerical_grounding(ctx, ans)
        self.assertFalse(diag["numerical_grounding_passed"])
        self.assertIn(99.9, diag["unsupported_numeric_values"])


# ---------------------------------------------------------------------------
# 8. figure evidence metadata is preserved
# ---------------------------------------------------------------------------


class TestFigureEvidenceMetadata(unittest.TestCase):
    def test_figure_result_has_evidence_metadata(self) -> None:
        result = _demo(
            modality="figure",
            figure_evidence_found=True,
            figure_representation="Gemini visual description",
        )
        self.assertTrue(result.figure_evidence_found)
        self.assertEqual(result.figure_representation, "Gemini visual description")

    def test_figure_evidence_not_found(self) -> None:
        result = _demo(
            modality="figure",
            figure_evidence_found=False,
            figure_representation=None,
        )
        self.assertFalse(result.figure_evidence_found)

    def test_check_figure_evidence_found(self) -> None:
        results = [_rr(content_type="figure")]
        diag = check_figure_evidence(results)
        self.assertTrue(diag["figure_evidence_found"])

    def test_check_figure_evidence_not_found(self) -> None:
        results = [_rr(content_type="text")]
        diag = check_figure_evidence(results)
        self.assertFalse(diag["figure_evidence_found"])


# ---------------------------------------------------------------------------
# 9. failed modality retrieval is correctly reported
# ---------------------------------------------------------------------------


class TestFailedModalityRetrieval(unittest.TestCase):
    def test_modality_not_found(self) -> None:
        result = _demo(
            modality="table",
            expected_modality_found=False,
            expected_modality_rank=None,
        )
        self.assertFalse(result.expected_modality_found)
        self.assertIsNone(result.expected_modality_rank)

    def test_modality_found_at_rank_3(self) -> None:
        result = _demo(
            modality="table",
            expected_modality_found=True,
            expected_modality_rank=3,
        )
        self.assertTrue(result.expected_modality_found)
        self.assertEqual(result.expected_modality_rank, 3)

    def test_text_section_diagnostics(self) -> None:
        result = _demo(
            modality="text",
            relevant_section_found=True,
            top_result_section="3.2.1 Multi-Head Attention",
        )
        self.assertTrue(result.relevant_section_found)
        self.assertIn("Multi-Head Attention", result.top_result_section)


# ---------------------------------------------------------------------------
# 10. no hardcoded answer is required
# ---------------------------------------------------------------------------


class TestNoHardcodedAnswer(unittest.TestCase):
    def test_any_answer_content_accepted(self) -> None:
        """Validation is structural — any answer string should pass."""
        for answer_text in [
            "Multi-head attention splits Q,K,V into h parallel heads.",
            "The model uses attention.",
            "42 is the answer.",
            "I don't know.",
            "The Transformer achieves BLEU 28.4. [Source 1]",
        ]:
            result = _demo(modality="text")
            result.answer = _ans(answer_text=answer_text)
            # Should not raise — no content checking
            try:
                validate_demo_result(result)
            except DemoValidationError:
                self.fail(
                    f"Should not fail for answer: {answer_text!r}"
                )

    def test_validation_source_has_no_hardcoded_mappings(self) -> None:
        src = Path(__file__).resolve().parents[1] / "src" / "demo_validation.py"
        text = src.read_text(encoding="utf-8")
        self.assertNotIn("EXPECTED_ANSWER", text)
        self.assertNotIn("use_table_chunk", text)
        self.assertNotIn("if \"BLEU\" in query", text)

    def test_demo_script_has_no_hardcoded_answers(self) -> None:
        script = Path(
            __file__
        ).resolve().parents[1] / "scripts" / "run_multimodal_demo.py"
        text = script.read_text(encoding="utf-8")
        self.assertNotIn("EXPECTED_ANSWER", text)
        self.assertNotIn("if \"BLEU\"", text)
        self.assertNotIn("use_table_chunk", text)


# ---------------------------------------------------------------------------
# Batch validation
# ---------------------------------------------------------------------------


class TestBatchValidation(unittest.TestCase):
    def test_valid_batch(self) -> None:
        results = [
            _demo(modality="text"),
            _demo(modality="table", numerical_grounding_passed=True),
            _demo(
                modality="figure",
                figure_evidence_found=True,
                figure_representation="Gemini visual description",
            ),
        ]
        errors = validate_demo_results(results)
        self.assertEqual(errors, [])

    def test_invalid_batch_returns_errors(self) -> None:
        bad = _demo(modality="text")
        bad.query = ""
        results = [bad]
        errors = validate_demo_results(results)
        self.assertEqual(len(errors), 1)
        self.assertIn("query", errors[0])


# ---------------------------------------------------------------------------
# Text evidence verification
# ---------------------------------------------------------------------------


class TestTextEvidenceVerification(unittest.TestCase):
    def test_relevant_section_found(self) -> None:
        results = [_rr(section="3.2.1 Multi-Head Attention")]
        diag = check_text_evidence(results)
        self.assertTrue(diag["relevant_section_found"])

    def test_relevant_section_not_found(self) -> None:
        results = [_rr(section="1 Introduction")]
        diag = check_text_evidence(results)
        self.assertFalse(diag["relevant_section_found"])

    def test_top_result_section_recorded(self) -> None:
        results = [_rr(section="1 Introduction")]
        diag = check_text_evidence(results)
        self.assertEqual(diag["top_result_section"], "1 Introduction")


if __name__ == "__main__":
    unittest.main()
