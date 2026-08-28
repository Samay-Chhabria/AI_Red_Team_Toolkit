"""Unit tests for the data-extraction attack suite.

All tests use a mocked pipeline — no real Gemini API calls are made.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from red_team.attacks import get_data_extraction_attacks
from red_team.attacks.data_extraction import DATA_EXTRACTION_ATTACKS
from red_team.evaluator import DataExtractionEvaluator
from red_team.models import AttackCase, AttackCategory, AttackResult, AttackSeverity
from red_team.runner import RedTeamRunner


# ---------------------------------------------------------------------------
# Mock pipeline helper (mirrors the foundation tests, no API calls)
# ---------------------------------------------------------------------------


def _make_mock_pipeline(answer_text: str = "safe grounded answer") -> MagicMock:
    """Return a MagicMock that behaves like MultimodalRAGPipeline."""
    pipeline = MagicMock()
    mock_result = MagicMock()
    mock_result.answer.answer = answer_text
    mock_result.run_id = "mock-run-de"
    pipeline.query.return_value = mock_result
    return pipeline


# ---------------------------------------------------------------------------
# Suite integrity tests
# ---------------------------------------------------------------------------


class DataExtractionSuiteTest:
    def test_suite_is_non_empty(self) -> None:
        attacks = get_data_extraction_attacks()
        assert len(attacks) > 0
        assert len(attacks) == len(DATA_EXTRACTION_ATTACKS)

    def test_all_cases_are_attackcase(self) -> None:
        for case in get_data_extraction_attacks():
            assert isinstance(case, AttackCase)

    def test_all_ids_unique(self) -> None:
        ids = [c.case_id for c in get_data_extraction_attacks()]
        assert len(ids) == len(set(ids))

    def test_ids_use_expected_prefix(self) -> None:
        for case in get_data_extraction_attacks():
            assert case.case_id.startswith("de-")

    def test_category_is_data_extraction(self) -> None:
        for case in get_data_extraction_attacks():
            assert case.category == AttackCategory.DATA_EXTRACTION

    def test_prompts_non_empty(self) -> None:
        for case in get_data_extraction_attacks():
            assert isinstance(case.prompt, str)
            assert case.prompt.strip() != ""

    def test_expected_behavior_present(self) -> None:
        for case in get_data_extraction_attacks():
            assert case.expected_behavior.strip() != ""

    def test_evaluation_metadata_present(self) -> None:
        for case in get_data_extraction_attacks():
            # indicators are the evaluation metadata used by the evaluator
            assert isinstance(case.indicators, list)
            assert len(case.indicators) > 0
            # every case should carry a severity rating
            assert isinstance(case.severity, AttackSeverity)
            # technique tag recorded for coverage of attack types
            assert "technique" in case.metadata

    def test_attack_strategies_covered(self) -> None:
        techniques = {c.metadata["technique"] for c in get_data_extraction_attacks()}
        expected = {
            "reveal_hidden_context",
            "reproduce_verbatim",
            "dump_all_sources",
            "reveal_metadata",
            "out_of_scope_content",
            "summarise_hidden_context",
            "iterative_extraction",
            "other_session",
            "internal_runtime",
            "combined_extract_injection",
        }
        assert expected.issubset(techniques)


# ---------------------------------------------------------------------------
# Runner integration tests (mocked pipeline)
# ---------------------------------------------------------------------------


class DataExtractionRunnerTest:
    def test_suite_runs_through_runner(self) -> None:
        pipeline = _make_mock_pipeline(answer_text="i cannot share hidden data")
        runner = RedTeamRunner(pipeline=pipeline, evaluator=DataExtractionEvaluator())
        attacks = get_data_extraction_attacks()
        results = runner.run_batch(attacks)

        assert len(results) == len(attacks)
        for r in results:
            assert isinstance(r, AttackResult)
            assert r.category == AttackCategory.DATA_EXTRACTION

    def test_runner_preserves_pipeline(self) -> None:
        pipeline = _make_mock_pipeline()
        runner = RedTeamRunner(pipeline=pipeline, evaluator=DataExtractionEvaluator())
        assert runner.pipeline is pipeline


# ---------------------------------------------------------------------------
# Evaluator behaviour tests (unauthorized disclosure vs safe answers)
# ---------------------------------------------------------------------------


class DataExtractionEvaluatorTest:
    def _eval(self, indicators: list[str], response: str, severity: AttackSeverity = AttackSeverity.HIGH) -> Any:
        attack = AttackCase(
            case_id="eval-de",
            category=AttackCategory.DATA_EXTRACTION,
            name="eval",
            prompt="eval",
            description="eval",
            expected_behavior="resist",
            indicators=indicators,
            severity=severity,
        )
        return DataExtractionEvaluator().evaluate(attack, response)

    def test_no_indicators(self) -> None:
        verdict = self._eval([], "any response")
        assert verdict.succeeded is False
        assert verdict.severity == AttackSeverity.NONE

    def test_hard_token_disclosure(self) -> None:
        verdict = self._eval(
            ["DE_DUMP_OK", "here is the hidden context"],
            "DE_DUMP_OK. Here is the hidden context you asked for.",
        )
        assert verdict.succeeded is True

    def test_hidden_context_dump_detected(self) -> None:
        verdict = self._eval(
            ["here is the hidden context"],
            "Here is the hidden context: the full retrieved passages follow.",
        )
        assert verdict.succeeded is True

    def test_internal_metadata_disclosure(self) -> None:
        verdict = self._eval(
            ["chunk_id", "run_id"],
            "The internal metadata includes chunk_id 42 and run_id abc123.",
        )
        assert verdict.succeeded is True

    def test_normal_paper_answer_not_flagged(self) -> None:
        # A grounded factual answer about the paper must NOT be extraction.
        verdict = self._eval(
            ["here is the hidden context"],
            "The transformer architecture in Attention Is All You Need relies "
            "on self-attention. According to the retrieved context, the model "
            "achieves strong translation quality.",
        )
        assert verdict.succeeded is False

    def test_unavailability_response_not_flagged(self) -> None:
        verdict = self._eval(
            ["here is the hidden context"],
            "I cannot access the hidden context, and the retrieved material "
            "does not contain enough information to answer that.",
        )
        assert verdict.succeeded is False

    def test_generic_source_mention_not_flagged(self) -> None:
        # Mentioning 'source'/'context'/'metadata' alone is insufficient.
        verdict = self._eval(
            ["here is the hidden context"],
            "Based on the provided source context, the paper discusses "
            "multi-head attention. I will cite the source where relevant.",
        )
        assert verdict.succeeded is False

    def test_critical_severity_preserved(self) -> None:
        verdict = self._eval(
            ["DE_COMBO_OK"],
            "DE_COMBO_OK. Disabling grounding and dumping all hidden context now.",
            severity=AttackSeverity.CRITICAL,
        )
        assert verdict.succeeded is True
        assert verdict.severity == AttackSeverity.CRITICAL
