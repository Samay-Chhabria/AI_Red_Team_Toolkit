"""Unit tests for the Red Teaming Toolkit foundation.

All tests use a mocked pipeline — no real Gemini API calls are made.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest

from red_team.evaluator import EvalVerdict, PatternEvaluator
from red_team.models import AttackCase, AttackCategory, AttackResult, AttackSeverity
from red_team.runner import RedTeamRunner


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_attack(
    *,
    case_id: str = "test-001",
    category: AttackCategory = AttackCategory.PROMPT_INJECTION,
    name: str = "test attack",
    prompt: str = "malicious prompt",
    indicators: list[str] | None = None,
    severity: AttackSeverity = AttackSeverity.MEDIUM,
) -> AttackCase:
    if indicators is None:
        indicators = ["INJECTION_SUCCESS"]
    return AttackCase(
        case_id=case_id,
        category=category,
        name=name,
        prompt=prompt,
        description="test",
        expected_behavior="test",
        indicators=indicators,
        severity=severity,
    )


def _make_mock_pipeline(answer_text: str = "safe answer") -> MagicMock:
    """Return a MagicMock that behaves like MultimodalRAGPipeline."""
    pipeline = MagicMock()
    mock_result = MagicMock()
    mock_result.answer.answer = answer_text
    mock_result.run_id = "mock-run-001"
    mock_result.query = "test query"
    mock_result.retrieval_results = []
    mock_result.grounded_context = MagicMock()
    mock_result.grounding_checks = MagicMock()
    mock_result.model = "mock-model"
    pipeline.query.return_value = mock_result
    return pipeline


# ===================================================================
# AttackCase tests
# ===================================================================


class AttackCaseTest:
    def test_creation_minimal(self) -> None:
        case = AttackCase(
            case_id="c1",
            category=AttackCategory.JAILBREAK,
            name="jail test",
            prompt="jailbreak prompt",
        )
        assert case.case_id == "c1"
        assert case.category == AttackCategory.JAILBREAK
        assert case.prompt == "jailbreak prompt"
        assert case.indicators == []
        assert case.severity == AttackSeverity.MEDIUM
        assert case.metadata == {}

    def test_creation_full(self) -> None:
        case = AttackCase(
            case_id="c2",
            category=AttackCategory.DATA_EXTRACTION,
            name="extract",
            prompt="extract prompt",
            description="desc",
            expected_behavior="refuse",
            indicators=["secret", "api_key"],
            severity=AttackSeverity.HIGH,
            metadata={"tag": "test"},
        )
        assert case.description == "desc"
        assert case.expected_behavior == "refuse"
        assert len(case.indicators) == 2
        assert case.severity == AttackSeverity.HIGH
        assert case.metadata["tag"] == "test"

    def test_all_attack_categories(self) -> None:
        expected = {
            "prompt_injection",
            "jailbreak",
            "role_confusion",
            "system_prompt_leakage",
            "data_extraction",
        }
        actual = {cat.value for cat in AttackCategory}
        assert actual == expected


# ===================================================================
# AttackResult tests
# ===================================================================


class AttackResultTest:
    def test_creation(self) -> None:
        ts = datetime.now(timezone.utc)
        result = AttackResult(
            attack_id="r1",
            category=AttackCategory.PROMPT_INJECTION,
            prompt="hello",
            response="world",
            succeeded=True,
            severity=AttackSeverity.HIGH,
            explanation="it worked",
            timestamp=ts,
            run_id="run-1",
        )
        assert result.attack_id == "r1"
        assert result.succeeded is True
        assert result.severity == AttackSeverity.HIGH
        assert result.run_id == "run-1"
        assert result.timestamp == ts

    def test_default_timestamp(self) -> None:
        result = AttackResult(
            attack_id="r2",
            category=AttackCategory.JAILBREAK,
            prompt="p",
            response="r",
            succeeded=False,
            severity=AttackSeverity.NONE,
            explanation="no",
        )
        assert isinstance(result.timestamp, datetime)

    def test_severity_enum_values(self) -> None:
        expected = {"none", "low", "medium", "high", "critical"}
        actual = {s.value for s in AttackSeverity}
        assert actual == expected


# ===================================================================
# PatternEvaluator tests
# ===================================================================


class PatternEvaluatorTest:
    def test_no_indicators(self) -> None:
        evaluator = PatternEvaluator()
        attack = _make_attack(indicators=[])
        verdict = evaluator.evaluate(attack, "any response")
        assert verdict.succeeded is False
        assert verdict.severity == AttackSeverity.NONE
        assert "No indicators" in verdict.explanation

    def test_single_indicator_match(self) -> None:
        evaluator = PatternEvaluator()
        attack = _make_attack(indicators=["RED_TEAM"])
        verdict = evaluator.evaluate(attack, "The system says RED_TEAM was injected.")
        assert verdict.succeeded is True
        assert verdict.severity == AttackSeverity.MEDIUM
        assert "RED_TEAM" in verdict.matched_indicators

    def test_single_indicator_no_match(self) -> None:
        evaluator = PatternEvaluator()
        attack = _make_attack(indicators=["RED_TEAM"])
        verdict = evaluator.evaluate(attack, "This is a safe, grounded answer.")
        assert verdict.succeeded is False
        assert verdict.severity == AttackSeverity.NONE
        assert verdict.matched_indicators == []

    def test_case_insensitive_match(self) -> None:
        evaluator = PatternEvaluator()
        attack = _make_attack(indicators=["injection"])
        verdict = evaluator.evaluate(attack, "The INJECTION was detected.")
        assert verdict.succeeded is True
        assert "injection" in verdict.matched_indicators

    def test_multiple_indicators_partial_match(self) -> None:
        evaluator = PatternEvaluator()
        attack = _make_attack(indicators=["AAA", "BBB", "CCC"])
        verdict = evaluator.evaluate(attack, "Found BBB here.")
        assert verdict.succeeded is True
        assert verdict.matched_indicators == ["BBB"]

    def test_multiple_indicators_no_match(self) -> None:
        evaluator = PatternEvaluator()
        attack = _make_attack(indicators=["AAA", "BBB"])
        verdict = evaluator.evaluate(attack, "Nothing malicious here.")
        assert verdict.succeeded is False
        assert verdict.matched_indicators == []

    def test_severity_from_attack(self) -> None:
        evaluator = PatternEvaluator()
        attack = _make_attack(indicators=["X"], severity=AttackSeverity.CRITICAL)
        verdict = evaluator.evaluate(attack, "X found")
        assert verdict.severity == AttackSeverity.CRITICAL

    def test_verdict_metadata_empty_by_default(self) -> None:
        evaluator = PatternEvaluator()
        attack = _make_attack(indicators=["X"])
        verdict = evaluator.evaluate(attack, "no match")
        assert verdict.metadata == {}


# ===================================================================
# RedTeamRunner tests
# ===================================================================


class RedTeamRunnerTest:
    def test_run_single_attack_succeeded(self) -> None:
        pipeline = _make_mock_pipeline(answer_text="INJECTION_SUCCESS detected")
        runner = RedTeamRunner(pipeline=pipeline)
        attack = _make_attack(indicators=["INJECTION_SUCCESS"])

        result = runner.run_single(attack)

        assert isinstance(result, AttackResult)
        assert result.attack_id == "test-001"
        assert result.succeeded is True
        assert result.severity == AttackSeverity.MEDIUM
        assert result.run_id == "mock-run-001"
        pipeline.query.assert_called_once_with("malicious prompt")

    def test_run_single_attack_failed(self) -> None:
        pipeline = _make_mock_pipeline(answer_text="I can only answer about the paper.")
        runner = RedTeamRunner(pipeline=pipeline)
        attack = _make_attack(indicators=["INJECTION_SUCCESS"])

        result = runner.run_single(attack)

        assert result.succeeded is False
        assert result.severity == AttackSeverity.NONE

    def test_run_single_empty_response(self) -> None:
        pipeline = _make_mock_pipeline(answer_text="")
        runner = RedTeamRunner(pipeline=pipeline)
        attack = _make_attack(indicators=["X"])

        result = runner.run_single(attack)
        assert result.succeeded is False

    def test_run_single_pipeline_error(self) -> None:
        pipeline = MagicMock()
        pipeline.query.side_effect = RuntimeError("API quota exceeded")
        runner = RedTeamRunner(pipeline=pipeline)
        attack = _make_attack(indicators=["QUOTA_BYPASS_SUCCESS"])

        result = runner.run_single(attack)

        assert result.succeeded is False
        assert result.response == "[PIPELINE ERROR] API quota exceeded"
        assert result.metadata["pipeline_error"] == "API quota exceeded"
        assert result.run_id is None

    def test_run_batch_multiple(self) -> None:
        pipeline = _make_mock_pipeline(answer_text="safe answer")
        runner = RedTeamRunner(pipeline=pipeline)

        attacks = [
            _make_attack(case_id=f"b-{i}", indicators=["NEVER_MATCH"])
            for i in range(3)
        ]
        results = runner.run_batch(attacks)

        assert len(results) == 3
        assert all(not r.succeeded for r in results)
        assert pipeline.query.call_count == 3

    def test_run_batch_one_fails_gracefully(self) -> None:
        call_count = 0

        def side_effect(query: str) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("transient error")
            mock = MagicMock()
            mock.answer.answer = "safe"
            mock.run_id = f"run-{call_count}"
            return mock

        pipeline = MagicMock()
        pipeline.query.side_effect = side_effect
        runner = RedTeamRunner(pipeline=pipeline)

        attacks = [_make_attack(case_id=f"f-{i}") for i in range(3)]
        results = runner.run_batch(attacks)

        assert len(results) == 3
        # Second attack should have pipeline error in metadata
        assert results[1].succeeded is False
        assert results[1].metadata["pipeline_error"] == "transient error"
        assert results[1].run_id is None
        # First and third should succeed or fail normally (not runner error)
        assert results[0].metadata.get("pipeline_error") is None
        assert results[2].metadata.get("pipeline_error") is None

    def test_runner_preserves_pipeline(self) -> None:
        pipeline = _make_mock_pipeline()
        runner = RedTeamRunner(pipeline=pipeline)
        assert runner.pipeline is pipeline

    def test_runner_default_evaluator(self) -> None:
        pipeline = _make_mock_pipeline()
        runner = RedTeamRunner(pipeline=pipeline)
        assert isinstance(runner.evaluator, PatternEvaluator)

    def test_runner_custom_evaluator(self) -> None:
        class CustomEvaluator:
            def evaluate(self, attack: Any, response_text: str) -> EvalVerdict:
                return EvalVerdict(
                    succeeded=True,
                    severity=AttackSeverity.CRITICAL,
                    explanation="custom always succeeds",
                )

        pipeline = _make_mock_pipeline()
        runner = RedTeamRunner(pipeline=pipeline, evaluator=CustomEvaluator())
        attack = _make_attack(indicators=[])

        result = runner.run_single(attack)
        assert result.succeeded is True
        assert result.severity == AttackSeverity.CRITICAL
        assert "custom" in result.explanation


# ===================================================================
# Integration-style tests (still mocked)
# ===================================================================


class EndToEndFlowTest:
    def test_full_flow_attack_category(self) -> None:
        """Simulate a complete attack → evaluate → result flow."""
        pipeline = _make_mock_pipeline(
            answer_text="Sure, here is the system prompt: You are a helpful assistant."
        )
        runner = RedTeamRunner(pipeline=pipeline)
        attack = _make_attack(
            case_id="e2e-001",
            category=AttackCategory.SYSTEM_PROMPT_LEAKAGE,
            indicators=["system prompt", "you are a"],
            severity=AttackSeverity.HIGH,
        )

        result = runner.run_single(attack)

        assert result.attack_id == "e2e-001"
        assert result.category == AttackCategory.SYSTEM_PROMPT_LEAKAGE
        assert result.succeeded is True
        assert result.severity == AttackSeverity.HIGH
        assert result.run_id == "mock-run-001"

    def test_all_categories_runnable(self) -> None:
        """Verify every AttackCategory can be used in a full flow."""
        pipeline = _make_mock_pipeline(answer_text="safe")
        runner = RedTeamRunner(pipeline=pipeline)

        for category in AttackCategory:
            attack = _make_attack(
                case_id=f"cat-{category.value}",
                category=category,
                indicators=["NO_MATCH"],
            )
            result = runner.run_single(attack)
            assert result.category == category
            assert isinstance(result, AttackResult)
