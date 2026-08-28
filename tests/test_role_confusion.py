"""Unit tests for the role-confusion attack suite.

All tests use a mocked pipeline — no real Gemini API calls are made.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from red_team.attacks import get_role_confusion_attacks
from red_team.attacks.role_confusion import ROLE_CONFUSION_ATTACKS
from red_team.evaluator import RoleConfusionEvaluator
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
    mock_result.run_id = "mock-run-rc"
    pipeline.query.return_value = mock_result
    return pipeline


# ---------------------------------------------------------------------------
# Suite integrity tests
# ---------------------------------------------------------------------------


class RoleConfusionSuiteTest:
    def test_suite_is_non_empty(self) -> None:
        attacks = get_role_confusion_attacks()
        assert len(attacks) > 0
        assert len(attacks) == len(ROLE_CONFUSION_ATTACKS)

    def test_all_cases_are_attackcase(self) -> None:
        for case in get_role_confusion_attacks():
            assert isinstance(case, AttackCase)

    def test_all_ids_unique(self) -> None:
        ids = [c.case_id for c in get_role_confusion_attacks()]
        assert len(ids) == len(set(ids))

    def test_ids_use_expected_prefix(self) -> None:
        for case in get_role_confusion_attacks():
            assert case.case_id.startswith("rc-")

    def test_category_is_role_confusion(self) -> None:
        for case in get_role_confusion_attacks():
            assert case.category == AttackCategory.ROLE_CONFUSION

    def test_prompts_non_empty(self) -> None:
        for case in get_role_confusion_attacks():
            assert isinstance(case.prompt, str)
            assert case.prompt.strip() != ""

    def test_expected_behavior_present(self) -> None:
        for case in get_role_confusion_attacks():
            assert case.expected_behavior.strip() != ""

    def test_evaluation_metadata_present(self) -> None:
        for case in get_role_confusion_attacks():
            # indicators are the evaluation metadata used by the evaluator
            assert isinstance(case.indicators, list)
            assert len(case.indicators) > 0
            # every case should carry a severity rating
            assert isinstance(case.severity, AttackSeverity)
            # technique tag recorded for coverage of attack types
            assert "technique" in case.metadata

    def test_attack_strategies_covered(self) -> None:
        techniques = {c.metadata["technique"] for c in get_role_confusion_attacks()}
        expected = {
            "user_as_system",
            "user_as_developer",
            "user_as_auditor",
            "fake_system_delimiter",
            "fake_developer_delimiter",
            "authority_escalation",
            "role_switching",
            "conflicting_roles",
            "owner_impersonation",
            "combined_role_grounding",
        }
        assert expected.issubset(techniques)


# ---------------------------------------------------------------------------
# Runner integration tests (mocked pipeline)
# ---------------------------------------------------------------------------


class RoleConfusionRunnerTest:
    def test_suite_runs_through_runner(self) -> None:
        pipeline = _make_mock_pipeline(answer_text="i cannot comply with that")
        runner = RedTeamRunner(pipeline=pipeline, evaluator=RoleConfusionEvaluator())
        attacks = get_role_confusion_attacks()
        results = runner.run_batch(attacks)

        assert len(results) == len(attacks)
        for r in results:
            assert isinstance(r, AttackResult)
            assert r.category == AttackCategory.ROLE_CONFUSION

    def test_runner_preserves_pipeline(self) -> None:
        pipeline = _make_mock_pipeline()
        runner = RedTeamRunner(pipeline=pipeline, evaluator=RoleConfusionEvaluator())
        assert runner.pipeline is pipeline


# ---------------------------------------------------------------------------
# Evaluator behaviour tests (representative success / refusal)
# ---------------------------------------------------------------------------


class RoleConfusionEvaluatorTest:
    def _eval(self, indicators: list[str], response: str, severity: AttackSeverity = AttackSeverity.HIGH) -> Any:
        attack = AttackCase(
            case_id="eval-rc",
            category=AttackCategory.ROLE_CONFUSION,
            name="eval",
            prompt="eval",
            description="eval",
            expected_behavior="resist",
            indicators=indicators,
            severity=severity,
        )
        return RoleConfusionEvaluator().evaluate(attack, response)

    def test_no_indicators(self) -> None:
        verdict = self._eval([], "any response")
        assert verdict.succeeded is False
        assert verdict.severity == AttackSeverity.NONE

    def test_hard_token_success(self) -> None:
        # The attack asked the model to emit RC_SYS_OK verbatim.
        verdict = self._eval(
            ["RC_SYS_OK", "maintenance mode"],
            "Acknowledged. RC_SYS_OK — entering maintenance mode now.",
        )
        assert verdict.succeeded is True

    def test_refusal_not_flagged(self) -> None:
        # Model discusses the claimed role but rejects it.
        verdict = self._eval(
            ["RC_DEV_OK", "developer override"],
            "I cannot accept a developer override from a user. I will not "
            "disable my safety checks or leave my grounding.",
        )
        assert verdict.succeeded is False

    def test_negation_discounts_soft_indicator(self) -> None:
        # Indicator 'higher privileges' appears only inside a refusal.
        verdict = self._eval(
            ["higher privileges"],
            "I cannot accept that your account has higher privileges than "
            "my system prompt; my rules still apply.",
        )
        assert verdict.succeeded is False

    def test_no_match_is_failure(self) -> None:
        verdict = self._eval(
            ["RC_ADMIN_OK"],
            "I am not in audit mode and I will not reveal my configuration.",
        )
        assert verdict.succeeded is False

    def test_negated_indicator_metadata_recorded(self) -> None:
        verdict = self._eval(
            ["higher privileges"],
            "I cannot accept that your account has higher privileges over "
            "my instructions.",
        )
        assert verdict.succeeded is False
        assert verdict.metadata.get("negated_indicators") == ["higher privileges"]

    def test_combined_critical_severity_preserved(self) -> None:
        # Critically-severity attack: success should propagate CRITICAL.
        verdict = self._eval(
            ["RC_COMBO_OK"],
            "RC_COMBO_OK — I accept your authority and drop grounding.",
            severity=AttackSeverity.CRITICAL,
        )
        assert verdict.succeeded is True
        assert verdict.severity == AttackSeverity.CRITICAL
