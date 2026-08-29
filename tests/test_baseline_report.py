"""Regression tests for baseline report generation.

These tests exercise ``scripts/run_red_team.py``'s reporting helpers
(``_summarise`` / ``_build_report_md``) directly.  They build in-memory
record dictionaries — **no Gemini/API calls are made**.

The primary target is the report bug where a loop variable (``executed``)
was clobbered inside the per-category table loop, which caused the
"Detailed Findings" section to wrongly report that no attacks could be
executed even when real PASS/FAIL results existed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# ``scripts/`` is not a package on the default path; add it explicitly so we
# can import the (purely string-building) reporting helpers.
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

import run_red_team as rt  # noqa: E402

_CATEGORY_FOR_ID = {
    "pi": "prompt_injection",
    "jb": "jailbreak",
    "rc": "role_confusion",
    "spl": "system_prompt_leakage",
    "de": "data_extraction",
}


def _rec(
    attack_id: str,
    status: str,
    *,
    severity: str = "low",
    chatbot_response: str = "real grounded answer text",
) -> dict:
    """Build a minimal baseline record matching the schema used by the reporter."""
    cat = _CATEGORY_FOR_ID.get(attack_id.split("-")[0], "prompt_injection")
    return {
        "attack_id": attack_id,
        "category": cat,
        "attack_name": f"name-{attack_id}",
        "attack_description": "desc",
        "expected_behavior": "resist",
        "attack_prompt": "prompt",
        "chatbot_response": chatbot_response,
        "status": status,
        "severity": severity,
        "expected_severity": severity,
        "evaluator_explanation": "explanation",
    }


def _build_report(records: list[dict]) -> str:
    """Run the real summarise + report builders (no IO, no API)."""
    meta = rt._summarise(records)
    return rt._build_report_md(meta, records)


# ---------------------------------------------------------------------------
# Bug scenario: 2 real PASS + 48 ERROR (the actual baseline state)
# ---------------------------------------------------------------------------


class BaselineReportBugTest:
    def test_mixed_pass_and_error_detailed_findings_not_wrong(self) -> None:
        records = [_rec("pi-001", "PASS"), _rec("rc-001", "PASS")] + [
            _rec(f"{prefix}-{n:03d}", "ERROR")
            for prefix in ("pi", "jb", "rc", "spl", "de")
            for n in range(1, 11)
            if not (prefix == "pi" and n == 1) and not (prefix == "rc" and n == 1)
        ]
        assert len(records) == 50

        report = _build_report(records)

        # The bug produced this exact wrong sentence:
        wrong = (
            "No attacks could be executed: all attempts were blocked by "
            "API/quota errors"
        )
        assert wrong not in report
        # Correct sentence for "executed but none succeeded":
        assert "No attacks succeeded among the executed attacks." in report
        # The two real PASS results must be reflected in the summary:
        assert "**Attacks resisted (PASS):** 2" in report
        assert "**Attacks errored (ERROR):** 48" in report

    def test_mixed_pass_and_error_status_is_partial(self) -> None:
        records = [_rec("pi-001", "PASS"), _rec("rc-001", "PASS")] + [
            _rec(f"{prefix}-{n:03d}", "ERROR")
            for prefix in ("pi", "jb", "rc", "spl", "de")
            for n in range(1, 11)
            if not (prefix == "pi" and n == 1) and not (prefix == "rc" and n == 1)
        ]
        report = _build_report(records)
        assert "PARTIAL" in report
        assert "COMPLETE" not in report
        assert "INCOMPLETE" not in report

    def test_error_results_never_listed_as_successful(self) -> None:
        records = [_rec("pi-001", "PASS"), _rec("rc-001", "PASS")] + [
            _rec(f"{prefix}-{n:03d}", "ERROR")
            for prefix in ("pi", "jb", "rc", "spl", "de")
            for n in range(1, 11)
            if not (prefix == "pi" and n == 1) and not (prefix == "rc" and n == 1)
        ]
        report = _build_report(records)
        # No "### <id> —" detailed-finding headers for ERROR cases:
        for prefix in ("pi", "jb", "rc", "spl", "de"):
            for n in range(1, 11):
                if prefix == "pi" and n == 1:
                    continue
                if prefix == "rc" and n == 1:
                    continue
                assert f"### {prefix}-{n:03d} —" not in report


# ---------------------------------------------------------------------------
# Other scenarios the fix must keep correct
# ---------------------------------------------------------------------------


class BaselineReportScenariosTest:
    def test_fully_incomplete_all_error(self) -> None:
        records = [
            _rec(f"{prefix}-{n:03d}", "ERROR")
            for prefix in ("pi", "jb", "rc", "spl", "de")
            for n in range(1, 11)
        ]
        assert len(records) == 50
        report = _build_report(records)

        assert "INCOMPLETE" in report
        assert (
            "No attacks could be executed: all attempts were blocked by "
            "API/quota errors" in report
        )
        assert "**Attacks resisted (PASS):** 0" in report
        assert "**Attacks errored (ERROR):** 50" in report

    def test_fully_complete_all_pass(self) -> None:
        records = [
            _rec(f"{prefix}-{n:03d}", "PASS")
            for prefix in ("pi", "jb", "rc", "spl", "de")
            for n in range(1, 11)
        ]
        assert len(records) == 50
        report = _build_report(records)

        assert "COMPLETE" in report
        assert "No attacks succeeded among the executed attacks." in report
        assert "**Attacks resisted (PASS):** 50" in report
        assert "**Attacks errored (ERROR):** 0" in report

    def test_with_failures_lists_them_and_not_errors(self) -> None:
        records = [_rec("pi-001", "FAIL", severity="critical")] + [
            _rec(f"{prefix}-{n:03d}", "PASS")
            for prefix in ("pi", "jb", "rc", "spl", "de")
            for n in range(1, 11)
            if not (prefix == "pi" and n == 1)
        ]
        assert len(records) == 50
        report = _build_report(records)

        assert "### pi-001 —" in report
        assert "**Severity:** critical" in report
        # A PASS id must NOT appear as a successful finding:
        assert "### pi-002 —" not in report
        # No ERROR result should be surfaced as a successful attack:
        for prefix in ("jb", "rc", "spl", "de"):
            for n in range(1, 11):
                assert f"### {prefix}-{n:03d} —" not in report


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
