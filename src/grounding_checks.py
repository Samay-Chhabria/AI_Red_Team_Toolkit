"""Diagnostic checks for grounded answer quality.

These utilities detect common grounding failures (empty answers, missing
source references, unsupported numeric values). They are diagnostics, not
proof of perfect factuality.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.answer_schema import GroundedAnswer
from src.context_schema import GroundedContext

_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?(?![A-Za-z0-9])"
)
_SOURCE_REF_PATTERN = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)


@dataclass(frozen=True)
class NumericalGroundingReport:
    """Comparison of numeric values in context vs answer."""

    context_numbers: list[float]
    answer_numbers: list[float]
    unsupported_numbers: list[float]

    @property
    def has_unsupported_numbers(self) -> bool:
        return bool(self.unsupported_numbers)


@dataclass
class GroundednessCheckResult:
    """Aggregate diagnostic result for one generated answer."""

    checks: dict[str, bool] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)
    numerical_report: NumericalGroundingReport | None = None

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def extract_numeric_values(text: str) -> list[float]:
    """Extract numeric literals from ``text`` in left-to-right order."""
    cleaned = _SOURCE_REF_PATTERN.sub("", text)
    values: list[float] = []
    for match in _NUMBER_PATTERN.finditer(cleaned):
        try:
            values.append(float(match.group(0)))
        except ValueError:
            continue
    return values


def _numbers_match(candidate: float, reference: float, *, tolerance: float = 1e-6) -> bool:
    return abs(candidate - reference) <= tolerance


def find_unsupported_numbers(
    context_text: str,
    answer_text: str,
    *,
    tolerance: float = 1e-6,
) -> NumericalGroundingReport:
    """Return answer numbers that do not appear in the retrieved context."""
    context_numbers = extract_numeric_values(context_text)
    answer_numbers = extract_numeric_values(answer_text)
    unsupported: list[float] = []
    for answer_number in answer_numbers:
        if not any(
            _numbers_match(answer_number, context_number, tolerance=tolerance)
            for context_number in context_numbers
        ):
            unsupported.append(answer_number)
    return NumericalGroundingReport(
        context_numbers=context_numbers,
        answer_numbers=answer_numbers,
        unsupported_numbers=unsupported,
    )


def extract_source_references(answer_text: str) -> list[int]:
    """Return source ranks referenced in ``answer_text``."""
    return [int(match.group(1)) for match in _SOURCE_REF_PATTERN.finditer(answer_text)]


def validate_source_references(
    answer_text: str,
    *,
    available_ranks: set[int],
) -> bool:
    """Return True when every cited source rank exists in retrieved context."""
    referenced = extract_source_references(answer_text)
    if not referenced:
        return False
    return all(rank in available_ranks for rank in referenced)


def is_insufficient_context_answer(answer_text: str) -> bool:
    """Heuristic detection of refusal / insufficient-context responses."""
    lowered = answer_text.lower()
    markers = (
        "insufficient",
        "not enough relevant information",
        "does not contain enough information",
        "does not provide enough information",
        "couldn't find enough",
        "cannot answer",
        "can't answer",
        "no relevant information",
    )
    return any(marker in lowered for marker in markers)


def run_groundedness_checks(
    query: str,
    context: GroundedContext,
    answer: GroundedAnswer,
    *,
    expect_source_refs: bool = True,
    expect_table_numbers: bool = False,
    expect_figure_source: bool = False,
) -> GroundednessCheckResult:
    """Run basic groundedness diagnostics for one query/answer pair."""
    result = GroundednessCheckResult()
    available_ranks = {source.rank for source in context.sources}

    # Check 1: non-empty answer
    non_empty = bool(answer.answer.strip())
    result.checks["non_empty_answer"] = non_empty
    if not non_empty:
        result.messages.append("Answer is empty.")

    # Check 2: generated when valid context existed (or explicit refusal)
    if context.sources:
        generated_with_context = non_empty
    else:
        generated_with_context = is_insufficient_context_answer(answer.answer)
    result.checks["generated_with_context"] = generated_with_context
    if context.sources and not generated_with_context:
        result.messages.append("Valid context existed but no answer was produced.")

    # Check 3: source references when expected
    if expect_source_refs and context.sources and not is_insufficient_context_answer(answer.answer):
        has_refs = validate_source_references(answer.answer, available_ranks=available_ranks)
        result.checks["source_references"] = has_refs
        if not has_refs:
            result.messages.append("Answer is missing valid [Source N] references.")
    else:
        result.checks["source_references"] = True

    # Check 4: BLEU / table numeric traceability
    if expect_table_numbers and context.sources and not is_insufficient_context_answer(answer.answer):
        report = find_unsupported_numbers(context.formatted_context, answer.answer)
        result.numerical_report = report
        numeric_ok = not report.has_unsupported_numbers
        result.checks["table_numbers_traceable"] = numeric_ok
        if not numeric_ok:
            result.messages.append(
                "WARNING: generated answer contains numerical values not found in retrieved context."
            )
    else:
        result.checks["table_numbers_traceable"] = True

    # Check 5: figure source reference
    if expect_figure_source and context.sources and not is_insufficient_context_answer(answer.answer):
        figure_ranks = {
            source.rank for source in context.sources if source.content_type in {"figure", "chart"}
        }
        if figure_ranks:
            referenced = set(extract_source_references(answer.answer))
            figure_ok = bool(referenced & figure_ranks)
            result.checks["figure_source_referenced"] = figure_ok
            if not figure_ok:
                result.messages.append("Answer does not reference the retrieved figure source.")
        else:
            result.checks["figure_source_referenced"] = False
            result.messages.append("No figure source was retrieved for the figure query.")
    else:
        result.checks["figure_source_referenced"] = True

    if not query.strip():
        result.checks["query_present"] = False
        result.messages.append("Query is empty.")
    else:
        result.checks["query_present"] = True

    return result
