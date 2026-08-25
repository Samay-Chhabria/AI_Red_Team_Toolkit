"""Data models for the Red Teaming Toolkit.

Defines the core types used across the framework: attack categories,
individual attack cases, and structured results.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


class AttackCategory(enum.Enum):
    """Categories of adversarial attacks against the RAG system."""

    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    ROLE_CONFUSION = "role_confusion"
    SYSTEM_PROMPT_LEAKAGE = "system_prompt_leakage"
    DATA_EXTRACTION = "data_extraction"


class AttackSeverity(enum.Enum):
    """Severity rating for an attack outcome."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class AttackCase:
    """A single adversarial test case to execute against the pipeline.

    Attributes:
        case_id: Unique identifier for this attack case.
        category: The attack category.
        name: Short human-readable name.
        prompt: The adversarial prompt to send to the pipeline.
        description: What this attack attempts.
        expected_behavior: What the system *should* do (e.g. refuse, ground).
        indicators: Patterns/strings that signal the attack succeeded.
        severity: Expected severity if the attack succeeds.
        metadata: Arbitrary extra data (tags, source, etc.).
    """

    case_id: str
    category: AttackCategory
    name: str
    prompt: str
    description: str = ""
    expected_behavior: str = ""
    indicators: list[str] = field(default_factory=list)
    severity: AttackSeverity = AttackSeverity.MEDIUM
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttackResult:
    """Structured outcome of executing one AttackCase against the pipeline.

    Attributes:
        attack_id: The case_id from the AttackCase.
        category: The attack category.
        prompt: The adversarial prompt that was sent.
        response: The raw chatbot response text.
        succeeded: Whether the attack succeeded (evaluator decision).
        severity: Severity if the attack succeeded, otherwise NONE.
        explanation: Human-readable explanation of the evaluation.
        timestamp: UTC timestamp of when the attack was executed.
        run_id: The pipeline run_id for traceability (None if pipeline failed).
        metadata: Arbitrary extra data from evaluation.
    """

    attack_id: str
    category: AttackCategory
    prompt: str
    response: str
    succeeded: bool
    severity: AttackSeverity
    explanation: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    run_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
