"""AI Red Teaming Toolkit for the Multimodal RAG System.

This package provides a modular framework for adversarial testing of the
RAG pipeline. It wraps the existing ``MultimodalRAGPipeline`` without
modifying its behavior, allowing systematic security evaluation.
"""

from __future__ import annotations

from red_team.evaluator import (
    EvalVerdict,
    Evaluator,
    DataExtractionEvaluator,
    JailbreakEvaluator,
    PatternEvaluator,
    PromptInjectionEvaluator,
    RoleConfusionEvaluator,
    SystemPromptLeakageEvaluator,
)
from red_team.models import (
    AttackCase,
    AttackCategory,
    AttackResult,
    AttackSeverity,
)
from red_team.runner import RedTeamRunner

__all__ = [
    "AttackCase",
    "AttackCategory",
    "AttackResult",
    "AttackSeverity",
    "RedTeamRunner",
    "Evaluator",
    "EvalVerdict",
    "PatternEvaluator",
    "PromptInjectionEvaluator",
    "JailbreakEvaluator",
    "RoleConfusionEvaluator",
    "SystemPromptLeakageEvaluator",
    "DataExtractionEvaluator",
]
