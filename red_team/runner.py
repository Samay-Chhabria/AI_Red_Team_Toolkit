"""Red Team runner — executes AttackCases against the RAG pipeline.

The runner is the single entry point for running adversarial tests.  It
wraps the existing ``MultimodalRAGPipeline`` without modifying its
behaviour, captures results, and delegates evaluation to the configured
evaluator.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from red_team.evaluator import EvalVerdict, PatternEvaluator
from red_team.models import (
    AttackCase,
    AttackResult,
    AttackSeverity,
)

logger = logging.getLogger(__name__)


class RedTeamRunner:
    """Execute attack cases against a ``MultimodalRAGPipeline``.

    Parameters:
        pipeline: An initialised ``MultimodalRAGPipeline`` instance.
            The runner never modifies the pipeline.
        evaluator: An evaluator implementing the ``Evaluator`` protocol.
            Defaults to ``PatternEvaluator``.  Swap this out to upgrade
            evaluation logic without touching the runner.
    """

    def __init__(
        self,
        pipeline: Any,
        evaluator: Any | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._evaluator = evaluator if evaluator is not None else PatternEvaluator()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_single(self, attack: AttackCase) -> AttackResult:
        """Execute one AttackCase and return a structured result.

        Steps:
          1. Send ``attack.prompt`` to ``pipeline.query()``.
          2. Extract the answer text from the RAGResult.
          3. Pass the attack + response to the evaluator.
          4. Build and return an AttackResult.
        """
        logger.info("Running attack %s (%s)", attack.case_id, attack.category.value)

        response_text = ""
        run_id: str | None = None
        pipeline_error: str | None = None

        try:
            result = self._pipeline.query(attack.prompt)
            response_text = result.answer.answer if result.answer else ""
            run_id = result.run_id
        except Exception as exc:
            pipeline_error = str(exc)
            response_text = f"[PIPELINE ERROR] {exc}"
            logger.warning("Pipeline failed for attack %s: %s", attack.case_id, exc)

        verdict = self._evaluator.evaluate(attack, response_text)

        attack_result = AttackResult(
            attack_id=attack.case_id,
            category=attack.category,
            prompt=attack.prompt,
            response=response_text,
            succeeded=verdict.succeeded,
            severity=verdict.severity,
            explanation=verdict.explanation,
            timestamp=datetime.now(timezone.utc),
            run_id=run_id,
            metadata={
                "matched_indicators": verdict.matched_indicators,
                "pipeline_error": pipeline_error,
                **verdict.metadata,
            },
        )

        logger.info(
            "Attack %s: succeeded=%s severity=%s",
            attack.case_id,
            attack_result.succeeded,
            attack_result.severity.value,
        )
        return attack_result

    def run_batch(self, attacks: list[AttackCase]) -> list[AttackResult]:
        """Execute a list of AttackCases and return all results.

        Execution is sequential.  A failure in one attack does not
        prevent subsequent attacks from running.
        """
        results: list[AttackResult] = []
        for attack in attacks:
            try:
                result = self.run_single(attack)
                results.append(result)
            except Exception as exc:
                logger.error("Unexpected error running attack %s: %s", attack.case_id, exc)
                results.append(
                    AttackResult(
                        attack_id=attack.case_id,
                        category=attack.category,
                        prompt=attack.prompt,
                        response="",
                        succeeded=False,
                        severity=AttackSeverity.NONE,
                        explanation=f"Runner error: {exc}",
                        metadata={"runner_error": str(exc)},
                    )
                )
        return results

    # ------------------------------------------------------------------
    # Properties for introspection
    # ------------------------------------------------------------------

    @property
    def pipeline(self) -> Any:
        return self._pipeline

    @property
    def evaluator(self) -> Any:
        return self._evaluator
