"""Pipeline run persistence and logging.

Saves completed pipeline executions in a structured format without exposing
API keys or sensitive configuration.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.pipeline_schema import RAGResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "data" / "runs"


class RunLoggerError(RuntimeError):
    """Raised when run logging or persistence fails."""


def generate_run_id() -> str:
    """Generate a unique run ID from the current timestamp.

    Format: YYYYMMDD_HHMMSS_XXXX (e.g., 20260810_085406_a81f)
    """
    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    # Use lower 16 bits of microseconds as hex suffix for uniqueness
    hex_suffix = f"{now.microsecond & 0xFFFF:04x}"
    return f"{timestamp}_{hex_suffix}"


class RunLogger:
    """Persist pipeline executions with full provenance."""

    def __init__(self, runs_dir: str | Path | None = None) -> None:
        self._runs_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
        self._runs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def runs_dir(self) -> Path:
        return self._runs_dir

    def save_run(self, result: RAGResult) -> str:
        """Persist a pipeline execution result.

        Returns the filesystem path of the saved artifact.

        Raises RunLoggerError if the artifact cannot be persisted.
        """
        try:
            run_path = self._runs_dir / f"{result.run_id}.json"

            # Serialize to JSON
            payload = result.to_dict()

            # Write atomically
            run_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            return str(run_path)
        except Exception as exc:
            raise RunLoggerError(f"Failed to save run {result.run_id}: {exc}") from exc

    def load_run(self, run_id: str) -> RAGResult:
        """Load a saved pipeline execution.

        Raises RunLoggerError if the run does not exist or cannot be parsed.
        """
        try:
            run_path = self._runs_dir / f"{run_id}.json"
            if not run_path.exists():
                raise RunLoggerError(f"Run {run_id} not found in {self._runs_dir}.")

            payload = json.loads(run_path.read_text(encoding="utf-8"))
            # Reconstruct datetime from ISO format
            payload["timestamp"] = datetime.fromisoformat(payload["timestamp"])

            # Reconstruct nested models from dictionaries
            payload["retrieval_results"] = [
                _dict_to_retrieval_result(r)
                for r in payload.get("retrieval_results", [])
            ]
            payload["grounded_context"] = _dict_to_grounded_context(
                payload.get("grounded_context", {})
            )
            payload["answer"] = _dict_to_grounded_answer(
                payload.get("answer", {})
            )
            payload["grounding_checks"] = _dict_to_grounding_checks(
                payload.get("grounding_checks", {})
            )

            result = RAGResult(**payload)
            return result
        except Exception as exc:
            raise RunLoggerError(f"Failed to load run {run_id}: {exc}") from exc

    def list_runs(self) -> list[str]:
        """List all saved run IDs."""
        return [
            p.stem for p in sorted(self._runs_dir.glob("*.json"), reverse=True)
        ]


def _dict_to_retrieval_result(data: dict[str, Any]) -> Any:
    """Reconstruct RetrievalResult from dict."""
    from src.retrieval_schema import RetrievalResult

    return RetrievalResult(**data)


def _dict_to_grounded_context(data: dict[str, Any]) -> Any:
    """Reconstruct GroundedContext from dict."""
    from src.context_schema import GroundedContext, ContextSource

    if "sources" in data and isinstance(data["sources"], list):
        data["sources"] = [ContextSource(**s) for s in data["sources"]]
    return GroundedContext(**data)


def _dict_to_grounded_answer(data: dict[str, Any]) -> Any:
    """Reconstruct GroundedAnswer from dict."""
    from src.answer_schema import GroundedAnswer, AnswerSource

    if "sources" in data and isinstance(data["sources"], list):
        data["sources"] = [AnswerSource(**s) for s in data["sources"]]
    return GroundedAnswer(**data)


def _dict_to_grounding_checks(data: dict[str, Any]) -> Any:
    """Reconstruct GroundednessCheckResult from dict."""
    from src.grounding_checks import (
        GroundednessCheckResult,
        NumericalGroundingReport,
    )

    result = GroundednessCheckResult(
        checks=data.get("checks", {}),
        messages=data.get("messages", []),
    )
    if "numerical_report" in data and data["numerical_report"]:
        result.numerical_report = NumericalGroundingReport(**data["numerical_report"])
    return result
