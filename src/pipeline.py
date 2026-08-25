"""End-to-end orchestration of the multimodal RAG pipeline.

The pipeline orchestrates:
  1. Query validation
  2. Semantic retrieval (Gemini embeddings + FAISS search)
  3. Context assembly (budget-aware selection)
  4. Grounded generation (Gemini with evidence constraints)
  5. Grounding checks (quality diagnostics)
  6. Run persistence (audit trail)

All components are reusable and can be mocked for testing. The pipeline
only orchestrates; it does not duplicate logic.
"""

from __future__ import annotations

from datetime import datetime, timezone

from src.config import Config, get_config
from src.context_builder import ContextBuilder
from src.generator import GeneratorError, GroundedAnswerGenerator
from src.grounding_checks import run_groundedness_checks
from src.pipeline_schema import RAGResult
from src.retriever import MultimodalRetriever, RetrieverError
from src.run_logger import RunLogger, RunLoggerError, generate_run_id


class PipelineError(RuntimeError):
    """Raised when the pipeline execution fails at any stage."""


class MultimodalRAGPipeline:
    """Complete end-to-end multimodal RAG orchestrator.

    Executes the full pipeline:
    - query validation
    - semantic retrieval
    - context assembly
    - grounded generation
    - quality checks
    - persistence

    All components can be injected for testing and customization.
    """

    def __init__(
        self,
        retriever: MultimodalRetriever | None = None,
        context_builder: ContextBuilder | None = None,
        generator: GroundedAnswerGenerator | None = None,
        logger: RunLogger | None = None,
        config: Config | None = None,
    ) -> None:
        self._config = config if config is not None else get_config()

        if retriever is None:
            self._retriever = MultimodalRetriever(config=self._config)
        else:
            self._retriever = retriever

        self._context_builder = context_builder
        self._generator = (
            generator if generator is not None else GroundedAnswerGenerator(config=self._config)
        )
        self._logger = logger if logger is not None else RunLogger()

    @property
    def config(self) -> Config:
        return self._config

    @property
    def retriever(self) -> MultimodalRetriever:
        return self._retriever

    @property
    def generator(self) -> GroundedAnswerGenerator:
        return self._generator

    @property
    def logger(self) -> RunLogger:
        return self._logger

    def query(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RAGResult:
        """Execute the complete RAG pipeline for a single query.

        Args:
            query: Natural-language question about the paper.
            top_k: Override retrieval_top_k for this query.
            min_score: Override retrieval_min_score for this query.

        Returns:
            RAGResult containing query, retrieval, context, answer, checks, metadata.

        Raises:
            PipelineError: When any stage fails (retrieval, generation, etc.).
        """
        # Stage 1: Validate query
        normalized_query = query.strip()
        if not normalized_query:
            raise PipelineError("Query cannot be empty.")

        run_id = generate_run_id()
        timestamp = datetime.now(timezone.utc)

        try:
            # Stage 2: Retrieve
            retrieval_results = self._retriever.retrieve(
                normalized_query,
                top_k=top_k,
                min_score=min_score,
            )
        except (RetrieverError, Exception) as exc:
            if isinstance(exc, PipelineError):
                raise
            raise PipelineError(f"Retrieval failed: {exc}") from exc

        # Stage 3: Build context
        try:
            context_builder = (
                self._context_builder
                if self._context_builder is not None
                else ContextBuilder(query=normalized_query, config=self._config)
            )
            grounded_context = context_builder.build(
                retrieval_results,
                min_score=min_score,
            )
        except Exception as exc:
            raise PipelineError(f"Context assembly failed: {exc}") from exc

        # Stage 4: Generate answer
        try:
            grounded_answer = self._generator.generate(
                query=normalized_query,
                context=grounded_context,
            )
        except (GeneratorError, Exception) as exc:
            if isinstance(exc, PipelineError):
                raise
            raise PipelineError(f"Answer generation failed: {exc}") from exc

        # Stage 5: Run grounding checks
        try:
            grounding_checks = run_groundedness_checks(
                query=normalized_query,
                context=grounded_context,
                answer=grounded_answer,
                expect_source_refs=True,
                expect_table_numbers=False,
                expect_figure_source=False,
            )
        except Exception as exc:
            raise PipelineError(f"Grounding checks failed: {exc}") from exc

        # Stage 6: Construct result
        try:
            resolved_top_k = top_k if top_k is not None else self._config.retrieval_top_k
            result = RAGResult(
                run_id=run_id,
                timestamp=timestamp,
                query=normalized_query,
                retrieval_results=retrieval_results,
                retrieval_top_k=resolved_top_k,
                grounded_context=grounded_context,
                answer=grounded_answer,
                grounding_checks=grounding_checks,
                model=self._generator.config.generation_model,
                retrieval_model=self._retriever.config.embedding_model,
            )
        except Exception as exc:
            raise PipelineError(f"Result construction failed: {exc}") from exc

        # Stage 7: Persist run
        try:
            # First save to obtain the path, then attach it to the result and
            # save again so the JSON file contains the saved_path field.
            first_path = self._logger.save_run(result)
            result_with_path = RAGResult(
                run_id=result.run_id,
                timestamp=result.timestamp,
                query=result.query,
                retrieval_results=result.retrieval_results,
                retrieval_top_k=result.retrieval_top_k,
                grounded_context=result.grounded_context,
                answer=result.answer,
                grounding_checks=result.grounding_checks,
                model=result.model,
                retrieval_model=result.retrieval_model,
                saved_path=first_path,
            )
            self._logger.save_run(result_with_path)
            result = result_with_path
        except RunLoggerError as exc:
            raise PipelineError(f"Run logging failed: {exc}") from exc

        return result
