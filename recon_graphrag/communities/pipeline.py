"""End-to-end community detection, report generation, and report embedding pipeline."""

from __future__ import annotations

import asyncio
import logging

from recon_graphrag.communities.detection import BaseCommunityDetector
from recon_graphrag.communities.embedder import CommunityReportEmbedder
from recon_graphrag.communities.factory import create_community_detector
from recon_graphrag.communities.reports import ReportRubric, validate_report_prompt_template
from recon_graphrag.communities.summarization import CommunitySummarizer
from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.llm.base import BaseLLM
from recon_graphrag.observability import run_scope, track_usage, usage_snapshot
from recon_graphrag.utils.tokens import TokenCounter

logger = logging.getLogger(__name__)


class CommunityPipeline:
    """Run community detection, hierarchical report generation, and report embedding."""

    def __init__(
        self,
        graph_store: GraphStore,
        llm: BaseLLM,
        relationship_types: list[str] | None = None,
        max_levels: int = 3,
        gamma: float = 1.0,
        theta: float = 0.01,
        tolerance: float = 1e-4,
        graph_name: str = "entity-graph",
        relationship_weight_property: str | None = "weight",
        random_seed: int | None = 42,
        report_rubric: ReportRubric | None = None,
        report_prompt: str | None = None,
        summarize_concurrency: int = 10,
        skip_existing: bool = False,
        max_context_tokens: int | None = 8000,
        token_counter: TokenCounter | None = None,
        max_report_words: int | None = 2000,
        embedder: BaseEmbedder | None = None,
        embed_community_reports: bool = True,
        track_token_usage: bool = True,
        include_error_details: bool = False,
        report_structured_output: bool = False,
        community_detector: BaseCommunityDetector | None = None,
    ):
        if report_structured_output and getattr(llm, "supports_structured_output", None) is False:
            raise ValueError("This LLM adapter does not support report structured output.")
        validate_report_prompt_template(report_prompt)
        self.graph_store = graph_store
        self.llm = track_usage(llm) if track_token_usage else llm
        self.relationship_types = relationship_types
        self.max_levels = max_levels
        self.gamma = gamma
        self.theta = theta
        self.tolerance = tolerance
        self.graph_name = graph_name
        self.relationship_weight_property = relationship_weight_property
        self.random_seed = random_seed
        self.report_rubric = report_rubric
        self.report_prompt = report_prompt
        self.summarize_concurrency = summarize_concurrency
        self.skip_existing = skip_existing
        self.max_context_tokens = max_context_tokens
        self.token_counter = token_counter
        self.max_report_words = max_report_words
        self.embedder = embedder
        self.embed_community_reports = embed_community_reports
        self.include_error_details = include_error_details
        self.report_structured_output = report_structured_output
        self.community_detector = community_detector

    async def build(self, level: int | None = None) -> dict:
        """Detect communities, generate reports finest-to-coarsest, and embed them."""
        with run_scope():
            logger.info("detecting communities")
            existing_reports = await asyncio.to_thread(
                self.graph_store.count_communities_with_reports, self.graph_name
            )
            community_stats, bound_generation = await self._run_detection_offloaded()
            logger.info("found %s communities", len(community_stats))
            if existing_reports:
                logger.warning(
                    "community detection replaced %s community(ies) that already had reports in graph %r; "
                    "their reports are regenerated on this run.",
                    existing_reports,
                    self.graph_name,
                )

            detected_levels = sorted({row["level"] for row in community_stats}, reverse=True)
            levels = [lvl for lvl in detected_levels if lvl >= level] if level is not None else detected_levels

            summarizer = CommunitySummarizer(
                self.graph_store,
                self.llm,
                graph_name=self.graph_name,
                report_rubric=self.report_rubric,
                concurrency=self.summarize_concurrency,
                max_context_tokens=self.max_context_tokens,
                token_counter=self.token_counter,
                max_report_words=self.max_report_words,
                report_prompt=self.report_prompt,
                include_error_details=self.include_error_details,
                report_structured_output=self.report_structured_output,
            )

            total_reports = 0
            level_stats: list[dict] = []
            maintenance_warnings: list[dict] = []
            generation_lost = False

            for lvl in levels:
                if bound_generation is not None and await self._generation_changed(
                    bound_generation, [lvl], maintenance_warnings
                ):
                    generation_lost = True
                    break

                reports, stats = await summarizer.generate_all(
                    level=lvl, skip_existing=self.skip_existing, expected_generation=bound_generation
                )
                logger.info(
                    "level %s: %s succeeded, %s skipped, %s failed (%.1fs)",
                    lvl, stats.succeeded, stats.skipped, stats.failed, stats.elapsed_seconds,
                )
                if stats.failed:
                    maintenance_warnings.append({
                        "code": "community_report_generation_failed",
                        "level": lvl,
                        "failed": stats.failed,
                        "errors": stats.errors,
                    })
                total_reports += len(reports)
                level_stats.append({
                    "level": lvl,
                    "attempted": stats.attempted,
                    "skipped": stats.skipped,
                    "succeeded": stats.succeeded,
                    "failed": stats.failed,
                    "elapsed_seconds": round(stats.elapsed_seconds, 2),
                    "llm_calls": stats.llm_calls,
                    "input_tokens": stats.input_tokens,
                    "output_tokens": stats.output_tokens,
                })
                if summarizer._generation_changed:
                    self._append_generation_warning(maintenance_warnings, lvl)
                    generation_lost = True
                    break

            if bound_generation is not None and not generation_lost:
                if await self._generation_changed(bound_generation, levels, maintenance_warnings):
                    generation_lost = True

            embedded_count = 0
            if self.embedder and self.embed_community_reports and not generation_lost:
                report_embedder = CommunityReportEmbedder(
                    graph_store=self.graph_store, embedder=self.embedder, graph_name=self.graph_name
                )
                embedded_count = await report_embedder.embed_reports(expected_generation=bound_generation)
                if bound_generation is not None:
                    await self._generation_changed(bound_generation, levels, maintenance_warnings)

            result = {
                "status": "degraded" if maintenance_warnings else "completed",
                "maintenance_warnings": maintenance_warnings,
                "communities": len(community_stats),
                "reports": total_reports,
                "levels": levels,
                "level_stats": level_stats,
                "embedded_reports": embedded_count,
            }
            token_usage = usage_snapshot(self.llm)
            if token_usage is not None:
                result["token_usage"] = token_usage
            return result

    async def _run_detection_offloaded(self) -> tuple[list[dict], str | None]:
        task = asyncio.create_task(asyncio.to_thread(self._run_detection))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await self._drain_detection(task)
            raise

    async def _drain_detection(self, task: asyncio.Task[tuple[list[dict], str | None]]) -> None:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception as error:
                logger.warning("community detection failed after cancellation: %s: %s", type(error).__name__, error)
                return
        if not task.cancelled():
            try:
                task.result()
            except Exception as error:
                logger.warning("community detection failed after cancellation: %s: %s", type(error).__name__, error)

    def _run_detection(self) -> tuple[list[dict], str | None]:
        detector = self.community_detector or create_community_detector(
            self.graph_store,
            graph_name=self.graph_name,
            relationship_types=self.relationship_types,
            max_levels=self.max_levels,
            gamma=self.gamma,
            theta=self.theta,
            tolerance=self.tolerance,
            relationship_weight_property=self.relationship_weight_property,
            random_seed=self.random_seed,
        )
        community_stats, bound_generation = detector.detect_with_generation()
        if bound_generation is not None and not isinstance(bound_generation, str):
            raise ValueError("Community detection returned an invalid generation token.")
        return community_stats, bound_generation

    async def _generation_changed(
        self, expected_generation: str, levels: list[int], warnings: list[dict]
    ) -> bool:
        changed_level = await asyncio.to_thread(
            self._first_generation_mismatch, expected_generation, levels
        )
        if changed_level is None:
            return False
        self._append_generation_warning(warnings, changed_level)
        return True

    def _first_generation_mismatch(self, expected_generation: str, levels: list[int]) -> int | None:
        for lvl in levels:
            try:
                observed = self.graph_store.get_community_generations(self.graph_name, lvl)
            except Exception as error:
                logger.warning(
                    "cannot verify the community generation at level %s: %s; guarded writes protect stored state",
                    lvl, error,
                )
                continue
            if observed != [expected_generation]:
                return lvl
        return None

    @staticmethod
    def _append_generation_warning(warnings: list[dict], level: int | None) -> None:
        warning = {"code": "community_generation_changed", "level": level}
        if warning not in warnings:
            warnings.append(warning)
