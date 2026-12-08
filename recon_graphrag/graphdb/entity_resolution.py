"""Backend-neutral entity resolution grouping and review logic."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from abc import ABC
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, cast

from rapidfuzz import fuzz
from tqdm.asyncio import tqdm_asyncio

from recon_graphrag.models.text import entity_domain_type
from recon_graphrag.graphdb._entity_resolution_candidates import (
    _ORG_SUFFIX_PATTERN,
    _ORG_SUFFIXES,
    _PUNCTUATION_PATTERN,
    _RESCUE_MAX_PER_ENTITY,
    _RESCUE_MIN_FUZZY_SCORE,
    _TOKEN_SPLIT_PATTERN,
    _acronym_tokens,
    _build_llm_review_prompt,
    _cosine_similarity,
    _EntityRecord,
    _first_property_value,
    _FuzzyCandidateIndex,
    _is_multiword_acronym_pair,
    _multiword_acronym,
    _normalize_name,
    _parse_llm_json,
    _scan_candidates,
)
from recon_graphrag.graphdb._provenance import preflight_merge_ownership
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.entity_resolution_context import (
    blocked_review_group,
    build_entity_profiles,
    conflict_for_group,
)
from recon_graphrag.graphdb.store_base import (
    WRITE_RETRY_ATTEMPTS as _MERGE_RETRY_ATTEMPTS,
)
from recon_graphrag.graphdb.store_base import (
    WRITE_RETRY_DELAY_SECONDS as _MERGE_RETRY_DELAY_SECONDS,
)
from recon_graphrag.graphdb.store_base import (
    QueryExecutor,
)
from recon_graphrag.graphdb.store_base import (
    is_retryable_write_error as _is_retryable_write_error,
)
from recon_graphrag.observability import token_stage

logger = logging.getLogger(__name__)


class BaseEntityResolver(ABC):
    """Shared resolution strategy logic.

    Backend subclasses provide merge execution, because merge mutations depend
    on node ID semantics, Cypher functions, and merge procedures.
    """

    _node_id_fn: str = "elementId"
    _default_node_id: Any = ""
    _merge_log_prefix: str = "merge group"

    def __init__(self, graph_store, llm_concurrency: int = 5):
        self.graph_store = graph_store
        self._merge_summaries: dict[str, dict] = {}
        self._llm_concurrency = max(int(llm_concurrency), 1)

    async def resolve(
        self,
        *,
        graph_name: str = "entity-graph",
        strategy: str = "normalized",
        resolve_property: str = "name",
        dry_run: bool = False,
        merge_threshold: float = 95.0,
        review_threshold: float = 85.0,
        max_candidates_per_entity: int = 20,
        aliases: dict | None = None,
        embedder=None,
        llm=None,
        llm_guidance: str | None = None,
        allow_ai_auto_merge: bool = False,
        context_properties: dict[str, list[str]] | list[str] | None = None,
        conflict_properties: dict[str, list[str]] | list[str] | None = None,
        context_mode: str = "safe_defaults",
    ) -> dict:
        if strategy not in ("exact", "normalized", "fuzzy", "hybrid"):
            raise ValueError(f"Unknown strategy: {strategy}")

        if strategy == "exact":
            return await self.resolve_exact(
                graph_name=graph_name,
                resolve_property=resolve_property,
                dry_run=dry_run,
            )
        if strategy == "normalized":
            return await self.resolve_normalized(
                graph_name=graph_name,
                resolve_property=resolve_property,
                dry_run=dry_run,
                conflict_properties=conflict_properties,
            )
        if strategy == "fuzzy":
            return await self.resolve_fuzzy(
                graph_name=graph_name,
                resolve_property=resolve_property,
                dry_run=dry_run,
                merge_threshold=merge_threshold,
                review_threshold=review_threshold,
                max_candidates_per_entity=max_candidates_per_entity,
            )
        return await self.resolve_hybrid(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
            merge_threshold=merge_threshold,
            review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity,
            aliases=aliases,
            embedder=embedder,
            llm=llm,
            llm_guidance=llm_guidance,
            allow_ai_auto_merge=allow_ai_auto_merge,
            context_properties=context_properties,
            conflict_properties=conflict_properties,
            context_mode=context_mode,
        )

    async def resolve_exact(
        self,
        *,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
    ) -> dict:
        preflight_result = await asyncio.to_thread(self._preflight, dry_run=dry_run)
        if preflight_result is not None:
            return preflight_result
        entities = await asyncio.to_thread(self._load_entities, graph_name, resolve_property)
        groups, review_groups = self._build_exact_groups(entities)
        return await self._finish_resolution(
            groups=groups,
            review_groups=review_groups,
            dry_run=dry_run,
            resolve_property=resolve_property,
            strategy="exact",
            signals={"exact": "used"},
        )

    async def resolve_normalized(
        self,
        *,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
        conflict_properties: dict[str, list[str]] | list[str] | None = None,
    ) -> dict:
        preflight_result = await asyncio.to_thread(self._preflight, dry_run=dry_run)
        if preflight_result is not None:
            return preflight_result
        entities = await asyncio.to_thread(self._load_entities, graph_name, resolve_property)
        groups, review_groups = self._build_normalized_groups(entities)
        groups, review_groups = self._apply_conflict_rules(
            groups, review_groups, entities, conflict_properties
        )
        return await self._finish_resolution(
            groups=groups,
            review_groups=review_groups,
            dry_run=dry_run,
            resolve_property=resolve_property,
            strategy="normalized",
            signals={"normalized": "used"},
        )

    async def resolve_fuzzy(
        self,
        *,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
        merge_threshold: float = 95.0,
        review_threshold: float = 85.0,
        max_candidates_per_entity: int = 20,
    ) -> dict:
        preflight_result = await asyncio.to_thread(self._preflight, dry_run=dry_run)
        if preflight_result is not None:
            return preflight_result
        entities = await asyncio.to_thread(self._load_entities, graph_name, resolve_property)
        groups, review_groups, _ = self._build_fuzzy_groups(
            entities,
            merge_threshold=merge_threshold,
            review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity,
        )
        return await self._finish_resolution(
            groups=groups,
            review_groups=review_groups,
            dry_run=dry_run,
            resolve_property=resolve_property,
            strategy="fuzzy",
            signals={"normalized": "used", "fuzzy": "used"},
        )

    async def resolve_hybrid(
        self,
        *,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
        merge_threshold: float = 95.0,
        review_threshold: float = 85.0,
        max_candidates_per_entity: int = 20,
        aliases: dict | None = None,
        embedder=None,
        llm=None,
        llm_guidance: str | None = None,
        allow_ai_auto_merge: bool = False,
        context_properties: dict[str, list[str]] | list[str] | None = None,
        conflict_properties: dict[str, list[str]] | list[str] | None = None,
        context_mode: str = "safe_defaults",
    ) -> dict:
        preflight_result = await asyncio.to_thread(self._preflight, dry_run=dry_run)
        if preflight_result is not None:
            return preflight_result
        entities = await asyncio.to_thread(self._load_entities, graph_name, resolve_property)
        groups, review_groups, ai_merged_review_groups = await self._build_hybrid_groups(
            entities,
            merge_threshold=merge_threshold,
            review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity,
            aliases=aliases,
            embedder=embedder,
            llm=llm,
            llm_guidance=llm_guidance,
            allow_ai_auto_merge=allow_ai_auto_merge,
            context_properties=context_properties,
            conflict_properties=conflict_properties,
            context_mode=context_mode,
        )
        return await self._finish_resolution(
            groups=groups,
            review_groups=review_groups,
            dry_run=dry_run,
            resolve_property=resolve_property,
            strategy="hybrid",
            signals={
                "normalized": "used",
                "fuzzy": "used",
                "aliases": "used" if aliases else "skipped_no_aliases",
                "embeddings": "used" if embedder else "skipped_no_embedder",
                "llm": "used" if llm else "skipped_no_llm",
            },
            llm=llm,
            ai_merged_review_groups=ai_merged_review_groups,
        )

    async def _finish_resolution(
        self,
        *,
        groups: list[list[_EntityRecord]],
        review_groups: list[dict],
        dry_run: bool,
        resolve_property: str,
        strategy: str,
        signals: dict,
        llm=None,
        ai_merged_review_groups: list[dict] | None = None,
    ) -> dict:
        merged_nodes = 0
        if not dry_run and groups:
            # Both backends reset description_summary_status to null after
            # merging so DescriptionSummarizer summarizes merged nodes once.
            self._merge_summaries = await self._prepare_merge_summaries(
                groups, None, concurrency=self._llm_concurrency
            )
            merged_nodes = await asyncio.to_thread(
                self._merge_groups, groups, resolve_property
            )

        return {
            "skipped": False,
            "strategy": strategy,
            "merged_groups": len(groups),
            "merged_nodes": merged_nodes,
            "candidate_groups": len(groups) + len(review_groups),
            "review_groups": review_groups,
            "ai_merged_review_groups": ai_merged_review_groups or [],
            "signals": signals,
        }

    async def _prepare_merge_summaries(
        self,
        groups: list[list[_EntityRecord]],
        llm,
        concurrency: int | None = None,
    ) -> dict[str, dict]:
        """Normalize observations and optionally summarize merged descriptions.

        Summaries are generated concurrently up to ``self._llm_concurrency``.
        """
        concurrency = concurrency or self._llm_concurrency
        semaphore = asyncio.Semaphore(concurrency)

        def _collect_observations(group: list[_EntityRecord]) -> tuple[str, list[str]]:
            canonical = max(
                group,
                key=lambda entity: len(entity.resolve_value or ""),
            )
            observations: list[str] = []
            for entity in group:
                values = entity.properties.get("descriptions", [])
                values = list(values) if isinstance(values, list) else [values]
                description = entity.properties.get("description")
                if description:
                    values.append(description)
                for value in values:
                    text = str(value).strip()
                    if text and text not in observations:
                        observations.append(text)
            return canonical.entity_id, observations

        async def _summarize(
            entity_id: str, observations: list[str]
        ) -> tuple[str, dict]:
            async with semaphore:
                deterministic = "\n".join(observations)
                fingerprint = hashlib.sha256(
                    json.dumps(observations, ensure_ascii=True).encode("utf-8")
                ).hexdigest()
                summary = deterministic
                fallback = False
                if llm is not None and len(observations) > 1:
                    prompt = (
                        "Consolidate these unique observations into one factual entity "
                        "description. Preserve all non-conflicting facts and return only "
                        f"the description.\n\n{deterministic}"
                    )
                    try:
                        with token_stage("construction.entity_resolution"):
                            response = await llm.ainvoke(prompt)
                        summary = response.content.strip()
                        if not summary:
                            raise ValueError("empty entity description summary")
                    except Exception:
                        summary = deterministic
                        fallback = True
                return entity_id, {
                    "descriptions": observations,
                    "description": summary,
                    "description_input_fingerprint": fingerprint,
                    "description_summary_fallback": fallback,
                }

        tasks = []
        for group in groups:
            entity_id, observations = _collect_observations(group)
            tasks.append(asyncio.create_task(_summarize(entity_id, observations)))

        results = await tqdm_asyncio.gather(
            *tasks, desc="Consolidating merged descriptions", disable=None
        )
        return {entity_id: summary for entity_id, summary in results}

    def _preflight(self, *, dry_run: bool) -> dict | None:
        return None

    def _load_entities(
        self, graph_name: str, resolve_property: str
    ) -> list[_EntityRecord]:
        prop = escape_cypher_identifier(resolve_property)
        rows = self.graph_store.execute_query(
            f"""
            MATCH (e:__Entity__)
            WHERE e.graph_name = $graph_name
              AND e.{prop} IS NOT NULL
            RETURN
              {self._node_id_fn}(e) AS node_id,
              e.id AS entity_id,
              e.graph_name AS graph_name,
              e.{prop} AS resolve_value,
              labels(e) AS labels,
              properties(e) AS properties
            """,
            {"graph_name": graph_name},
        )

        entities = []
        for row in rows:
            labels = row.get("labels", [])
            domain_label = entity_domain_type(
                labels=labels,
                entity_type=row.get("properties", {}).get("type"),
                fallback="__Entity__",
            )
            resolve_value = row.get("resolve_value", "")
            entities.append(
                _EntityRecord(
                    node_id=row.get("node_id", self._default_node_id),
                    entity_id=row.get("entity_id", ""),
                    graph_name=row.get("graph_name", ""),
                    domain_label=domain_label,
                    resolve_value=resolve_value,
                    normalized_value=_normalize_name(resolve_value),
                    properties=row.get("properties", {}),
                )
            )
        return entities

    def _prepare_merge_group(
        self, group: list[_EntityRecord]
    ) -> list[_EntityRecord] | None:
        return group

    def _merge_group_in_tx(
        self,
        group: list[_EntityRecord],
        resolve_property: str,
        executor: QueryExecutor,
    ) -> bool:
        raise NotImplementedError

    def _merge_groups(
        self, groups: list[list[_EntityRecord]], resolve_property: str
    ) -> int:
        if not groups:
            return 0
        transaction = getattr(self.graph_store, "_transaction", None)
        if not callable(transaction):
            raise RuntimeError(  # noqa: TRY004 - missing store capability
                "Entity merging requires a store with _transaction() support; "
                "no nodes were merged."
            )

        begin = cast(Callable[[], AbstractContextManager[QueryExecutor]], transaction)
        preflight_merge_ownership(self.graph_store, groups, self._node_id_fn)
        merged_nodes = 0
        for group in groups:
            prepared = self._prepare_merge_group(group)
            if prepared is None:
                continue
            if self._merge_group_with_retry(prepared, resolve_property, begin):
                merged_nodes += len(prepared)
        return merged_nodes

    def _merge_group_with_retry(
        self,
        group: list[_EntityRecord],
        resolve_property: str,
        begin: Callable[[], AbstractContextManager[QueryExecutor]],
    ) -> bool:
        """Merge one group inside a transaction, retrying retryable write errors."""
        for attempt in range(1, _MERGE_RETRY_ATTEMPTS + 1):
            try:
                with begin() as executor:
                    return self._merge_group_in_tx(group, resolve_property, executor)
            except Exception as error:
                if (
                    not _is_retryable_write_error(error)
                    or attempt == _MERGE_RETRY_ATTEMPTS
                ):
                    raise
                logger.warning(
                    "%s rolled back: graph_name=%s "
                    "canonical_entity_id=%s attempt=%s/%s error=%s: %s",
                    self._merge_log_prefix,
                    group[0].graph_name if group else "",
                    group[0].entity_id if group else "",
                    attempt,
                    _MERGE_RETRY_ATTEMPTS,
                    type(error).__name__,
                    error,
                )
                time.sleep(_MERGE_RETRY_DELAY_SECONDS * attempt)
        raise AssertionError("unreachable: retry loop exhausted without raising")

    def _build_exact_groups(
        self, entities: list[_EntityRecord]
    ) -> tuple[list[list[_EntityRecord]], list[dict]]:
        key_map: dict[tuple[str, str, str], list[_EntityRecord]] = {}
        for e in entities:
            key = (e.graph_name, e.domain_label, e.resolve_value)
            key_map.setdefault(key, []).append(e)
        groups = [g for g in key_map.values() if len(g) > 1]
        return groups, []

    def _build_normalized_groups(
        self, entities: list[_EntityRecord]
    ) -> tuple[list[list[_EntityRecord]], list[dict]]:
        key_map: dict[tuple[str, str, str], list[_EntityRecord]] = {}
        for e in entities:
            key = (e.graph_name, e.domain_label, e.normalized_value)
            key_map.setdefault(key, []).append(e)
        groups = [g for g in key_map.values() if len(g) > 1]
        return groups, []

    def _build_fuzzy_groups(
        self,
        entities: list[_EntityRecord],
        merge_threshold: float,
        review_threshold: float,
        max_candidates_per_entity: int,
    ) -> tuple[list[list[_EntityRecord]], list[dict], list[tuple[_EntityRecord, _EntityRecord, float]]]:
        normalized_groups, _ = self._build_normalized_groups(entities)
        merged_ids = {e.node_id for g in normalized_groups for e in g}
        singletons = [e for e in entities if e.node_id not in merged_ids]
        # Built once per pass: an anchor then inspects only its gate-compatible
        # block instead of scanning the whole singleton pool.
        index = _FuzzyCandidateIndex(singletons)

        fuzzy_groups: list[list[_EntityRecord]] = []
        review_groups: list[dict] = []
        dropped_pairs: list[tuple[_EntityRecord, _EntityRecord, float]] = []
        used = set()
        reviewed_pairs: set[frozenset] = set()

        for e1 in singletons:
            if e1.node_id in used:
                continue
            candidates = index.candidates(
                e1, max_candidates_per_entity, used, self._is_acronym_match
            )
            # Gather every candidate that matches the anchor e1 directly into a
            # single group (star, not chain), so >2 variants of one entity merge
            # in a single pass. Direct-match only: no transitive A~B~C chaining,
            # which keeps the merge conservative against over-collapsing.
            group = [e1]
            for e2 in candidates:
                if e2.node_id in used:
                    continue
                pair_key = frozenset({e1.node_id, e2.node_id})
                if pair_key in reviewed_pairs:
                    continue
                score = self._fuzzy_score(e1, e2)
                reviewed_pairs.add(pair_key)
                if score >= merge_threshold:
                    group.append(e2)
                    used.add(e2.node_id)
                elif score >= review_threshold:
                    review_groups.append(
                        {
                            "domain_label": e1.domain_label,
                            "names": [e1.resolve_value, e2.resolve_value],
                            "node_ids": [e1.node_id, e2.node_id],
                            "reason": "fuzzy_candidate",
                            "scores": {
                                "fuzzy": round(score, 2),
                                "embedding": None,
                                "llm": None,
                            },
                            "decision": "review",
                        }
                    )
                else:
                    dropped_pairs.append((e1, e2, score))
            if len(group) > 1:
                used.add(e1.node_id)
                fuzzy_groups.append(group)

        return normalized_groups + fuzzy_groups, review_groups, dropped_pairs

    @staticmethod
    def _is_acronym_match(s1: str, s2: str) -> bool:
        words1 = _acronym_tokens(s1)
        words2 = _acronym_tokens(s2)
        if not words1 or not words2:
            return False
        acronym1 = "".join(w[0] for w in words1)
        acronym2 = "".join(w[0] for w in words2)
        flat1 = "".join(words1)
        flat2 = "".join(words2)
        return (
            (len(words1) > 1 and acronym1 == flat2)
            or (len(words2) > 1 and acronym2 == flat1)
            or (len(words1) == 1 and len(words2) == 1 and acronym1 == acronym2)
        )

    @staticmethod
    def _fuzzy_score(e1: _EntityRecord, e2: _EntityRecord) -> float:
        return float(fuzz.ratio(e1.normalized_value, e2.normalized_value))

    async def _build_hybrid_groups(
        self,
        entities: list[_EntityRecord],
        merge_threshold: float,
        review_threshold: float,
        max_candidates_per_entity: int,
        aliases: dict | None,
        embedder,
        llm,
        llm_guidance: str | None,
        allow_ai_auto_merge: bool,
        context_properties: dict[str, list[str]] | list[str] | None,
        conflict_properties: dict[str, list[str]] | list[str] | None,
        context_mode: str,
    ) -> tuple[list[list[_EntityRecord]], list[dict], list[dict]]:
        groups, review_groups, dropped_pairs = self._build_fuzzy_groups(
            entities,
            merge_threshold=merge_threshold,
            review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity,
        )
        merged_ids = {e.node_id for g in groups for e in g}

        alias_groups, alias_reviews = self._build_alias_groups(
            entities, merged_ids, aliases
        )
        groups.extend(alias_groups)
        review_groups.extend(alias_reviews)
        for g in alias_groups:
            for e in g:
                merged_ids.add(e.node_id)

        groups, review_groups = self._apply_conflict_rules(
            groups,
            review_groups,
            entities,
            conflict_properties,
        )
        active_review_groups = [
            rg for rg in review_groups if rg.get("decision") != "blocked"
        ]

        if embedder and active_review_groups:
            active_review_groups = await self._score_with_embeddings(
                active_review_groups,
                embedder,
                concurrency=self._llm_concurrency,
            )

        # When an LLM is available, rescue plausible candidates that fuzzy
        # scoring dropped, bounded per entity to avoid LLM fan-out explosions.
        if llm and dropped_pairs:
            rescued = self._rescue_dropped_pairs(
                dropped_pairs,
                merged_ids,
                conflict_properties=conflict_properties,
            )
            active_review_groups.extend(rescued)

        if llm and active_review_groups:
            active_review_groups = await self._llm_review(
                active_review_groups,
                llm,
                llm_guidance,
                aliases,
                allow_ai_auto_merge,
                merge_threshold,
                entities,
                context_properties,
                context_mode,
                concurrency=self._llm_concurrency,
            )
        review_groups = [
            *active_review_groups,
            *[rg for rg in review_groups if rg.get("decision") == "blocked"],
        ]

        ai_merged_review_groups = []
        if allow_ai_auto_merge and review_groups:
            ai_groups, review_groups, ai_merged_review_groups = self._promote_ai_reviews(
                review_groups=review_groups,
                entities=entities,
                merged_ids=merged_ids,
                min_confidence=merge_threshold / 100,
            )
            groups.extend(ai_groups)

        return groups, review_groups, ai_merged_review_groups

    def _apply_conflict_rules(
        self,
        groups: list[list[_EntityRecord]],
        review_groups: list[dict],
        entities: list[_EntityRecord],
        conflict_properties: dict[str, list[str]] | list[str] | None,
    ) -> tuple[list[list[_EntityRecord]], list[dict]]:
        if not conflict_properties:
            return groups, review_groups

        clean_groups = []
        blocked_groups = []
        for group in groups:
            conflicts = conflict_for_group(group, conflict_properties)
            if conflicts:
                blocked_groups.append(blocked_review_group(group, conflicts))
            else:
                clean_groups.append(group)

        entity_by_node_id = {e.node_id: e for e in entities}
        clean_reviews = []
        for review_group in review_groups:
            group = [
                entity_by_node_id[node_id]
                for node_id in review_group.get("node_ids", [])
                if node_id in entity_by_node_id
            ]
            conflicts = conflict_for_group(group, conflict_properties)
            if conflicts:
                review_group["decision"] = "blocked"
                review_group["reason"] = "property_conflict"
                review_group["conflicts"] = conflicts
                review_group["llm_review"] = {
                    "same_entity": False,
                    "confidence": 1.0,
                    "reason": "Configured conflict properties differ.",
                    "merge_allowed": False,
                }
            clean_reviews.append(review_group)

        return clean_groups, clean_reviews + blocked_groups

    def _promote_ai_reviews(
        self,
        review_groups: list[dict],
        entities: list[_EntityRecord],
        merged_ids: set,
        min_confidence: float,
    ) -> tuple[list[list[_EntityRecord]], list[dict], list[dict]]:
        entity_by_node_id = {e.node_id: e for e in entities}
        promoted_groups: list[list[_EntityRecord]] = []
        remaining_reviews: list[dict] = []
        promoted_reviews: list[dict] = []

        for rg in review_groups:
            llm_review = rg.get("llm_review") or {}
            node_ids = rg.get("node_ids") or []
            confidence = llm_review.get("confidence")
            try:
                confidence_value = float(confidence or 0.0)
            except (TypeError, ValueError):
                confidence_value = 0.0

            can_merge = (
                llm_review.get("same_entity") is True
                and llm_review.get("merge_allowed") is True
                and confidence_value >= min_confidence
                and len(node_ids) >= 2
                and all(node_id not in merged_ids for node_id in node_ids)
            )
            if not can_merge:
                remaining_reviews.append(rg)
                continue

            group = [
                entity_by_node_id[node_id]
                for node_id in node_ids
                if node_id in entity_by_node_id
            ]
            if len(group) < 2:
                remaining_reviews.append(rg)
                continue

            for entity in group:
                merged_ids.add(entity.node_id)
            rg["decision"] = "merge"
            rg["reason"] = "llm_auto_merge"
            promoted_groups.append(group)
            promoted_reviews.append(rg)

        return promoted_groups, remaining_reviews, promoted_reviews

    def _build_alias_groups(
        self,
        entities: list[_EntityRecord],
        merged_ids: set,
        aliases: dict | None,
    ) -> tuple[list[list[_EntityRecord]], list[dict]]:
        groups: list[list[_EntityRecord]] = []
        review_groups: list[dict] = []
        if not aliases:
            return groups, review_groups

        simple_aliases: dict[str, list[str]] = {}
        domain_aliases: dict[str, dict[str, list[str]]] = {}
        for key, value in aliases.items():
            if isinstance(value, list):
                simple_aliases[key] = value
            elif isinstance(value, dict):
                domain_aliases[key] = value

        def _collect_rule(
            canonical: str,
            alias_list: list[str],
            *,
            domain_filter: str | None = None,
        ) -> None:
            norm_canonical = _normalize_name(canonical)
            names = {norm_canonical} if norm_canonical else set()
            for alias in alias_list:
                norm_alias = _normalize_name(alias)
                if norm_alias:
                    names.add(norm_alias)
            if not names:
                return

            buckets: dict[tuple[str, str], list[_EntityRecord]] = {}
            for entity in entities:
                if entity.node_id in merged_ids:
                    continue
                if domain_filter is not None and entity.domain_label != domain_filter:
                    continue
                if entity.normalized_value in names:
                    scope = (entity.graph_name, entity.domain_label)
                    buckets.setdefault(scope, []).append(entity)

            for bucket in buckets.values():
                if len(bucket) < 2:
                    continue
                bucket.sort(key=lambda e: 0 if e.normalized_value == norm_canonical else 1)
                groups.append(bucket)
                for entity in bucket:
                    merged_ids.add(entity.node_id)

        for canonical, alias_list in simple_aliases.items():
            _collect_rule(canonical, alias_list)

        for domain, domain_alias_dict in domain_aliases.items():
            for canonical, alias_list in domain_alias_dict.items():
                _collect_rule(canonical, alias_list, domain_filter=domain)

        return groups, review_groups

    async def _score_with_embeddings(
        self,
        review_groups: list[dict],
        embedder,
        concurrency: int | None = None,
    ) -> list[dict]:
        """Score review groups by embedding cosine similarity, concurrently."""
        concurrency = concurrency or self._llm_concurrency
        semaphore = asyncio.Semaphore(concurrency)

        async def _score(rg: dict) -> dict:
            async with semaphore:
                names = rg.get("names", [])
                if len(names) < 2:
                    rg["scores"]["embedding"] = None
                    return rg
                try:
                    vector_a = await embedder.async_embed_query(str(names[0]))
                    vector_b = await embedder.async_embed_query(str(names[1]))
                    rg["scores"]["embedding"] = round(
                        self._cosine_similarity(vector_a, vector_b),
                        4,
                    )
                except Exception as exc:
                    rg["scores"]["embedding"] = None
                    rg["embedding_error"] = str(exc)
            return rg

        tasks = [asyncio.create_task(_score(rg)) for rg in review_groups]
        return await tqdm_asyncio.gather(
            *tasks, desc="Scoring candidates (embeddings)", disable=None
        )

    def _rescue_dropped_pairs(
        self,
        dropped_pairs: list[tuple[_EntityRecord, _EntityRecord, float]],
        merged_ids: set,
        *,
        conflict_properties: dict[str, list[str]] | list[str] | None = None,
        min_fuzzy_score: float = _RESCUE_MIN_FUZZY_SCORE,
        max_per_entity: int = _RESCUE_MAX_PER_ENTITY,
    ) -> list[dict]:
        """Promote plausible fuzzy-dropped pairs to LLM review.

        Keeps multi-word acronym matches and pairs meeting ``min_fuzzy_score``,
        capped to ``max_per_entity`` highest-scoring candidates per entity.
        """
        eligible: list[tuple[_EntityRecord, _EntityRecord, float, bool]] = []
        for e1, e2, fuzzy_score in dropped_pairs:
            if e1.node_id in merged_ids or e2.node_id in merged_ids:
                continue
            is_acronym = _is_multiword_acronym_pair(
                e1.resolve_value, e2.resolve_value, self._is_acronym_match
            )
            if not is_acronym and fuzzy_score < min_fuzzy_score:
                continue
            if conflict_properties and conflict_for_group([e1, e2], conflict_properties):
                continue
            eligible.append((e1, e2, fuzzy_score, is_acronym))

        eligible.sort(key=lambda item: (item[3], item[2]), reverse=True)

        rescued: list[dict] = []
        counts: dict[Any, int] = {}
        for e1, e2, fuzzy_score, _ in eligible:
            if (
                counts.get(e1.node_id, 0) >= max_per_entity
                or counts.get(e2.node_id, 0) >= max_per_entity
            ):
                continue
            counts[e1.node_id] = counts.get(e1.node_id, 0) + 1
            counts[e2.node_id] = counts.get(e2.node_id, 0) + 1
            rescued.append(
                {
                    "domain_label": e1.domain_label,
                    "names": [e1.resolve_value, e2.resolve_value],
                    "node_ids": [e1.node_id, e2.node_id],
                    "reason": "llm_rescue",
                    "scores": {
                        "fuzzy": round(fuzzy_score, 2),
                        "embedding": None,
                        "llm": None,
                    },
                    "decision": "review",
                }
            )
        return rescued

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        return _cosine_similarity(a, b)

    async def _llm_review(
        self,
        review_groups: list[dict],
        llm,
        llm_guidance: str | None,
        aliases: dict | None,
        allow_ai_auto_merge: bool,
        merge_threshold: float,
        entities: list[_EntityRecord],
        context_properties: dict[str, list[str]] | list[str] | None,
        context_mode: str,
        concurrency: int | None = None,
    ) -> list[dict]:
        """Review candidate groups with the LLM, up to ``concurrency`` at a time."""
        concurrency = concurrency or self._llm_concurrency
        semaphore = asyncio.Semaphore(concurrency)
        entity_by_node_id = {e.node_id: e for e in entities}

        async def _review(rg: dict) -> dict:
            async with semaphore:
                rg["entities"] = build_entity_profiles(
                    entity_by_node_id,
                    rg.get("node_ids", []),
                    context_properties=context_properties,
                    context_mode=context_mode,
                )
                prompt = self._build_llm_review_prompt(rg, aliases, llm_guidance)
                try:
                    with token_stage("construction.entity_resolution"):
                        response = await llm.ainvoke(prompt)
                    parsed = self._parse_llm_json(response.content)
                    confidence = parsed.get("confidence")
                    rg["scores"]["llm"] = confidence
                    rg["llm_review"] = {
                        "same_entity": parsed.get("same_entity"),
                        "confidence": confidence,
                        "reason": parsed.get("reason"),
                        "merge_allowed": parsed.get("merge_allowed", False),
                    }
                except Exception as exc:
                    rg["scores"]["llm"] = None
                    rg["llm_review"] = {
                        "error": str(exc),
                    }
            return rg

        tasks = [asyncio.create_task(_review(rg)) for rg in review_groups]
        return await tqdm_asyncio.gather(
            *tasks, desc="Reviewing candidates (LLM)", disable=None
        )

    @staticmethod
    def _build_llm_review_prompt(
        review_group: dict,
        aliases: dict | None,
        llm_guidance: str | None,
    ) -> str:
        return _build_llm_review_prompt(review_group, aliases, llm_guidance)

    @staticmethod
    def _parse_llm_json(content: str) -> dict:
        return _parse_llm_json(content)
