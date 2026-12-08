"""Backend-neutral entity resolution base class, grouping, review, and provenance checks."""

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

from recon_graphrag.graphdb._provenance import contribution_entries, raw_descriptions
from recon_graphrag.graphdb.base import QueryStore
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.store_base import (
    WRITE_RETRY_ATTEMPTS as _MERGE_RETRY_ATTEMPTS,
    WRITE_RETRY_DELAY_SECONDS as _MERGE_RETRY_DELAY_SECONDS,
    QueryExecutor,
    is_retryable_write_error as _is_retryable_write_error,
)
from recon_graphrag.models.text import entity_domain_type
from recon_graphrag.observability import token_stage
from recon_graphrag.resolution.candidates import (
    _RESCUE_MAX_PER_ENTITY, _RESCUE_MIN_FUZZY_SCORE, _acronym_tokens,
    _build_llm_review_prompt, _cosine_similarity, _EntityRecord,
    _first_property_value, _FuzzyCandidateIndex, _is_multiword_acronym_pair,
    _normalize_name, _parse_llm_json,
)
from recon_graphrag.resolution.context import (
    blocked_review_group, build_entity_profiles, conflict_for_group,
)

logger = logging.getLogger(__name__)


def reject_mixed_ownership(records: list[dict]) -> None:
    """Reject merges that mix tracked provenance with unowned legacy text or strength."""
    for key, value_key in (("description_sources", "descriptions"), ("strength_sources", "strength")):
        tracked, unknown = False, False
        for props in records:
            entries = contribution_entries(props.get(key))
            tracked = tracked or bool(entries)
            if value_key == "descriptions":
                unknown = unknown or any(t and t not in [v for _, v in entries] for t in raw_descriptions(props))
            else:
                unknown = unknown or (props.get(value_key) is not None and not entries)
        if tracked and unknown:
            raise ValueError(
                f"Cannot merge mixed tracked/legacy {value_key} ownership; "
                "re-ingest the affected documents before resolution."
            )


def preflight_merge_ownership(graph_store: QueryStore, groups: list[list[Any]], node_id_function: str) -> None:
    """Validate incident graph scope and contribution ownership before merging."""
    merged_node_ids = {entity.node_id: group[0].node_id for group in groups for entity in group}
    for group in groups:
        rows = graph_store.execute_query(
            f"""
            MATCH (s)-[r]->(t)
            WHERE {node_id_function}(s) IN $node_ids OR {node_id_function}(t) IN $node_ids
            RETURN s.graph_name AS source_graph, t.graph_name AS target_graph,
                   labels(s) AS source_labels, labels(t) AS target_labels,
                   type(r) AS scope_type, r.graph_name AS relationship_graph
            """,
            {"graph_name": group[0].graph_name, "node_ids": [e.node_id for e in group]},
        )
        graph = group[0].graph_name
        for row in rows:
            structural = any(
                row["scope_type"] == rel and s_lbl in row["source_labels"] and t_lbl in row["target_labels"]
                for rel, s_lbl, t_lbl in (
                    ("FROM_CHUNK", "Chunk", "__Entity__"),
                    ("SUBJECT_OF", "Claim", "__Entity__"),
                    ("IN_COMMUNITY", "__Entity__", "Community"),
                )
            )
            if (
                row["source_graph"] != graph or row["target_graph"] != graph
                or (row["relationship_graph"] != graph and not (structural and row["relationship_graph"] is None))
            ):
                raise ValueError(
                    "Cannot resolve entities with foreign or unscoped incident relationships; "
                    "re-ingest the affected documents before resolution."
                )
    for group in groups:
        reject_mixed_ownership([entity.properties for entity in group])
        rows = graph_store.execute_query(
            f"""
            MATCH (s:__Entity__ {{graph_name: $graph_name}})-[r]->(t:__Entity__ {{graph_name: $graph_name}})
            WHERE {node_id_function}(s) IN $node_ids OR {node_id_function}(t) IN $node_ids
            RETURN {node_id_function}(s) AS source_node_id, {node_id_function}(t) AS target_node_id,
                   type(r) AS rel_type, properties(r) AS rel_props
            """,
            {"graph_name": group[0].graph_name, "node_ids": [e.node_id for e in group]},
        )
        edges: dict[tuple, list[dict]] = {}
        for row in rows:
            src, tgt = row["source_node_id"], row["target_node_id"]
            edges.setdefault((merged_node_ids.get(src, src), merged_node_ids.get(tgt, tgt), row["rel_type"]), []).append(row["rel_props"])
        for records in edges.values():
            reject_mixed_ownership(records)


class BaseEntityResolver(ABC):
    """Shared entity resolution grouping, scoring, and LLM review logic."""

    _node_id_fn: str = "elementId"
    _default_node_id: Any = ""
    _merge_log_prefix: str = "merge group"

    def __init__(self, graph_store: QueryStore, llm_concurrency: int = 5):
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
        """Resolve duplicate entity nodes with exact, normalized, fuzzy, or hybrid strategy."""
        if strategy not in ("exact", "normalized", "fuzzy", "hybrid"):
            raise ValueError(f"Unknown strategy: {strategy}")
        if strategy == "exact":
            return await self.resolve_exact(graph_name=graph_name, resolve_property=resolve_property, dry_run=dry_run)
        if strategy == "normalized":
            return await self.resolve_normalized(
                graph_name=graph_name, resolve_property=resolve_property, dry_run=dry_run, conflict_properties=conflict_properties,
            )
        if strategy == "fuzzy":
            return await self.resolve_fuzzy(
                graph_name=graph_name, resolve_property=resolve_property, dry_run=dry_run,
                merge_threshold=merge_threshold, review_threshold=review_threshold, max_candidates_per_entity=max_candidates_per_entity,
            )
        return await self.resolve_hybrid(
            graph_name=graph_name, resolve_property=resolve_property, dry_run=dry_run,
            merge_threshold=merge_threshold, review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity, aliases=aliases, embedder=embedder,
            llm=llm, llm_guidance=llm_guidance, allow_ai_auto_merge=allow_ai_auto_merge,
            context_properties=context_properties, conflict_properties=conflict_properties, context_mode=context_mode,
        )

    async def resolve_exact(self, *, graph_name: str = "entity-graph", resolve_property: str = "name", dry_run: bool = False) -> dict:
        if (preflight := await asyncio.to_thread(self._preflight, dry_run=dry_run)) is not None:
            return preflight
        entities = await asyncio.to_thread(self._load_entities, graph_name, resolve_property)
        groups, review_groups = self._build_exact_groups(entities)
        return await self._finish_resolution(
            groups=groups, review_groups=review_groups, dry_run=dry_run,
            resolve_property=resolve_property, strategy="exact", signals={"exact": "used"},
        )

    async def resolve_normalized(
        self, *, graph_name: str = "entity-graph", resolve_property: str = "name", dry_run: bool = False,
        conflict_properties: dict[str, list[str]] | list[str] | None = None,
    ) -> dict:
        if (preflight := await asyncio.to_thread(self._preflight, dry_run=dry_run)) is not None:
            return preflight
        entities = await asyncio.to_thread(self._load_entities, graph_name, resolve_property)
        groups, review_groups = self._build_normalized_groups(entities)
        groups, review_groups = self._apply_conflict_rules(groups, review_groups, entities, conflict_properties)
        return await self._finish_resolution(
            groups=groups, review_groups=review_groups, dry_run=dry_run,
            resolve_property=resolve_property, strategy="normalized", signals={"normalized": "used"},
        )

    async def resolve_fuzzy(
        self, *, graph_name: str = "entity-graph", resolve_property: str = "name", dry_run: bool = False,
        merge_threshold: float = 95.0, review_threshold: float = 85.0, max_candidates_per_entity: int = 20,
    ) -> dict:
        if (preflight := await asyncio.to_thread(self._preflight, dry_run=dry_run)) is not None:
            return preflight
        entities = await asyncio.to_thread(self._load_entities, graph_name, resolve_property)
        groups, review_groups, _ = self._build_fuzzy_groups(entities, merge_threshold, review_threshold, max_candidates_per_entity)
        return await self._finish_resolution(
            groups=groups, review_groups=review_groups, dry_run=dry_run,
            resolve_property=resolve_property, strategy="fuzzy", signals={"normalized": "used", "fuzzy": "used"},
        )

    async def resolve_hybrid(
        self, *, graph_name: str = "entity-graph", resolve_property: str = "name", dry_run: bool = False,
        merge_threshold: float = 95.0, review_threshold: float = 85.0, max_candidates_per_entity: int = 20,
        aliases: dict | None = None, embedder=None, llm=None, llm_guidance: str | None = None,
        allow_ai_auto_merge: bool = False, context_properties: dict[str, list[str]] | list[str] | None = None,
        conflict_properties: dict[str, list[str]] | list[str] | None = None, context_mode: str = "safe_defaults",
    ) -> dict:
        if (preflight := await asyncio.to_thread(self._preflight, dry_run=dry_run)) is not None:
            return preflight
        entities = await asyncio.to_thread(self._load_entities, graph_name, resolve_property)
        groups, review_groups, ai_merged = await self._build_hybrid_groups(
            entities, merge_threshold, review_threshold, max_candidates_per_entity,
            aliases, embedder, llm, llm_guidance, allow_ai_auto_merge,
            context_properties, conflict_properties, context_mode,
        )
        return await self._finish_resolution(
            groups=groups, review_groups=review_groups, dry_run=dry_run,
            resolve_property=resolve_property, strategy="hybrid",
            signals={
                "normalized": "used", "fuzzy": "used",
                "aliases": "used" if aliases else "skipped_no_aliases",
                "embeddings": "used" if embedder else "skipped_no_embedder",
                "llm": "used" if llm else "skipped_no_llm",
            },
            llm=llm, ai_merged_review_groups=ai_merged,
        )

    async def _finish_resolution(
        self, *, groups: list[list[_EntityRecord]], review_groups: list[dict], dry_run: bool,
        resolve_property: str, strategy: str, signals: dict, llm=None,
        ai_merged_review_groups: list[dict] | None = None,
    ) -> dict:
        del llm
        merged_nodes = 0
        if not dry_run and groups:
            # Reset description_summary_status so DescriptionSummarizer summarizes merged nodes once.
            self._merge_summaries = await self._prepare_merge_summaries(groups, None, concurrency=self._llm_concurrency)
            merged_nodes = await asyncio.to_thread(self._merge_groups, groups, resolve_property)
        return {
            "skipped": False, "strategy": strategy, "merged_groups": len(groups),
            "merged_nodes": merged_nodes, "candidate_groups": len(groups) + len(review_groups),
            "review_groups": review_groups, "ai_merged_review_groups": ai_merged_review_groups or [],
            "signals": signals,
        }

    async def _prepare_merge_summaries(
        self, groups: list[list[_EntityRecord]], llm, concurrency: int | None = None,
    ) -> dict[str, dict]:
        semaphore = asyncio.Semaphore(concurrency or self._llm_concurrency)

        def _collect_observations(group: list[_EntityRecord]) -> tuple[str, list[str]]:
            canonical = max(group, key=lambda e: len(e.resolve_value or ""))
            obs: list[str] = []
            for entity in group:
                raw_vals = entity.properties.get("descriptions", [])
                vals = list(raw_vals) if isinstance(raw_vals, list) else [raw_vals]
                if desc := entity.properties.get("description"):
                    vals.append(desc)
                for v in vals:
                    if (text := str(v).strip()) and text not in obs:
                        obs.append(text)
            return canonical.entity_id, obs

        async def _summarize(entity_id: str, observations: list[str]) -> tuple[str, dict]:
            async with semaphore:
                deterministic = "\n".join(observations)
                fingerprint = hashlib.sha256(json.dumps(observations, ensure_ascii=True).encode("utf-8")).hexdigest()
                summary, fallback = deterministic, False
                if llm is not None and len(observations) > 1:
                    prompt = (
                        "Consolidate these unique observations into one factual entity description. "
                        f"Preserve all non-conflicting facts and return only the description.\n\n{deterministic}"
                    )
                    try:
                        with token_stage("construction.entity_resolution"):
                            resp = await llm.ainvoke(prompt)
                        summary = resp.content.strip()
                        if not summary:
                            raise ValueError("empty entity description summary")
                    except Exception:
                        summary, fallback = deterministic, True
                return entity_id, {
                    "descriptions": observations, "description": summary,
                    "description_input_fingerprint": fingerprint, "description_summary_fallback": fallback,
                }

        tasks = [asyncio.create_task(_summarize(*_collect_observations(g))) for g in groups]
        return dict(await tqdm_asyncio.gather(*tasks, desc="Consolidating merged descriptions", disable=None))

    def _preflight(self, *, dry_run: bool) -> dict | None:
        del dry_run
        return None

    def _load_entities(self, graph_name: str, resolve_property: str) -> list[_EntityRecord]:
        prop = escape_cypher_identifier(resolve_property)
        rows = self.graph_store.execute_query(
            f"MATCH (e:__Entity__) WHERE e.graph_name = $graph_name AND e.{prop} IS NOT NULL "
            f"RETURN {self._node_id_fn}(e) AS node_id, e.id AS entity_id, e.graph_name AS graph_name, "
            f"e.{prop} AS resolve_value, labels(e) AS labels, properties(e) AS properties",
            {"graph_name": graph_name},
        )
        entities = []
        for row in rows:
            val = row.get("resolve_value", "")
            entities.append(_EntityRecord(
                node_id=row.get("node_id", self._default_node_id),
                entity_id=row.get("entity_id", ""),
                graph_name=row.get("graph_name", ""),
                domain_label=entity_domain_type(
                    labels=row.get("labels", []), entity_type=row.get("properties", {}).get("type"), fallback="__Entity__",
                ),
                resolve_value=val, normalized_value=_normalize_name(val), properties=row.get("properties", {}),
            ))
        return entities

    def _prepare_merge_group(self, group: list[_EntityRecord]) -> list[_EntityRecord] | None:
        return group

    def _merge_group_in_tx(self, group: list[_EntityRecord], resolve_property: str, executor: QueryExecutor) -> bool:
        raise NotImplementedError

    def _merge_groups(self, groups: list[list[_EntityRecord]], resolve_property: str) -> int:
        if not groups:
            return 0
        transaction = getattr(self.graph_store, "_transaction", None)
        if not callable(transaction):
            raise RuntimeError("Entity merging requires a store with _transaction() support; no nodes were merged.")
        begin = cast(Callable[[], AbstractContextManager[QueryExecutor]], transaction)
        preflight_merge_ownership(self.graph_store, groups, self._node_id_fn)
        merged_nodes = 0
        for group in groups:
            if (prepared := self._prepare_merge_group(group)) is not None:
                if self._merge_group_with_retry(prepared, resolve_property, begin):
                    merged_nodes += len(prepared)
        return merged_nodes

    def _merge_group_with_retry(
        self, group: list[_EntityRecord], resolve_property: str,
        begin: Callable[[], AbstractContextManager[QueryExecutor]],
    ) -> bool:
        for attempt in range(1, _MERGE_RETRY_ATTEMPTS + 1):
            try:
                with begin() as executor:
                    return self._merge_group_in_tx(group, resolve_property, executor)
            except Exception as error:
                if not _is_retryable_write_error(error) or attempt == _MERGE_RETRY_ATTEMPTS:
                    raise
                logger.warning(
                    "%s rolled back: graph_name=%s canonical_entity_id=%s attempt=%s/%s error=%s: %s",
                    self._merge_log_prefix, group[0].graph_name if group else "",
                    group[0].entity_id if group else "", attempt, _MERGE_RETRY_ATTEMPTS, type(error).__name__, error,
                )
                time.sleep(_MERGE_RETRY_DELAY_SECONDS * attempt)
        raise AssertionError("unreachable: retry loop exhausted without raising")

    @staticmethod
    def _build_exact_groups(entities: list[_EntityRecord]) -> tuple[list[list[_EntityRecord]], list[dict]]:
        buckets: dict[tuple[str, str, str], list[_EntityRecord]] = {}
        for e in entities:
            buckets.setdefault((e.graph_name, e.domain_label, e.resolve_value), []).append(e)
        return [g for g in buckets.values() if len(g) > 1], []

    @staticmethod
    def _build_normalized_groups(entities: list[_EntityRecord]) -> tuple[list[list[_EntityRecord]], list[dict]]:
        buckets: dict[tuple[str, str, str], list[_EntityRecord]] = {}
        for e in entities:
            buckets.setdefault((e.graph_name, e.domain_label, e.normalized_value), []).append(e)
        return [g for g in buckets.values() if len(g) > 1], []

    def _build_fuzzy_groups(
        self, entities: list[_EntityRecord], merge_threshold: float, review_threshold: float, max_candidates_per_entity: int,
    ) -> tuple[list[list[_EntityRecord]], list[dict], list[tuple[_EntityRecord, _EntityRecord, float]]]:
        normalized_groups, _ = self._build_normalized_groups(entities)
        merged_ids = {e.node_id for g in normalized_groups for e in g}
        singletons = [e for e in entities if e.node_id not in merged_ids]
        index = _FuzzyCandidateIndex(singletons)
        fuzzy_groups: list[list[_EntityRecord]] = []
        review_groups: list[dict] = []
        dropped_pairs: list[tuple[_EntityRecord, _EntityRecord, float]] = []
        used, reviewed_pairs = set(), set()

        for e1 in singletons:
            if e1.node_id in used:
                continue
            group = [e1]
            for e2 in index.candidates(e1, max_candidates_per_entity, used, self._is_acronym_match):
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
                    review_groups.append({
                        "domain_label": e1.domain_label, "names": [e1.resolve_value, e2.resolve_value],
                        "node_ids": [e1.node_id, e2.node_id], "reason": "fuzzy_candidate",
                        "scores": {"fuzzy": round(score, 2), "embedding": None, "llm": None}, "decision": "review",
                    })
                else:
                    dropped_pairs.append((e1, e2, score))
            if len(group) > 1:
                used.add(e1.node_id)
                fuzzy_groups.append(group)
        return normalized_groups + fuzzy_groups, review_groups, dropped_pairs

    @staticmethod
    def _is_acronym_match(s1: str, s2: str) -> bool:
        w1, w2 = _acronym_tokens(s1), _acronym_tokens(s2)
        if not w1 or not w2:
            return False
        a1, a2 = "".join(w[0] for w in w1), "".join(w[0] for w in w2)
        return (
            (len(w1) > 1 and a1 == "".join(w2))
            or (len(w2) > 1 and a2 == "".join(w1))
            or (len(w1) == 1 and len(w2) == 1 and a1 == a2)
        )

    @staticmethod
    def _fuzzy_score(e1: _EntityRecord, e2: _EntityRecord) -> float:
        return float(fuzz.ratio(e1.normalized_value, e2.normalized_value))

    async def _build_hybrid_groups(
        self, entities: list[_EntityRecord], merge_threshold: float, review_threshold: float,
        max_candidates_per_entity: int, aliases: dict | None, embedder, llm, llm_guidance: str | None,
        allow_ai_auto_merge: bool, context_properties: dict[str, list[str]] | list[str] | None,
        conflict_properties: dict[str, list[str]] | list[str] | None, context_mode: str,
    ) -> tuple[list[list[_EntityRecord]], list[dict], list[dict]]:
        groups, review_groups, dropped_pairs = self._build_fuzzy_groups(entities, merge_threshold, review_threshold, max_candidates_per_entity)
        merged_ids = {e.node_id for g in groups for e in g}
        alias_groups, alias_reviews = self._build_alias_groups(entities, merged_ids, aliases)
        groups.extend(alias_groups)
        review_groups.extend(alias_reviews)
        merged_ids.update(e.node_id for g in alias_groups for e in g)

        groups, review_groups = self._apply_conflict_rules(groups, review_groups, entities, conflict_properties)
        active = [rg for rg in review_groups if rg.get("decision") != "blocked"]
        if embedder and active:
            active = await self._score_with_embeddings(active, embedder, concurrency=self._llm_concurrency)
        if llm and dropped_pairs:
            active.extend(self._rescue_dropped_pairs(dropped_pairs, merged_ids, conflict_properties=conflict_properties))
        if llm and active:
            active = await self._llm_review(
                active, llm, llm_guidance, aliases, allow_ai_auto_merge, merge_threshold,
                entities, context_properties, context_mode, concurrency=self._llm_concurrency,
            )
        review_groups = [*active, *(rg for rg in review_groups if rg.get("decision") == "blocked")]
        ai_merged: list[dict] = []
        if allow_ai_auto_merge and review_groups:
            ai_groups, review_groups, ai_merged = self._promote_ai_reviews(review_groups, entities, merged_ids, merge_threshold / 100)
            groups.extend(ai_groups)
        return groups, review_groups, ai_merged

    def _apply_conflict_rules(
        self, groups: list[list[_EntityRecord]], review_groups: list[dict],
        entities: list[_EntityRecord], conflict_properties: dict[str, list[str]] | list[str] | None,
    ) -> tuple[list[list[_EntityRecord]], list[dict]]:
        if not conflict_properties:
            return groups, review_groups
        clean_groups, blocked_groups = [], []
        for group in groups:
            if conflicts := conflict_for_group(group, conflict_properties):
                blocked_groups.append(blocked_review_group(group, conflicts))
            else:
                clean_groups.append(group)
        by_id = {e.node_id: e for e in entities}
        for rg in review_groups:
            group = [by_id[nid] for nid in rg.get("node_ids", []) if nid in by_id]
            if conflicts := conflict_for_group(group, conflict_properties):
                rg.update({
                    "decision": "blocked", "reason": "property_conflict", "conflicts": conflicts,
                    "llm_review": {"same_entity": False, "confidence": 1.0, "reason": "Configured conflict properties differ.", "merge_allowed": False},
                })
        return clean_groups, review_groups + blocked_groups

    @staticmethod
    def _promote_ai_reviews(
        review_groups: list[dict], entities: list[_EntityRecord], merged_ids: set, min_confidence: float,
    ) -> tuple[list[list[_EntityRecord]], list[dict], list[dict]]:
        by_id = {e.node_id: e for e in entities}
        promoted_groups, remaining, promoted_reviews = [], [], []
        for rg in review_groups:
            review, node_ids = rg.get("llm_review") or {}, rg.get("node_ids") or []
            try:
                conf = float(review.get("confidence") or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            can_merge = (
                review.get("same_entity") is True and review.get("merge_allowed") is True
                and conf >= min_confidence and len(node_ids) >= 2
                and all(nid not in merged_ids for nid in node_ids)
            )
            group = [by_id[nid] for nid in node_ids if nid in by_id] if can_merge else []
            if not can_merge or len(group) < 2:
                remaining.append(rg)
                continue
            merged_ids.update(e.node_id for e in group)
            rg["decision"], rg["reason"] = "merge", "llm_auto_merge"
            promoted_groups.append(group)
            promoted_reviews.append(rg)
        return promoted_groups, remaining, promoted_reviews

    @staticmethod
    def _build_alias_groups(
        entities: list[_EntityRecord], merged_ids: set, aliases: dict | None,
    ) -> tuple[list[list[_EntityRecord]], list[dict]]:
        groups: list[list[_EntityRecord]] = []
        if not aliases:
            return groups, []

        def _collect_rule(canonical: str, alias_list: list[str], *, domain_filter: str | None = None) -> None:
            norm_canon = _normalize_name(canonical)
            names = ({norm_canon} if norm_canon else set()) | {n for a in alias_list if (n := _normalize_name(a))}
            if not names:
                return
            buckets: dict[tuple[str, str], list[_EntityRecord]] = {}
            for entity in entities:
                if entity.node_id in merged_ids or (domain_filter is not None and entity.domain_label != domain_filter):
                    continue
                if entity.normalized_value in names:
                    buckets.setdefault((entity.graph_name, entity.domain_label), []).append(entity)
            for bucket in buckets.values():
                if len(bucket) < 2:
                    continue
                bucket.sort(key=lambda e: 0 if e.normalized_value == norm_canon else 1)
                groups.append(bucket)
                merged_ids.update(e.node_id for e in bucket)

        for key, value in aliases.items():
            if isinstance(value, list):
                _collect_rule(key, value)
            elif isinstance(value, dict):
                for canonical, alias_list in value.items():
                    _collect_rule(canonical, alias_list, domain_filter=key)
        return groups, []

    async def _score_with_embeddings(self, review_groups: list[dict], embedder, concurrency: int | None = None) -> list[dict]:
        semaphore = asyncio.Semaphore(concurrency or self._llm_concurrency)

        async def _score(rg: dict) -> dict:
            async with semaphore:
                names = rg.get("names", [])
                if len(names) < 2:
                    rg["scores"]["embedding"] = None
                    return rg
                try:
                    va, vb = await embedder.async_embed_query(str(names[0])), await embedder.async_embed_query(str(names[1]))
                    rg["scores"]["embedding"] = round(_cosine_similarity(va, vb), 4)
                except Exception as exc:
                    rg["scores"]["embedding"], rg["embedding_error"] = None, str(exc)
            return rg

        return await tqdm_asyncio.gather(*[asyncio.create_task(_score(rg)) for rg in review_groups], desc="Scoring candidates (embeddings)", disable=None)

    def _rescue_dropped_pairs(
        self, dropped_pairs: list[tuple[_EntityRecord, _EntityRecord, float]], merged_ids: set,
        *, conflict_properties: dict[str, list[str]] | list[str] | None = None,
        min_fuzzy_score: float = _RESCUE_MIN_FUZZY_SCORE, max_per_entity: int = _RESCUE_MAX_PER_ENTITY,
    ) -> list[dict]:
        eligible = []
        for e1, e2, score in dropped_pairs:
            if e1.node_id in merged_ids or e2.node_id in merged_ids:
                continue
            is_acr = _is_multiword_acronym_pair(e1.resolve_value, e2.resolve_value, self._is_acronym_match)
            if (is_acr or score >= min_fuzzy_score) and not (conflict_properties and conflict_for_group([e1, e2], conflict_properties)):
                eligible.append((e1, e2, score, is_acr))
        eligible.sort(key=lambda item: (item[3], item[2]), reverse=True)
        rescued, counts = [], {}
        for e1, e2, score, _ in eligible:
            if counts.get(e1.node_id, 0) >= max_per_entity or counts.get(e2.node_id, 0) >= max_per_entity:
                continue
            counts[e1.node_id] = counts.get(e1.node_id, 0) + 1
            counts[e2.node_id] = counts.get(e2.node_id, 0) + 1
            rescued.append({
                "domain_label": e1.domain_label, "names": [e1.resolve_value, e2.resolve_value],
                "node_ids": [e1.node_id, e2.node_id], "reason": "llm_rescue",
                "scores": {"fuzzy": round(score, 2), "embedding": None, "llm": None}, "decision": "review",
            })
        return rescued

    async def _llm_review(
        self, review_groups: list[dict], llm, llm_guidance: str | None, aliases: dict | None,
        allow_ai_auto_merge: bool, merge_threshold: float, entities: list[_EntityRecord],
        context_properties: dict[str, list[str]] | list[str] | None, context_mode: str, concurrency: int | None = None,
    ) -> list[dict]:
        del allow_ai_auto_merge, merge_threshold
        semaphore = asyncio.Semaphore(concurrency or self._llm_concurrency)
        by_id = {e.node_id: e for e in entities}

        async def _review(rg: dict) -> dict:
            async with semaphore:
                rg["entities"] = build_entity_profiles(
                    by_id, rg.get("node_ids", []), context_properties=context_properties, context_mode=context_mode,
                )
                prompt = _build_llm_review_prompt(rg, aliases, llm_guidance)
                try:
                    with token_stage("construction.entity_resolution"):
                        parsed = _parse_llm_json((await llm.ainvoke(prompt)).content)
                    rg["scores"]["llm"] = parsed.get("confidence")
                    rg["llm_review"] = {
                        "same_entity": parsed.get("same_entity"),
                        "confidence": parsed.get("confidence"),
                        "reason": parsed.get("reason"),
                        "merge_allowed": parsed.get("merge_allowed", False),
                    }
                except Exception as exc:
                    rg["scores"]["llm"] = None
                    rg["llm_review"] = {"error": str(exc)}
            return rg

        return await tqdm_asyncio.gather(*[asyncio.create_task(_review(rg)) for rg in review_groups], desc="Reviewing candidates (LLM)", disable=None)
