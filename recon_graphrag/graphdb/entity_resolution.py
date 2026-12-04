"""Backend-neutral entity resolution grouping and review logic."""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz
from tqdm.asyncio import tqdm_asyncio

from recon_graphrag.graphdb.entity_resolution_context import (
    blocked_review_group,
    build_entity_profiles,
    conflict_for_group,
)
from recon_graphrag.observability import token_stage

_ORG_SUFFIXES = [
    "corp",
    "corporation",
    "inc",
    "incorporated",
    "ltd",
    "limited",
    "llc",
    "co",
    "company",
    "plc",
    "llp",
    "lp",
    "holdings",
    "group",
]

_ORG_SUFFIX_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in _ORG_SUFFIXES) + r")\.?\b",
    re.IGNORECASE,
)

_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")


def _normalize_name(value: str) -> str:
    """Normalize an entity name for deterministic matching."""
    if not value:
        return ""
    value = unicodedata.normalize("NFC", value)
    value = value.casefold()
    value = _ORG_SUFFIX_PATTERN.sub("", value)
    value = _PUNCTUATION_PATTERN.sub("", value)
    value = " ".join(value.split())
    # Remove spaces so "Open AI" and "OpenAI" both become "openai"
    value = value.replace(" ", "")
    return value.strip()


def _first_property_value(value):
    if isinstance(value, list):
        return value[0] if value else None
    return value


@dataclass
class _EntityRecord:
    node_id: Any
    entity_id: str
    graph_name: str
    domain_label: str
    resolve_value: str
    normalized_value: str
    properties: dict = field(default_factory=dict)


_TOKEN_SPLIT_PATTERN = re.compile(r"[\s\-_/.,]+")
_RESCUE_MIN_FUZZY_SCORE = 60.0
_RESCUE_MAX_PER_ENTITY = 3


def _acronym_tokens(value: str) -> list[str]:
    if not value:
        return []
    cleaned = _PUNCTUATION_PATTERN.sub(" ", unicodedata.normalize("NFC", value).casefold())
    return [tok for tok in _TOKEN_SPLIT_PATTERN.split(cleaned) if tok]


def _multiword_acronym(value: str) -> str | None:
    words = _acronym_tokens(value)
    if len(words) < 2:
        return None
    return "".join(w[0] for w in words)


def _is_multiword_acronym_pair(raw1: str, raw2: str, is_acronym_match) -> bool:
    acr1 = _multiword_acronym(raw1)
    acr2 = _multiword_acronym(raw2)
    if acr1 is None and acr2 is None:
        return False
    return bool(is_acronym_match(raw1, raw2))


class _FuzzyCandidateIndex:
    """Gate-compatible fuzzy candidate blocks for one resolution pass.

    ``_normalize_name`` strips spaces, so every normalized value is a single
    token and the acronym gate can only admit another record that shares the
    leading character (or whose value is empty, which skips the gate). Blocking
    by graph/domain/leading character then length lets an anchor inspect its
    gate-compatible block instead of the whole singleton pool. Multi-word
    acronyms are indexed separately on pre-space-stripped tokens.

    Gates, pool order, used/self exclusion, and the candidate cap match a full
    scan exactly. If normalization ever stops producing single tokens the index
    falls back to the original full scan.
    """

    def __init__(self, pool: list[_EntityRecord]) -> None:
        self._pool = pool
        self._single_token = all(" " not in r.normalized_value for r in pool)
        # Candidate records inspected per pass; read by the scaling checks and
        # the F9 benchmark, never by production control flow.
        self.inspections = 0
        # (graph_name, domain_label, leading_char) -> length -> [(pool_order, record)]
        self._blocks: dict[tuple[str, str, str], dict[int, list[tuple[int, _EntityRecord]]]] = {}
        self._leading: dict[tuple[str, str], list[str]] = {}
        self._by_acronym: dict[tuple[str, str, str], list[tuple[int, _EntityRecord]]] = {}
        self._by_flat: dict[tuple[str, str, str], list[tuple[int, _EntityRecord]]] = {}
        if not self._single_token:
            return
        for position, record in enumerate(pool):
            scope = (record.graph_name, record.domain_label)
            value = record.normalized_value
            leading = value[0] if value else ""
            self._blocks.setdefault((*scope, leading), {}).setdefault(len(value), []).append(
                (position, record)
            )
            leading_chars = self._leading.setdefault(scope, [])
            if leading not in leading_chars:
                leading_chars.append(leading)
            acronym = _multiword_acronym(record.resolve_value)
            if acronym and len(acronym) >= 2:
                self._by_acronym.setdefault((*scope, acronym), []).append((position, record))
            flat_tokens = "".join(_acronym_tokens(record.resolve_value))
            if flat_tokens and len(flat_tokens) >= 2:
                self._by_flat.setdefault((*scope, flat_tokens), []).append((position, record))

    def candidates(
        self,
        entity: _EntityRecord,
        max_candidates: int,
        used: set,
        is_acronym_match,
    ) -> list[_EntityRecord]:
        if not self._single_token:
            return _scan_candidates(entity, self._pool, max_candidates, used, is_acronym_match)

        scope = (entity.graph_name, entity.domain_label)
        leading_chars = self._leading.get(scope)
        if not leading_chars:
            return []

        len1 = len(entity.normalized_value)
        # An empty value skips the leading-character gate, so it is reachable
        # from every anchor; conversely an empty anchor skips it entirely.
        keys = [entity.normalized_value[0], ""] if entity.normalized_value else leading_chars

        found: list[tuple[int, _EntityRecord]] = []
        for key in keys:
            for length, records in self._blocks.get((*scope, key), {}).items():
                if abs(len1 - length) > max(3, int(min(len1, length) * 0.4)):
                    continue
                self.inspections += len(records)
                found.extend(records)

        if self._by_acronym or self._by_flat:
            seen_positions = {pos for pos, _ in found}
            acronym = _multiword_acronym(entity.resolve_value)
            if acronym and len(acronym) >= 2:
                for pos, rec in self._by_flat.get((*scope, acronym), ()):
                    if pos not in seen_positions and _is_multiword_acronym_pair(
                        entity.resolve_value, rec.resolve_value, is_acronym_match
                    ):
                        seen_positions.add(pos)
                        found.append((pos, rec))
            flat_tokens = "".join(_acronym_tokens(entity.resolve_value))
            if flat_tokens and len(flat_tokens) >= 2:
                for pos, rec in self._by_acronym.get((*scope, flat_tokens), ()):
                    if pos not in seen_positions and _is_multiword_acronym_pair(
                        entity.resolve_value, rec.resolve_value, is_acronym_match
                    ):
                        seen_positions.add(pos)
                        found.append((pos, rec))

        selected = heapq.nsmallest(
            max_candidates,
            (
                (position, record)
                for position, record in found
                if record.node_id != entity.node_id and record.node_id not in used
            ),
            key=lambda item: item[0],
        )
        return [record for _, record in selected]


def _scan_candidates(
    entity: _EntityRecord,
    pool: list[_EntityRecord],
    max_candidates: int,
    used: set,
    is_acronym_match,
) -> list[_EntityRecord]:
    """Reference implementation: one linear pool scan per anchor."""
    candidates = []
    for other in pool:
        if other.node_id == entity.node_id or other.node_id in used:
            continue
        if other.graph_name != entity.graph_name:
            continue
        if other.domain_label != entity.domain_label:
            continue
        if _is_multiword_acronym_pair(
            entity.resolve_value, other.resolve_value, is_acronym_match
        ):
            candidates.append(other)
            continue
        len1 = len(entity.normalized_value)
        len2 = len(other.normalized_value)
        if abs(len1 - len2) > max(3, int(min(len1, len2) * 0.4)):
            continue
        tok1 = entity.normalized_value.split()[:1]
        tok2 = other.normalized_value.split()[:1]
        if tok1 and tok2 and tok1[0] != tok2[0] and not is_acronym_match(
            entity.normalized_value, other.normalized_value
        ):
            continue
        candidates.append(other)
    return candidates[:max_candidates]


class BaseEntityResolver(ABC):
    """Shared resolution strategy logic.

    Backend subclasses provide entity loading and merge execution, because those
    depend on node ID semantics, Cypher functions, and merge procedures.
    """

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

    @abstractmethod
    def _load_entities(
        self, graph_name: str, resolve_property: str
    ) -> list[_EntityRecord]:
        raise NotImplementedError

    @abstractmethod
    def _merge_groups(
        self, groups: list[list[_EntityRecord]], resolve_property: str
    ) -> int:
        raise NotImplementedError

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
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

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
        payload = {
            "task": "entity_deduplication_review",
            "instruction": (
                "Decide whether the candidate entity profiles refer to the same "
                "real-world entity in this graph context. Compare names, labels, "
                "descriptions, aliases, and supplied properties. Be conservative. "
                "Return only a "
                "JSON object and do not include markdown."
            ),
            "candidate": review_group,
            "user_aliases": aliases or {},
            "llm_guidance": llm_guidance or "",
            "expected_json": {
                "same_entity": "boolean",
                "confidence": "number from 0.0 to 1.0",
                "reason": "short explanation",
                "merge_allowed": "boolean",
            },
        }
        return json.dumps(payload, ensure_ascii=True, indent=2)

    @staticmethod
    def _parse_llm_json(content: str) -> dict:
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(content[start : end + 1])
            raise
