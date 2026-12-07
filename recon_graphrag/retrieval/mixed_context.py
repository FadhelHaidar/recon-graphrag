"""Mixed-context builder for local search.

Collects five candidate types from the entity subgraph — seed entities,
relationships, text units (chunks), community reports, and claims — then
ranks, token-packs, and renders them into a single context string for LLM
synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.models.artifacts import Citation
from recon_graphrag.retrieval._common import _CachedTokenCounter
from recon_graphrag.retrieval.citations import (
    _dedupe_citations,
    format_citation_metadata,
    resolve_chunk_citations,
    resolve_reference_citations,
)
from recon_graphrag.retrieval.community_levels import (
    CommunityLevelSelector,
    resolve_community_level,
)
from recon_graphrag.utils.tokens import (
    ApproximateTokenCounter,
    PackItem,
    PackResult,
    TokenCounter,
    pack_items,
)


# Data types
@dataclass(frozen=True)
class EntityCandidate:
    id: str
    name: str
    label: str
    description: str
    score: float
    # All labels minus the internal marker; `label` is the display fallback.
    labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelationshipCandidate:
    source_id: str
    source_name: str
    target_id: str
    target_name: str
    relationship_type: str
    description: str
    weight: float
    # 'out' when the centre entity is the source; direction is always
    # source_id -> target_id regardless.
    direction: str = ""


@dataclass(frozen=True)
class TextUnitCandidate:
    chunk_id: str
    text: str
    coverage: int  # number of matched entities this chunk links to


@dataclass(frozen=True)
class CommunityReportCandidate:
    community_id: str
    level: int
    report_text: str
    rating: float | None
    # Distinct retrieved entities belonging to this community.
    matches: int = 0


@dataclass(frozen=True)
class ClaimCandidate:
    claim_id: str
    entity_id: str
    claim_type: str
    description: str
    evidence_count: int
    status: str = "active"
    object_entity_id: str | None = None
    source_text: str | None = None
    text_unit_id: str | None = None
    start_date: str | None = None
    end_date: str | None = None


@dataclass
class MixedContextResult:
    context: str
    citations: list[Citation]
    included_entity_ids: list[str]
    included_chunk_ids: list[str]
    included_community_ids: list[str]
    included_claim_ids: list[str]
    used_tokens: int
    max_tokens: int
    # Sanitized notes about citations that could not be resolved.
    citation_warnings: list[dict[str, str]] = field(default_factory=list)
    # Candidates that survived packing, in packed order. Structured graph
    # evidence is built from these rather than from the rendered context.
    included_entities: list[EntityCandidate] = field(default_factory=list)
    included_relationships: list[RelationshipCandidate] = field(default_factory=list)
    included_community_reports: list[CommunityReportCandidate] = field(
        default_factory=list
    )


# Default allocation ratios
DEFAULT_ALLOCATION = {
    "text_units": 0.50,
    "community_reports": 0.10,
    "graph_facts": 0.40,
}


class MixedContextBuilder:
    """Build mixed-context from entity subgraph for local search."""

    def __init__(
        self,
        graph_store: GraphStore,
        embedder: BaseEmbedder | None = None,
        graph_name: str = "entity-graph",
        counter: TokenCounter | None = None,
    ):
        self.graph_store = graph_store
        self.embedder = embedder
        self.graph_name = graph_name
        self.counter = counter or ApproximateTokenCounter()

    def build_context(
        self,
        entity_matches: list[dict],
        entity_context_rows: list[dict],
        token_budget: int,
        allocation: dict[str, float] | None = None,
        community_level: CommunityLevelSelector = "coarsest",
        synthesize_citation_metadata: bool = False,
        synthesis_metadata_keys: list[str] | None = None,
    ) -> MixedContextResult:
        """Build mixed context from entity matches and their context.

        Args:
            entity_matches: Ranked entity matches from hybrid retrieval
                (list of {"id": str, "score": float}).
            entity_context_rows: Context rows from fetch_entity_context().
            token_budget: Total token budget for the context.
            allocation: Ratios per category. Defaults to
                50% text units, 10% community reports, 40% graph facts.
            community_level: Which community level to fetch reports from.
            synthesize_citation_metadata: Append the resolved citation
                metadata to the context sent to the LLM.
            synthesis_metadata_keys: Metadata keys to keep in that section.

        Returns:
            MixedContextResult with rendered context, citations, and telemetry.
        """
        alloc = allocation or DEFAULT_ALLOCATION
        self._validate_allocation(alloc)
        if token_budget < 0:
            raise ValueError("token_budget must be non-negative")
        counter = _CachedTokenCounter(self.counter)
        heading_reserve = counter.count(
            "=== Graph Facts ===\n\n=== Source Text ===\n\n"
            "=== Community Reports ===\n\n"
        )
        content_budget = max(token_budget - heading_reserve, 0)

        entity_ids = [m["id"] for m in entity_matches]
        entity_scores = {m["id"]: float(m.get("score", 0.0)) for m in entity_matches}

        entities = self._collect_entities(entity_matches, entity_context_rows)
        relationships = self._collect_relationships(entity_context_rows)
        chunk_ids_from_context = self._collect_chunk_ids(entity_context_rows)
        text_units = self._collect_text_units(chunk_ids_from_context, entity_ids)
        community_reports = self._collect_community_reports(
            entity_ids, community_level
        )
        claims = self._collect_claims(entity_ids)

        entities.sort(key=lambda e: (-entity_scores.get(e.id, 0.0), e.id))
        relationships.sort(key=lambda r: (-r.weight, r.source_id, r.target_id))
        text_units.sort(key=lambda t: (-t.coverage, t.chunk_id))
        community_reports.sort(
            key=lambda c: (-c.matches, -(c.rating or 0.0), c.community_id)
        )
        claims.sort(key=lambda c: (-c.evidence_count, c.claim_id))

        tu_items, cr_items, graph_fact_items = self._build_pack_items(
            entities, relationships, text_units, community_reports, claims, entity_scores
        )
        packed_tu, packed_cr, packed_gf = self._pack_categories(
            tu_items, cr_items, graph_fact_items, content_budget, alloc, counter
        )
        context = self._render_sections(packed_gf, packed_tu, packed_cr)

        entity_id_set = {e.id for e in entities}
        rel_key_set = {
            f"{r.source_id}:{r.relationship_type}:{r.target_id}"
            for r in relationships
        }
        claim_id_set = {c.claim_id for c in claims}

        included_entity_ids = [
            i.id for i in packed_gf.included if i.id in entity_id_set
        ]
        included_rel_keys = [
            i.id for i in packed_gf.included if i.id in rel_key_set
        ]
        included_chunk_ids = [i.id for i in packed_tu.included]
        included_community_ids = [i.id for i in packed_cr.included]
        included_claim_ids = [
            i.id for i in packed_gf.included if i.id in claim_id_set
        ]
        entities_by_id = {e.id: e for e in entities}
        relationships_by_key = {
            f"{r.source_id}:{r.relationship_type}:{r.target_id}": r
            for r in relationships
        }
        reports_by_id = {c.community_id: c for c in community_reports}

        citations, citation_warnings = self._resolve_citations(
            included_chunk_ids,
            included_entity_ids,
            included_rel_keys,
            included_claim_ids,
        )

        if synthesize_citation_metadata:
            citation_lines = format_citation_metadata(
                citations, synthesis_metadata_keys
            )
            if citation_lines:
                context = "\n\n".join(
                    [
                        context,
                        "=== Citation metadata ===\n"
                        + "\n".join(citation_lines),
                    ]
                )

        total_tokens = counter.count(context)

        return MixedContextResult(
            context=context,
            citations=citations,
            included_entity_ids=included_entity_ids,
            included_chunk_ids=included_chunk_ids,
            included_community_ids=included_community_ids,
            included_claim_ids=included_claim_ids,
            used_tokens=total_tokens,
            max_tokens=token_budget,
            citation_warnings=citation_warnings,
            included_entities=[
                entities_by_id[i.id]
                for i in packed_gf.included
                if i.id in entity_id_set
            ],
            included_relationships=[
                relationships_by_key[i.id]
                for i in packed_gf.included
                if i.id in rel_key_set
            ],
            included_community_reports=[
                reports_by_id[i.id]
                for i in packed_cr.included
                if i.id in reports_by_id
            ],
        )

    def _build_pack_items(
        self,
        entities: list[EntityCandidate],
        relationships: list[RelationshipCandidate],
        text_units: list[TextUnitCandidate],
        community_reports: list[CommunityReportCandidate],
        claims: list[ClaimCandidate],
        entity_scores: dict[str, float],
    ) -> tuple[list[PackItem], list[PackItem], list[PackItem]]:
        entity_items = [
            PackItem(
                id=e.id,
                text=self._render_entity(e),
                priority=entity_scores.get(e.id, 0.0),
            )
            for e in entities
        ]
        rel_items = [
            PackItem(
                id=f"{r.source_id}:{r.relationship_type}:{r.target_id}",
                text=self._render_relationship(r),
                priority=r.weight,
            )
            for r in relationships
        ]
        tu_items = [
            PackItem(id=t.chunk_id, text=t.text, priority=float(t.coverage))
            for t in text_units
        ]
        cr_items = [
            PackItem(
                id=c.community_id,
                text=self._render_community_report(c),
                priority=c.rating or 0.0,
            )
            for c in community_reports
        ]
        claim_items = [
            PackItem(
                id=c.claim_id,
                text=self._render_claim(c),
                priority=float(c.evidence_count),
            )
            for c in claims
        ]
        return tu_items, cr_items, entity_items + rel_items + claim_items

    def _pack_categories(
        self,
        tu_items: list[PackItem],
        cr_items: list[PackItem],
        graph_fact_items: list[PackItem],
        content_budget: int,
        alloc: dict[str, float],
        counter: TokenCounter,
    ) -> tuple[PackResult, PackResult, PackResult]:
        budgets = self._compute_budgets(content_budget, alloc)
        packed_tu = pack_items(tu_items, budgets["text_units"], counter)
        packed_cr = pack_items(cr_items, budgets["community_reports"], counter)
        packed_gf = pack_items(graph_fact_items, budgets["graph_facts"], counter)

        overflow = max(
            content_budget
            - packed_tu.used_tokens
            - packed_cr.used_tokens
            - packed_gf.used_tokens,
            0,
        )
        if overflow > 0:
            packed_tu, overflow = self._pack_overflow(
                packed_tu, tu_items, overflow, counter=counter
            )
            packed_gf, overflow = self._pack_overflow(
                packed_gf, graph_fact_items, overflow, counter=counter
            )
            packed_cr, overflow = self._pack_overflow(
                packed_cr, cr_items, overflow, counter=counter
            )
            # Overflow can admit a report the report budget skipped; keep the
            # overlap-first ranking in the final order.
            cr_rank = {item.id: index for index, item in enumerate(cr_items)}
            packed_cr = PackResult(
                included=sorted(
                    packed_cr.included, key=lambda item: cr_rank[item.id]
                ),
                excluded=packed_cr.excluded,
                used_tokens=packed_cr.used_tokens,
                max_tokens=packed_cr.max_tokens,
                truncated_item_ids=packed_cr.truncated_item_ids,
            )
        return packed_tu, packed_cr, packed_gf

    @staticmethod
    def _render_sections(
        packed_gf: PackResult, packed_tu: PackResult, packed_cr: PackResult
    ) -> str:
        sections: list[str] = []
        if packed_gf.included:
            sections.append(
                "=== Graph Facts ===\n"
                + "\n\n".join(i.text for i in packed_gf.included)
            )
        if packed_tu.included:
            sections.append(
                "=== Source Text ===\n"
                + "\n\n".join(i.text for i in packed_tu.included)
            )
        if packed_cr.included:
            sections.append(
                "=== Community Reports ===\n"
                + "\n\n".join(i.text for i in packed_cr.included)
            )
        return "\n\n".join(sections)

    def _resolve_citations(
        self,
        included_chunk_ids: list[str],
        included_entity_ids: list[str],
        included_rel_keys: list[str],
        included_claim_ids: list[str],
    ) -> tuple[list[Citation], list[dict[str, str]]]:
        # Citations may only reference evidence that survived packing.
        citations: list[Citation] = []
        citation_warnings: list[dict[str, str]] = []
        if included_chunk_ids:
            try:
                citations = resolve_chunk_citations(
                    self.graph_store, self.graph_name, included_chunk_ids
                )
            except Exception:
                citation_warnings.append(
                    {"code": "citation_resolution_failed", "stage": "chunk"}
                )
        references = [
            *(
                {"target_type": "entity", "target_id": entity_id}
                for entity_id in included_entity_ids
            ),
            *(
                {"target_type": "relationship", "target_id": rel_key}
                for rel_key in included_rel_keys
            ),
            *(
                {"target_type": "claim", "target_id": claim_id}
                for claim_id in included_claim_ids
            ),
        ]
        if references:
            try:
                citations.extend(
                    resolve_reference_citations(
                        self.graph_store, self.graph_name, references
                    )
                )
            except Exception:
                citation_warnings.append(
                    {"code": "citation_resolution_failed", "stage": "reference"}
                )
        return _dedupe_citations(citations), citation_warnings

    # Candidate collection
    def _collect_entities(
        self,
        entity_matches: list[dict],
        entity_context_rows: list[dict],
    ) -> list[EntityCandidate]:
        rows_by_id = {
            str(row.get("entity_id", "")): row
            for row in entity_context_rows
            if row.get("entity_id")
        }
        entities: list[EntityCandidate] = []
        seen: set[str] = set()
        for match in entity_matches:
            eid = match["id"]
            if eid in seen:
                continue
            seen.add(eid)
            row = rows_by_id.get(eid, {})
            labels = row.get("entity_labels", []) or []
            entities.append(
                EntityCandidate(
                    id=eid,
                    name=row.get("entity_name", "") or (eid if row else ""),
                    label=next(
                        (label for label in labels if label != "__Entity__"), "Entity"
                    ),
                    description=row.get("entity_description", "") or "",
                    score=float(match.get("score", 0.0)),
                    labels=tuple(
                        str(label) for label in labels if label != "__Entity__"
                    ),
                )
            )
        return entities

    def _collect_relationships(
        self, entity_context_rows: list[dict]
    ) -> list[RelationshipCandidate]:
        rels: list[RelationshipCandidate] = []
        seen: set[str] = set()
        for row in entity_context_rows:
            for record in row.get("relationship_records", []) or []:
                rel_type = str(record.get("rel", "")).strip()
                source_id = str(record.get("source_id", "")).strip()
                target_id = str(record.get("target_id", "")).strip()
                if not rel_type or not source_id or not target_id:
                    continue
                key = f"{source_id}:{rel_type}:{target_id}"
                if key in seen:
                    continue
                seen.add(key)
                rels.append(
                    RelationshipCandidate(
                        source_id=source_id,
                        source_name=str(record.get("source_name", source_id)),
                        target_id=target_id,
                        target_name=str(record.get("target_name", target_id)),
                        relationship_type=rel_type,
                        description=str(record.get("description", "")),
                        weight=float(record.get("weight", 1.0) or 1.0),
                        direction=str(record.get("dir", "")),
                    )
                )
        return rels

    def _collect_chunk_ids(self, entity_context_rows: list[dict]) -> list[str]:
        seen: set[str] = set()
        chunk_ids: list[str] = []
        for row in entity_context_rows:
            for cid in row.get("source_chunk_ids", []):
                cid = str(cid).strip()
                if cid and cid not in seen:
                    seen.add(cid)
                    chunk_ids.append(cid)
        return chunk_ids

    def _collect_text_units(
        self, chunk_ids: list[str], entity_ids: list[str]
    ) -> list[TextUnitCandidate]:
        if not chunk_ids:
            return []
        rows = self.graph_store.execute_query(
            """
            UNWIND $chunk_ids AS cid
            MATCH (c:Chunk {id: cid, graph_name: $graph_name})
            OPTIONAL MATCH (c)-[:FROM_CHUNK]->(e:__Entity__ {graph_name: $graph_name})
            WITH c, collect(DISTINCT coalesce(
                e.human_readable_id, e.canonical_key, e.id
            )) AS linked_entities
            RETURN c.id AS chunk_id,
                   c.text AS text,
                   linked_entities
            """,
            {"chunk_ids": chunk_ids, "graph_name": self.graph_name},
        )
        entity_set = set(entity_ids)
        candidates: list[TextUnitCandidate] = []
        for row in rows:
            text = row.get("text", "")
            if not text:
                continue
            linked = set(row.get("linked_entities", []))
            coverage = len(linked & entity_set)
            candidates.append(
                TextUnitCandidate(
                    chunk_id=row["chunk_id"],
                    text=text,
                    coverage=max(coverage, 1),
                )
            )
        return candidates

    def _collect_community_reports(
        self,
        entity_ids: list[str],
        community_level: CommunityLevelSelector,
    ) -> list[CommunityReportCandidate]:
        if not entity_ids:
            return []

        resolved_level = resolve_community_level(
            self.graph_store, self.graph_name, community_level
        )
        if resolved_level is None:
            return []

        rows = self.graph_store.execute_query(
            """
            UNWIND $entity_ids AS eid
            MATCH (e:__Entity__ {graph_name: $graph_name})-[:IN_COMMUNITY]->
                  (c:Community {graph_name: $graph_name, level: $level})
            WHERE e.id = eid OR e.canonical_key = eid OR e.human_readable_id = eid
            WITH c, count(DISTINCT e) AS matches
            WHERE c.report_text <> ''
            RETURN c.id AS community_id,
                   c.level AS level,
                   c.report_text AS report_text,
                   c.rating AS rating,
                   matches
            """,
            {
                "entity_ids": entity_ids,
                "graph_name": self.graph_name,
                "level": resolved_level,
            },
        )
        return [
            CommunityReportCandidate(
                community_id=row["community_id"],
                level=row["level"],
                report_text=row["report_text"],
                rating=row.get("rating"),
                matches=int(row.get("matches") or 0),
            )
            for row in rows
        ]

    def _collect_claims(
        self, entity_ids: list[str]
    ) -> list[ClaimCandidate]:
        if not entity_ids:
            return []
        rows = self.graph_store.get_claims_for_entities(
            self.graph_name, entity_ids
        )
        by_claim: dict[str, ClaimCandidate] = {}
        for row in rows:
            cid = row.get("claim_id", "")
            if not cid:
                continue
            if cid in by_claim:
                old = by_claim[cid]
                by_claim[cid] = ClaimCandidate(
                    claim_id=cid,
                    entity_id=old.entity_id,
                    claim_type=old.claim_type,
                    description=old.description,
                    evidence_count=old.evidence_count + 1,
                    status=old.status,
                    object_entity_id=old.object_entity_id,
                    source_text=old.source_text,
                    text_unit_id=old.text_unit_id,
                    start_date=old.start_date,
                    end_date=old.end_date,
                )
            else:
                by_claim[cid] = ClaimCandidate(
                    claim_id=cid,
                    entity_id=row.get("entity_id", ""),
                    claim_type=row.get("claim_type", "general"),
                    description=row.get("description", ""),
                    evidence_count=1,
                    status=row.get("status", "active"),
                    object_entity_id=row.get("object_entity_id"),
                    source_text=row.get("source_text"),
                    text_unit_id=row.get("text_unit_id"),
                    start_date=row.get("start_date"),
                    end_date=row.get("end_date"),
                )
        return list(by_claim.values())

    # Budget computation
    def _compute_budgets(
        self, total: int, alloc: dict[str, float]
    ) -> dict[str, int]:
        tu_ratio = alloc.get("text_units", 0.5)
        cr_ratio = alloc.get("community_reports", 0.1)
        gf_ratio = alloc.get("graph_facts", 0.4)
        return {
            "text_units": int(total * tu_ratio),
            "community_reports": int(total * cr_ratio),
            "graph_facts": int(total * gf_ratio),
        }

    @staticmethod
    def _validate_allocation(allocation: dict[str, float]) -> None:
        values = [
            allocation.get("text_units", 0.5),
            allocation.get("community_reports", 0.1),
            allocation.get("graph_facts", 0.4),
        ]
        if any(value < 0 for value in values):
            raise ValueError("mixed-context allocation ratios must be non-negative")
        if sum(values) > 1.000001:
            raise ValueError("mixed-context allocation ratios must sum to at most 1")

    def _pack_overflow(
        self,
        packed: PackResult,
        all_items: list[PackItem],
        overflow: int,
        *,
        counter: TokenCounter | None = None,
    ) -> tuple[PackResult, int]:
        included_ids = {item.id for item in packed.included}
        remaining = [item for item in all_items if item.id not in included_ids]
        extra = pack_items(remaining, overflow, counter or self.counter)
        extra_ids = {item.id for item in extra.included}
        merged = PackResult(
            included=packed.included + extra.included,
            excluded=[item for item in remaining if item.id not in extra_ids],
            used_tokens=packed.used_tokens + extra.used_tokens,
            max_tokens=packed.max_tokens + overflow,
            truncated_item_ids=packed.truncated_item_ids + extra.truncated_item_ids,
        )
        return merged, overflow - extra.used_tokens

    # Rendering
    @staticmethod
    def _render_entity(e: EntityCandidate) -> str:
        label = e.label or "Entity"
        name = e.name or e.id
        desc = e.description
        if desc:
            return f"[{label}] {name}: {desc}"
        return f"[{label}] {name}"

    @staticmethod
    def _render_relationship(r: RelationshipCandidate) -> str:
        line = f"{r.source_name} --[{r.relationship_type}]--> {r.target_name}"
        if r.description:
            line += f": {r.description}"
        return line

    @staticmethod
    def _render_community_report(c: CommunityReportCandidate) -> str:
        header = f"Community {c.community_id} (level {c.level})"
        if c.rating is not None:
            header += f" [rating: {c.rating}]"
        return f"{header}:\n{c.report_text}"

    @staticmethod
    def _render_claim(c: ClaimCandidate) -> str:
        parts = [c.claim_type]
        if c.status:
            parts.append(f"status: {c.status}")
        if c.start_date or c.end_date:
            parts.append(f"dates: {c.start_date or '?'}..{c.end_date or '?'}")
        if c.object_entity_id:
            parts.append(f"object: {c.object_entity_id}")
        line = f"[{c.claim_id}] ({'; '.join(parts)}) {c.description}"
        if c.source_text:
            line += f" Source: {c.source_text[:200]}"
        return line
