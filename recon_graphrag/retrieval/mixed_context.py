"""Mixed-context builder for local and DRIFT entity retrieval."""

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
from recon_graphrag.retrieval.community_levels import CommunityLevelSelector, resolve_community_level
from recon_graphrag.utils.tokens import ApproximateTokenCounter, PackItem, PackResult, TokenCounter, pack_items


@dataclass(frozen=True)
class EntityCandidate:
    id: str
    name: str
    label: str
    description: str
    score: float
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
    direction: str = ""
    source_chunk_ids: tuple[str, ...] = ()
    has_source_chunk_ids: bool = False


@dataclass(frozen=True)
class TextUnitCandidate:
    chunk_id: str
    text: str
    coverage: int


@dataclass(frozen=True)
class CommunityReportCandidate:
    community_id: str
    level: int
    report_text: str
    rating: float | None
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
    citation_warnings: list[dict[str, str]] = field(default_factory=list)
    included_entities: list[EntityCandidate] = field(default_factory=list)
    included_relationships: list[RelationshipCandidate] = field(default_factory=list)
    included_community_reports: list[CommunityReportCandidate] = field(default_factory=list)
    pending_chunk_ids: list[str] = field(default_factory=list)
    pending_references: list[dict] = field(default_factory=list)


DEFAULT_ALLOCATION = {"text_units": 0.50, "community_reports": 0.10, "graph_facts": 0.40}


class MixedContextBuilder:
    """Rank, token-pack, and render entities, relationships, chunks, claims, and reports."""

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
        resolve_citations: bool = True,
    ) -> MixedContextResult:
        """Build budgeted mixed context, resolved citations, and packed evidence items."""
        alloc = allocation or DEFAULT_ALLOCATION
        self._validate_allocation(alloc)
        if token_budget < 0:
            raise ValueError("token_budget must be non-negative")

        counter = _CachedTokenCounter(self.counter)
        heading_reserve = counter.count("=== Graph Facts ===\n\n=== Source Text ===\n\n=== Community Reports ===\n\n")
        content_budget = max(token_budget - heading_reserve, 0)

        entity_ids = [match["id"] for match in entity_matches]
        entity_scores = {match["id"]: float(match.get("score", 0.0)) for match in entity_matches}

        entities = sorted(
            self._collect_entities(entity_matches, entity_context_rows),
            key=lambda e: (-entity_scores.get(e.id, 0.0), e.id),
        )
        relationships = sorted(
            self._collect_relationships(entity_context_rows),
            key=lambda r: (-r.weight, r.source_id, r.target_id),
        )
        text_units = sorted(
            self._collect_text_units(entity_context_rows, entity_ids),
            key=lambda t: (-t.coverage, t.chunk_id),
        )
        community_reports = sorted(
            self._collect_community_reports(entity_ids, community_level),
            key=lambda c: (-c.matches, -(c.rating or 0.0), c.community_id),
        )
        claims = sorted(self._collect_claims(entity_ids), key=lambda c: (-c.evidence_count, c.claim_id))

        tu_items, cr_items, graph_fact_items = self._build_pack_items(
            entities, relationships, text_units, community_reports, claims, entity_scores
        )
        packed_tu, packed_cr, packed_gf = self._pack_categories(
            tu_items, cr_items, graph_fact_items, content_budget, alloc, counter
        )
        context = self._render_sections(packed_gf, packed_tu, packed_cr)

        entity_id_set = {e.id for e in entities}
        rel_key_set = {f"{r.source_id}:{r.relationship_type}:{r.target_id}" for r in relationships}
        claim_id_set = {c.claim_id for c in claims}

        included_entity_ids = [i.id for i in packed_gf.included if i.id in entity_id_set]
        included_rel_keys = [i.id for i in packed_gf.included if i.id in rel_key_set]
        included_chunk_ids = [i.id for i in packed_tu.included]
        included_community_ids = [i.id for i in packed_cr.included]
        included_claim_ids = [i.id for i in packed_gf.included if i.id in claim_id_set]

        entities_by_id = {e.id: e for e in entities}
        relationships_by_key = {f"{r.source_id}:{r.relationship_type}:{r.target_id}": r for r in relationships}
        reports_by_id = {c.community_id: c for c in community_reports}
        included_relationships = [relationships_by_key[i] for i in included_rel_keys]

        pending_chunk_ids, pending_references = self._gather_citation_inputs(
            entity_context_rows=entity_context_rows,
            included_chunk_ids=included_chunk_ids,
            included_entity_ids=included_entity_ids,
            included_relationships=included_relationships,
            included_claim_ids=included_claim_ids,
        )
        if resolve_citations:
            citations, citation_warnings = self._resolve_citations(pending_chunk_ids, pending_references)
            if synthesize_citation_metadata:
                if citation_lines := format_citation_metadata(citations, synthesis_metadata_keys):
                    context = "\n\n".join([context, "=== Citation metadata ===\n" + "\n".join(citation_lines)])
            out_pending_chunks: list[str] = []
            out_pending_refs: list[dict] = []
        else:
            citations, citation_warnings = [], []
            out_pending_chunks = pending_chunk_ids
            out_pending_refs = pending_references

        return MixedContextResult(
            context=context,
            citations=citations,
            included_entity_ids=included_entity_ids,
            included_chunk_ids=included_chunk_ids,
            included_community_ids=included_community_ids,
            included_claim_ids=included_claim_ids,
            used_tokens=counter.count(context),
            max_tokens=token_budget,
            citation_warnings=citation_warnings,
            included_entities=[entities_by_id[i] for i in included_entity_ids],
            included_relationships=included_relationships,
            included_community_reports=[reports_by_id[i] for i in included_community_ids if i in reports_by_id],
            pending_chunk_ids=out_pending_chunks,
            pending_references=out_pending_refs,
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
        entity_items = [PackItem(id=e.id, text=self._render_entity(e), priority=entity_scores.get(e.id, 0.0)) for e in entities]
        rel_items = [
            PackItem(
                id=f"{r.source_id}:{r.relationship_type}:{r.target_id}",
                text=self._render_relationship(r),
                priority=r.weight,
            )
            for r in relationships
        ]
        tu_items = [PackItem(id=t.chunk_id, text=t.text, priority=float(t.coverage)) for t in text_units]
        cr_items = [
            PackItem(id=c.community_id, text=self._render_community_report(c), priority=c.rating or 0.0)
            for c in community_reports
        ]
        claim_items = [
            PackItem(id=c.claim_id, text=self._render_claim(c), priority=float(c.evidence_count)) for c in claims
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

        overflow = max(content_budget - packed_tu.used_tokens - packed_cr.used_tokens - packed_gf.used_tokens, 0)
        if overflow > 0:
            packed_tu, overflow = self._pack_overflow(packed_tu, tu_items, overflow, counter=counter)
            packed_gf, overflow = self._pack_overflow(packed_gf, graph_fact_items, overflow, counter=counter)
            packed_cr, overflow = self._pack_overflow(packed_cr, cr_items, overflow, counter=counter)
            cr_rank = {item.id: index for index, item in enumerate(cr_items)}
            packed_cr = PackResult(
                included=sorted(packed_cr.included, key=lambda item: cr_rank[item.id]),
                excluded=packed_cr.excluded,
                used_tokens=packed_cr.used_tokens,
                max_tokens=packed_cr.max_tokens,
                truncated_item_ids=packed_cr.truncated_item_ids,
            )
        return packed_tu, packed_cr, packed_gf

    @staticmethod
    def _render_sections(packed_gf: PackResult, packed_tu: PackResult, packed_cr: PackResult) -> str:
        sections: list[str] = []
        for heading, packed in (
            ("=== Graph Facts ===", packed_gf),
            ("=== Source Text ===", packed_tu),
            ("=== Community Reports ===", packed_cr),
        ):
            if packed.included:
                sections.append(heading + "\n" + "\n\n".join(item.text for item in packed.included))
        return "\n\n".join(sections)

    @staticmethod
    def _gather_citation_inputs(
        *,
        entity_context_rows: list[dict],
        included_chunk_ids: list[str],
        included_entity_ids: list[str],
        included_relationships: list[RelationshipCandidate],
        included_claim_ids: list[str],
    ) -> tuple[list[str], list[dict]]:
        rows_by_entity: dict[str, dict] = {}
        for row in entity_context_rows:
            if eid := str(row.get("entity_id") or row.get("title") or ""):
                rows_by_entity.setdefault(eid, row)

        chunk_ids: list[str] = list(included_chunk_ids)
        references: list[dict] = []

        for eid in included_entity_ids:
            row = rows_by_entity.get(eid)
            if row is not None and isinstance(row.get("source_chunk_ids"), list):
                chunk_ids.extend(str(cid).strip() for cid in row["source_chunk_ids"] if str(cid).strip())
            else:
                references.append({"target_type": "entity", "target_id": eid})

        for rel in included_relationships:
            if rel.has_source_chunk_ids:
                chunk_ids.extend(rel.source_chunk_ids)
            else:
                references.append({
                    "target_type": "relationship",
                    "target_id": f"{rel.source_id}:{rel.relationship_type}:{rel.target_id}",
                })

        for cid in included_claim_ids:
            references.append({"target_type": "claim", "target_id": cid})

        return list(dict.fromkeys(chunk_ids)), references

    def _resolve_citations(
        self,
        chunk_ids: list[str],
        references: list[dict],
    ) -> tuple[list[Citation], list[dict[str, str]]]:
        citations: list[Citation] = []
        citation_warnings: list[dict[str, str]] = []
        if chunk_ids:
            try:
                citations = resolve_chunk_citations(self.graph_store, self.graph_name, chunk_ids)
            except Exception:
                citation_warnings.append({"code": "citation_resolution_failed", "stage": "chunk"})
        if references:
            try:
                citations.extend(resolve_reference_citations(self.graph_store, self.graph_name, references))
            except Exception:
                citation_warnings.append({"code": "citation_resolution_failed", "stage": "reference"})
        return _dedupe_citations(citations), citation_warnings

    def _collect_entities(
        self, entity_matches: list[dict], entity_context_rows: list[dict]
    ) -> list[EntityCandidate]:
        rows_by_id = {str(r.get("entity_id", "")): r for r in entity_context_rows if r.get("entity_id")}
        entities: list[EntityCandidate] = []
        seen: set[str] = set()
        for match in entity_matches:
            eid = match["id"]
            if eid in seen:
                continue
            seen.add(eid)
            row = rows_by_id.get(eid, {})
            labels = row.get("entity_labels", []) or []
            filtered_labels = tuple(str(lbl) for lbl in labels if lbl != "__Entity__")
            entities.append(
                EntityCandidate(
                    id=eid,
                    name=row.get("entity_name", "") or (eid if row else ""),
                    label=filtered_labels[0] if filtered_labels else "Entity",
                    description=row.get("entity_description", "") or "",
                    score=float(match.get("score", 0.0)),
                    labels=filtered_labels,
                )
            )
        return entities

    def _collect_relationships(self, entity_context_rows: list[dict]) -> list[RelationshipCandidate]:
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
                has_chunks = "source_chunk_ids" in record
                raw_chunks = record.get("source_chunk_ids") or []
                chunk_ids = tuple(str(cid).strip() for cid in raw_chunks if str(cid).strip())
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
                        source_chunk_ids=chunk_ids,
                        has_source_chunk_ids=has_chunks,
                    )
                )
        return rels

    def _collect_chunk_ids(self, entity_context_rows: list[dict]) -> list[str]:
        return list(
            dict.fromkeys(
                cid
                for row in entity_context_rows
                for raw_cid in row.get("source_chunk_ids", [])
                if (cid := str(raw_cid).strip())
            )
        )

    def _collect_text_units(self, entity_context_rows: list[dict], entity_ids: list[str]) -> list[TextUnitCandidate]:
        chunk_ids = self._collect_chunk_ids(entity_context_rows)
        if not chunk_ids:
            return []
        inline_text: dict[str, str] = {}
        inline_entities: dict[str, set[str]] = {}
        for row in entity_context_rows:
            row_cids = [str(raw).strip() for raw in (row.get("source_chunk_ids") or []) if str(raw).strip()]
            row_texts = row.get("source_text") or []
            eid = str(row.get("entity_id") or "")
            if len(row_cids) == len(row_texts):
                for cid, text in zip(row_cids, row_texts, strict=True):
                    if isinstance(text, str) and text:
                        inline_text.setdefault(cid, text)
                        if eid:
                            inline_entities.setdefault(cid, set()).add(eid)

        missing_ids = [cid for cid in chunk_ids if cid not in inline_text]
        candidates: list[TextUnitCandidate] = [
            TextUnitCandidate(
                chunk_id=cid,
                text=inline_text[cid],
                coverage=max(len(inline_entities.get(cid, ())), 1),
            )
            for cid in chunk_ids
            if cid in inline_text
        ]
        if missing_ids:
            rows = self.graph_store.execute_query(
                """
                UNWIND $chunk_ids AS cid
                MATCH (c:Chunk {id: cid, graph_name: $graph_name})
                OPTIONAL MATCH (c)-[:FROM_CHUNK]->(e:__Entity__ {graph_name: $graph_name})
                WITH c, collect(DISTINCT coalesce(e.human_readable_id, e.canonical_key, e.id)) AS linked_entities
                RETURN c.id AS chunk_id, c.text AS text, linked_entities
                """,
                {"chunk_ids": missing_ids, "graph_name": self.graph_name},
            )
            entity_set = set(entity_ids)
            for row in rows:
                text = row.get("text", "")
                if not text:
                    continue
                coverage = len(set(row.get("linked_entities", [])) & entity_set)
                candidates.append(TextUnitCandidate(chunk_id=row["chunk_id"], text=text, coverage=max(coverage, 1)))
        return candidates

    def _collect_community_reports(
        self, entity_ids: list[str], community_level: CommunityLevelSelector
    ) -> list[CommunityReportCandidate]:
        if not entity_ids:
            return []
        resolved_level = resolve_community_level(self.graph_store, self.graph_name, community_level)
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
            RETURN c.id AS community_id, c.level AS level, c.report_text AS report_text, c.rating AS rating, matches
            """,
            {"entity_ids": entity_ids, "graph_name": self.graph_name, "level": resolved_level},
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

    def _collect_claims(self, entity_ids: list[str]) -> list[ClaimCandidate]:
        if not entity_ids:
            return []
        rows = self.graph_store.get_claims_for_entities(self.graph_name, entity_ids)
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

    def _compute_budgets(self, total: int, alloc: dict[str, float]) -> dict[str, int]:
        return {
            "text_units": int(total * alloc.get("text_units", 0.5)),
            "community_reports": int(total * alloc.get("community_reports", 0.1)),
            "graph_facts": int(total * alloc.get("graph_facts", 0.4)),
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
        self, packed: PackResult, all_items: list[PackItem], overflow: int, *, counter: TokenCounter | None = None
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

    @staticmethod
    def _render_entity(e: EntityCandidate) -> str:
        header = f"[{e.label or 'Entity'}] {e.name or e.id}"
        return f"{header}: {e.description}" if e.description else header

    @staticmethod
    def _render_relationship(r: RelationshipCandidate) -> str:
        line = f"{r.source_name} --[{r.relationship_type}]--> {r.target_name}"
        return f"{line}: {r.description}" if r.description else line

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
        return f"{line} Source: {c.source_text[:200]}" if c.source_text else line
