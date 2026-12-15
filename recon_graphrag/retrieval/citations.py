"""Citation resolution for search results."""

from __future__ import annotations

import json
import re

from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.models.artifacts import Citation, citation_excerpt

_INTERNAL_METADATA_KEYS = {"embedding", "graph_name", "id", "text", "text_hash", "created", "updated"}
_REL_TYPE_SEGMENT_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _parse_relationship_endpoint_key(key: str) -> list[tuple[str, str, str]]:
    """Parse ``source:REL_TYPE:target`` keys while preserving colons in entity IDs."""
    parts = key.split(":")
    if len(parts) < 3:
        return []
    indices = [i for i in range(1, len(parts) - 1) if _REL_TYPE_SEGMENT_RE.fullmatch(parts[i])]
    if not indices:
        return []
    candidates: list[tuple[str, str, str]] = []
    for idx in indices:
        source = ":".join(parts[:idx]).strip()
        rel_type = parts[idx].strip()
        target = ":".join(parts[idx + 1 :]).strip()
        if source and rel_type and target:
            candidates.append((source, rel_type, target))
    return candidates


def resolve_entity_citations(graph_store: GraphStore, entity_ids: list[str], graph_name: str) -> list[Citation]:
    """Resolve entity IDs to source chunk citations via ``FROM_CHUNK`` edges."""
    return resolve_chunk_citations(graph_store, graph_name, _entity_chunk_ids(graph_store, graph_name, entity_ids))


def _entity_chunk_ids(graph_store: GraphStore, graph_name: str, entity_ids: list[str]) -> list[str]:
    if not entity_ids:
        return []
    rows = graph_store.execute_query(
        """
        UNWIND $entity_ids AS eid
        MATCH (e:__Entity__ {graph_name: $graph_name})
        WHERE e.id = eid OR e.canonical_key = eid OR e.human_readable_id = eid
        MATCH (c:Chunk {graph_name: $graph_name})-[:FROM_CHUNK]->(e)
        RETURN DISTINCT c.id AS chunk_id
        """,
        {"entity_ids": entity_ids, "graph_name": graph_name},
    )
    return [row["chunk_id"] for row in rows if row.get("chunk_id")]


def resolve_chunk_citations(graph_store: GraphStore, graph_name: str, chunk_ids: list[str]) -> list[Citation]:
    """Resolve chunk IDs to deduplicated Citation records."""
    if not chunk_ids:
        return []
    rows = graph_store.resolve_chunk_citations(graph_name, chunk_ids)
    seen: set[str] = set()
    citations: list[Citation] = []
    for row in rows:
        cid = row.get("chunk_id", "")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        citations.append(
            Citation(
                document_id=row.get("document_id", ""),
                chunk_id=cid,
                document_name=row.get("document_name"),
                page_start=row.get("page_start"),
                page_end=row.get("page_end"),
                excerpt=citation_excerpt(row["excerpt"]) if row.get("excerpt") else None,
                metadata=_citation_metadata(row),
            )
        )
    return citations


def resolve_claim_citations(graph_store: GraphStore, graph_name: str, claim_ids: list[str]) -> list[Citation]:
    """Resolve claim IDs to source chunk citations via ``SOURCED_FROM`` edges."""
    return resolve_chunk_citations(graph_store, graph_name, _claim_chunk_ids(graph_store, graph_name, claim_ids))


def _claim_chunk_ids(graph_store: GraphStore, graph_name: str, claim_ids: list[str]) -> list[str]:
    if not claim_ids:
        return []
    rows = graph_store.execute_query(
        """
        UNWIND $claim_ids AS cid
        MATCH (c:Claim {id: cid, graph_name: $graph_name})-[:SOURCED_FROM]->
              (ch:Chunk {graph_name: $graph_name})
        RETURN DISTINCT ch.id AS chunk_id
        """,
        {"graph_name": graph_name, "claim_ids": claim_ids},
    )
    return [row["chunk_id"] for row in rows if row.get("chunk_id")]


def resolve_relationship_citations(
    graph_store: GraphStore, graph_name: str, relationship_keys: list[str]
) -> list[Citation]:
    """Resolve relationship keys to citations via ``source_chunk_ids``."""
    return resolve_chunk_citations(
        graph_store, graph_name, _relationship_chunk_ids(graph_store, graph_name, relationship_keys)
    )


def _relationship_chunk_ids(
    graph_store: GraphStore, graph_name: str, relationship_keys: list[str]
) -> list[str]:
    if not relationship_keys:
        return []
    triples: list[dict[str, str]] = []
    direct_keys: list[str] = []
    for key in relationship_keys:
        if parsed := _parse_relationship_endpoint_key(key):
            for source, rel_type, target in parsed:
                triples.append({"source": source, "rel_type": rel_type, "target": target, "key": key})
        else:
            direct_keys.append(key)

    chunk_ids: list[str] = []
    if triples:
        rows = graph_store.execute_query(
            """
            UNWIND $triples AS t
            MATCH (source:__Entity__ {graph_name: $graph_name})
            WHERE source.human_readable_id = t.source
               OR source.canonical_key = t.source
               OR source.id = t.source
            MATCH (source)-[r]->(target:__Entity__ {graph_name: $graph_name})
            WHERE type(r) = t.rel_type
              AND (target.human_readable_id = t.target
                   OR target.canonical_key = t.target
                   OR target.id = t.target)
            UNWIND coalesce(r.source_chunk_ids, []) AS chunk_id
            RETURN DISTINCT chunk_id
            """,
            {"graph_name": graph_name, "triples": triples},
        )
        chunk_ids.extend(row["chunk_id"] for row in rows if row.get("chunk_id"))

    if direct_keys:
        rows = graph_store.execute_query(
            """
            MATCH (source:__Entity__ {graph_name: $graph_name})-[r]->
                  (target:__Entity__ {graph_name: $graph_name})
            WITH r,
                 coalesce(source.human_readable_id, source.canonical_key, source.id)
                   + ':' + type(r) + ':'
                   + coalesce(target.human_readable_id, target.canonical_key, target.id)
                 AS endpoint_key
            WHERE r.human_readable_id IN $relationship_keys
               OR r.canonical_key IN $relationship_keys
               OR r.id IN $relationship_keys
               OR endpoint_key IN $relationship_keys
            UNWIND coalesce(r.source_chunk_ids, []) AS chunk_id
            RETURN DISTINCT chunk_id
            """,
            {"graph_name": graph_name, "relationship_keys": direct_keys},
        )
        chunk_ids.extend(row["chunk_id"] for row in rows if row.get("chunk_id"))

    return list(dict.fromkeys(chunk_ids))


def resolve_reference_citations(
    graph_store: GraphStore, graph_name: str, references: list[dict]
) -> list[Citation]:
    """Resolve validated entity, claim, and relationship references into ordered Citations."""
    entity_ids: list[str] = []
    claim_ids: list[str] = []
    relationship_keys: list[str] = []
    seen_refs: set[tuple[str, str]] = set()
    for ref in references:
        if not isinstance(ref, dict):
            continue
        target_id = str(ref.get("target_id", "")).strip()
        target_type = str(ref.get("target_type", "")).strip()
        if not target_id or (target_type, target_id) in seen_refs:
            continue
        seen_refs.add((target_type, target_id))
        if target_type == "entity":
            entity_ids.append(target_id)
        elif target_type == "claim":
            claim_ids.append(target_id)
        elif target_type == "relationship":
            relationship_keys.append(target_id)

    entity_chunk_ids = _entity_chunk_ids(graph_store, graph_name, entity_ids)
    claim_chunk_ids = _claim_chunk_ids(graph_store, graph_name, claim_ids)
    relationship_chunk_ids = _relationship_chunk_ids(graph_store, graph_name, relationship_keys)
    chunk_ids = list(dict.fromkeys(entity_chunk_ids + claim_chunk_ids + relationship_chunk_ids))
    citations = resolve_chunk_citations(graph_store, graph_name, chunk_ids)

    chunk_category: dict[str, int] = {}
    for category, category_chunk_ids in enumerate((entity_chunk_ids, claim_chunk_ids, relationship_chunk_ids)):
        for chunk_id in category_chunk_ids:
            chunk_category.setdefault(chunk_id, category)
    citations.sort(key=lambda citation: chunk_category.get(citation.chunk_id, 3))
    return _dedupe_citations(citations)


def _citation_metadata(row: dict) -> dict:
    metadata = {**_clean_metadata(row.get("document_metadata")), **_clean_metadata(row.get("chunk_metadata"))}
    for key in ("document_id", "chunk_id", "document_name", "page_start", "page_end"):
        if (value := row.get(key)) is not None:
            metadata.setdefault(key, value)
    return metadata


def _clean_metadata(value) -> dict:
    if not isinstance(value, dict):
        return {}
    return {
        str(key): item for key, item in value.items() if key not in _INTERNAL_METADATA_KEYS and item is not None
    }


def _dedupe_citations(citations: list[Citation]) -> list[Citation]:
    seen: set[tuple[str, str, int | None, int | None]] = set()
    result: list[Citation] = []
    for citation in citations:
        key = (citation.document_id, citation.chunk_id, citation.page_start, citation.page_end)
        if key not in seen:
            seen.add(key)
            result.append(citation)
    return result


def format_citation_metadata(citations: list[Citation], metadata_keys: list[str] | None = None) -> list[str]:
    """Render ``chunk_id: {metadata}`` lines for citation-aware prompting."""
    lines: list[str] = []
    key_filter = set(metadata_keys or [])
    for citation in citations:
        metadata = dict(citation.metadata or {})
        if key_filter:
            metadata = {key: value for key, value in metadata.items() if key in key_filter}
        if metadata:
            lines.append(f"{citation.chunk_id}: {json.dumps(metadata, ensure_ascii=True, sort_keys=True, default=str)}")
    return lines
