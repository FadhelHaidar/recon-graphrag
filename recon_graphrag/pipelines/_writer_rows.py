"""Pure state containers, provenance helpers, and Cypher row builders for CypherGraphWriter."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from recon_graphrag.description_text import entity_summary_fingerprint
from recon_graphrag.entity_text import entity_embedding_fingerprint, text_fingerprint
from recon_graphrag.extraction.types import GraphDocument
from recon_graphrag.graphdb._provenance import (
    build_uid as _build_uid,
)
from recon_graphrag.graphdb._provenance import (
    contribution_entries,
    encode_contributions,
    raw_descriptions,
)

_SUMMARY_RESET_FIELDS = (
    "description_summary_status",
    "description_summary_error",
    "description_summary_updated",
    "description_summary_fallback",
    "description_input_fingerprint",
)


@dataclass
class _DocumentState:
    """Stored records that belong to one document before a write starts."""

    chunk_ids: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    relationships: list[dict] = field(default_factory=list)
    entities: dict[str, dict] = field(default_factory=dict)


@dataclass(frozen=True)
class _EntityLock:
    """Set of locked entity identities for one transaction."""

    graph_name: str
    token: str
    ids: tuple[str, ...]


class _LockClosureConflict(Exception):
    """Post-lock state names an entity that this write attempt did not lock."""


def summary_reset_clause(alias: str) -> str:
    """Build Cypher assignments that clear summary fields when descriptions change."""
    return ",\n".join(
        f"{alias}.{field_name} = CASE WHEN row.descriptions_changed THEN NULL "
        f"ELSE {alias}.{field_name} END"
        for field_name in _SUMMARY_RESET_FIELDS
    )


def _description_entries(value: Any) -> list[list[str]]:
    """Decode property-compatible description provenance and reject invalid text."""
    entries = contribution_entries(value)
    if any(not isinstance(text, str) or not text.strip() for _, text in entries):
        raise ValueError(
            "Invalid description provenance; re-ingest the affected documents."
        )
    return entries


def _merge_contributions(
    entries: list[list[str]],
    document_id: str,
    new_descriptions: list[str],
) -> tuple[list[list[str]], list[str]]:
    """Replace one document's description contribution and rebuild the union."""
    merged = [entry for entry in entries if entry[0] != document_id]
    merged.extend(
        [document_id, text] for text in new_descriptions if str(text).strip()
    )
    descriptions: list[str] = []
    for _, text in merged:
        if text not in descriptions:
            descriptions.append(text)
    return merged, descriptions


def _surviving_chunk_ids(
    existing: list[str], owned_chunk_ids: list[str], new_chunk_ids: list[str]
) -> list[str]:
    """Drop this document's previous chunk IDs and append its current ones."""
    owned = set(owned_chunk_ids)
    surviving = [chunk_id for chunk_id in existing if chunk_id not in owned]
    surviving.extend(new_chunk_ids)
    return list(dict.fromkeys(surviving))


def _joined(descriptions: list[str]) -> str:
    return "\n".join(descriptions)


def _accessible_entries(
    stored_sources: Any,
    stored_descriptions: list[str],
    new_descriptions: list[str],
    document_id: str,
    record_id: str,
) -> list[list[str]]:
    """Reject unknown legacy ownership even when replacement text matches."""
    del new_descriptions
    entries = _description_entries(stored_sources)
    if set(stored_descriptions) <= {text for _, text in entries}:
        return entries
    raise ValueError(
        f"Cannot replace record {record_id!r}: its stored descriptions predate "
        "per-document provenance, so the text contributed by document "
        f"{document_id!r} cannot be identified. Rebuild the affected "
        "documents with the current SDK (re-ingest them) before replacing one "
        "of them."
    )


def _replace_strength(
    stored: dict, document_id: str, strength: Any
) -> tuple[list[list[Any]], float | None]:
    entries = contribution_entries(stored.get("strength_sources"))
    if stored.get("strength") is not None and not entries:
        raise ValueError(
            f"Cannot replace record {stored.get('id')!r}: strength ownership is unknown; "
            "re-ingest the affected documents before replacement."
        )
    try:
        entries = [[owner, float(value)] for owner, value in entries]
        entries = [entry for entry in entries if entry[0] != document_id]
        if strength is not None:
            entries.append([document_id, float(strength)])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Invalid strength provenance; re-ingest the affected documents."
        ) from exc
    return entries, max((value for _, value in entries), default=None)


def _relationship_key(rel: Any) -> tuple[str, str, str]:
    """Return edge identity as (source_id, target_id, type)."""
    if isinstance(rel, dict):
        return (
            str(rel.get("source_id") or ""),
            str(rel.get("target_id") or ""),
            str(rel.get("type") or ""),
        )
    return (str(rel.source_id), str(rel.target_id), str(rel.type))


def _relationship_row_identity(row: dict[str, Any]) -> tuple:
    """Return identity tuple for one stored edge row."""
    return (
        row.get("id"),
        row.get("source_id"),
        row.get("target_id"),
        row.get("type"),
    )


def _confirmed(result: Any, submitted: int) -> int:
    """Return confirmed write count, or submitted count when store reports none."""
    # shortcut: Cypher aggregates return one row on real backends, so an empty
    # result comes from a test double or custom executor.
    if result and isinstance(result[0], dict) and "written" in result[0]:
        return int(result[0]["written"])
    return submitted


def _rebuilt_description_text(
    stored: dict[str, Any], descriptions: list[str], changed: bool
) -> Any:
    if stored.get("description_summary_status") is not None and not changed:
        return stored.get("description")
    return _joined(descriptions)


def group_by_type(records: list) -> dict[str, list]:
    """Group entity or relationship records by their type attribute."""
    grouped: dict[str, list] = defaultdict(list)
    for record in records:
        grouped[record.type].append(record)
    return dict(grouped)


def group_entity_rows_by_type(
    entities: list, rows: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Group assembled entity rows under each label declared in EntityRecord."""
    grouped = group_by_type(entities)
    types_by_id: dict[str, list[str]] = {}
    for entity_type, group in grouped.items():
        for entity in group:
            types = types_by_id.setdefault(entity.id, [])
            if entity_type not in types:
                types.append(entity_type)
    rows_by_type: dict[str, list[dict[str, Any]]] = {
        entity_type: [] for entity_type in grouped
    }
    for row in rows:
        for entity_type in types_by_id.get(row["id"], ()):
            rows_by_type[entity_type].append(row)
    return rows_by_type


def adopt_key_relationships(
    graph_name: str, state: _DocumentState, targets: list[dict[str, Any]]
) -> None:
    """Append graph-scoped target relationships to state without duplicating rows."""
    seen = {_relationship_row_identity(row) for row in state.relationships}
    for row in targets:
        if row.get("rel_graph_name") != graph_name:
            continue
        identity = _relationship_row_identity(row)
        if identity in seen:
            continue
        seen.add(identity)
        state.relationships.append(row)


def collect_state_entity_ids(
    graph_document: GraphDocument, state: _DocumentState
) -> list[str]:
    """Return ordered unique entity IDs referenced by incoming entities or prior state."""
    return [
        entity_id
        for entity_id in dict.fromkeys(
            [entity.id for entity in graph_document.entities]
            + [row.get("entity_id") for row in state.evidence if row.get("entity_id")]
            + [row.get("entity_id") for row in state.claims if row.get("entity_id")]
            + [row.get("source_id") for row in state.relationships]
            + [row.get("target_id") for row in state.relationships]
        )
        if isinstance(entity_id, str)
    ]


def collect_reference_entity_ids(
    graph_document: GraphDocument, state: _DocumentState
) -> list[str]:
    """Return ordered unique referenced entity IDs absent from state.entities."""
    return [
        entity_id
        for entity_id in dict.fromkeys(
            [rel.source_id for rel in graph_document.relationships]
            + [rel.target_id for rel in graph_document.relationships]
            + [link.entity_id for link in graph_document.evidence_links]
            + [claim.entity_id for claim in graph_document.claims]
            + [claim.object_entity_id for claim in graph_document.claims if claim.object_entity_id]
        )
        if isinstance(entity_id, str) and entity_id not in state.entities
    ]


def orphan_cleanup_candidates(
    state: _DocumentState,
    entity_rows: list[dict[str, Any]],
    rebuild_entities: list[dict[str, Any]],
) -> list[str]:
    """Return previously referenced entity IDs not retained by the current write."""
    remaining_entity_ids = {row["id"] for row in entity_rows}
    candidates = list(
        dict.fromkeys(
            [row["id"] for row in entity_rows]
            + [row["id"] for row in rebuild_entities]
            + [row["entity_id"] for row in state.evidence if row.get("entity_id")]
            + [row["entity_id"] for row in state.claims if row.get("entity_id")]
            + [
                row["object_entity_id"]
                for row in state.claims
                if row.get("object_entity_id")
            ]
            + [row["source_id"] for row in state.relationships]
            + [row["target_id"] for row in state.relationships]
        )
    )
    return [
        entity_id
        for entity_id in candidates
        if entity_id not in remaining_entity_ids and entity_id
    ]


def build_document_rows(documents: list) -> list[dict[str, Any]]:
    """Build Cypher parameter rows for DocumentRecord items."""
    return [
        {
            "id": doc.id,
            "text_hash": doc.text_hash,
            "graph_name": doc.graph_name,
            "uid": _build_uid(doc.graph_name, doc.id),
            "metadata": doc.metadata,
        }
        for doc in documents
    ]


def build_chunk_rows(chunks: list) -> list[dict[str, Any]]:
    """Build Cypher parameter rows for ChunkRecord items."""
    return [
        {
            "id": chunk.id,
            "document_id": chunk.document_id,
            "text": chunk.text,
            "index": chunk.index,
            "graph_name": chunk.graph_name,
            "uid": _build_uid(chunk.graph_name, chunk.id),
            "metadata": chunk.metadata,
            "embedding_input_fingerprint": text_fingerprint(chunk.text),
        }
        for chunk in chunks
    ]


def build_evidence_link_rows(links: list) -> list[dict[str, Any]]:
    """Build Cypher parameter rows for EvidenceLink items."""
    return [
        {
            "chunk_id": link.chunk_id,
            "entity_id": link.entity_id,
            "graph_name": link.graph_name,
        }
        for link in links
    ]


def build_claim_rows(claims: list) -> list[dict[str, Any]]:
    """Build Cypher parameter rows for ClaimRecord items."""
    return [
        {
            "id": claim.id,
            "uid": _build_uid(claim.graph_name, claim.id),
            "entity_id": claim.entity_id,
            "chunk_id": claim.source.chunk_id,
            "claim_type": claim.claim_type,
            "description": claim.description,
            "status": claim.status,
            "start_date": claim.start_date,
            "end_date": claim.end_date,
            "object_entity_id": claim.object_entity_id,
            "source_text": claim.source_text,
            "text_unit_id": claim.text_unit_id,
            "graph_name": claim.graph_name,
        }
        for claim in claims
    ]


def build_entity_rows(
    graph_document: GraphDocument, state: _DocumentState
) -> list[dict[str, Any]]:
    """Build entity upsert rows with recomputed per-document descriptions."""
    document_id = graph_document.document.id
    rows: list[dict[str, Any]] = []
    for entity in graph_document.entities:
        properties = dict(entity.properties)
        description = str(properties.pop("description", "") or "")
        observations = list(
            dict.fromkeys(
                observation.description.strip()
                for observation in entity.description_observations
                if observation.description and observation.description.strip()
            )
        )
        incoming_descriptions = observations or ([description] if description else [])
        stored = state.entities.get(entity.id) or {}
        stored_descriptions = raw_descriptions(stored)
        entries = _accessible_entries(
            stored.get("description_sources"),
            stored_descriptions,
            incoming_descriptions,
            document_id,
            entity.id,
        )
        merged_entries, descriptions = _merge_contributions(
            entries, document_id, incoming_descriptions
        )
        name = (
            properties.get("name")
            or properties.get("title")
            or entity.human_readable_id
            or entity.id
        )
        effective_properties = {**(stored.get("props") or {}), **properties}
        previous_inputs = {**stored, "entity_id": entity.id}
        next_inputs = {
            "entity_id": entity.id,
            "name": name,
            "type": entity.type,
            "descriptions": descriptions,
            "props": effective_properties,
        }
        changed = entity_summary_fingerprint(
            previous_inputs
        ) != entity_summary_fingerprint(next_inputs)
        keep_description = (
            stored.get("description_summary_status") is not None and not changed
        )
        description_text = None if keep_description else _joined(descriptions)
        final_description = (
            stored.get("description") or ""
            if description_text is None
            else description_text
        )
        rows.append(
            {
                "id": entity.id,
                "type": entity.type,
                "graph_name": entity.graph_name,
                "uid": _build_uid(entity.graph_name, entity.id),
                "canonical_key": entity.canonical_key,
                "human_readable_id": entity.human_readable_id,
                "description_sources": encode_contributions(merged_entries),
                "descriptions": descriptions,
                "description_text": description_text,
                "descriptions_changed": changed,
                "embedding_input_fingerprint": entity_embedding_fingerprint(
                    labels=[entity.type, "__Entity__"],
                    name=name,
                    description=final_description,
                    entity_type=entity.type,
                ),
                "properties": properties,
            }
        )
    return rows


def build_relationship_rows(
    graph_document: GraphDocument, state: _DocumentState
) -> list[dict[str, Any]]:
    """Build relationship upsert rows with recomputed chunk and description state."""
    document_id = graph_document.document.id
    stored_by_key = {_relationship_key(row): row for row in state.relationships}
    rows: list[dict[str, Any]] = []
    for rel in graph_document.relationships:
        properties = dict(rel.properties)
        new_chunk_ids = list(
            dict.fromkeys(properties.pop("source_chunk_ids", []) or [])
        )
        properties.pop("observation_count", None)
        properties.pop("weight", None)
        strength = rel.strength if rel.strength is not None else properties.get("strength")
        properties.pop("strength", None)
        description = str(properties.get("description") or "")
        stored = stored_by_key.get(_relationship_key(rel)) or {}
        stored_descriptions = raw_descriptions(stored)
        entries = _accessible_entries(
            stored.get("description_sources"),
            stored_descriptions,
            [description],
            document_id,
            rel.id,
        )
        merged_entries, descriptions = _merge_contributions(
            entries, document_id, [description]
        )
        chunk_ids = _surviving_chunk_ids(
            [str(chunk) for chunk in (stored.get("source_chunk_ids") or [])],
            state.chunk_ids,
            new_chunk_ids,
        )
        strength_entries, strength_value = _replace_strength(stored, document_id, strength)
        observation_count = max(len(chunk_ids), rel.observation_count, 1)
        changed = descriptions != stored_descriptions
        keep_description = (
            stored.get("description_summary_status") is not None and not changed
        )
        rows.append(
            {
                # Keep the stored id for an existing logical edge.
                "id": stored.get("id") or rel.id,
                "type": rel.type,
                "source_id": rel.source_id,
                "target_id": rel.target_id,
                "graph_name": rel.graph_name,
                "source_chunk_ids": chunk_ids,
                "observation_count": observation_count,
                "weight": float(observation_count),
                "strength": strength_value,
                "strength_sources": encode_contributions(strength_entries),
                "description_sources": encode_contributions(merged_entries),
                "descriptions": descriptions,
                "description_text": _rebuilt_description_text(stored, descriptions, changed),
                "keep_description": keep_description,
                "descriptions_changed": changed,
                "properties": properties,
            }
        )
    return rows


def build_rebuild_relationship_rows(
    graph_document: GraphDocument,
    state: _DocumentState,
    retained_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build rebuild rows for relationships omitted by the replacement."""
    document_id = graph_document.document.id
    retained_keys = {_relationship_key(row) for row in retained_rows}
    rows: list[dict[str, Any]] = []
    for stored in state.relationships:
        if _relationship_key(stored) in retained_keys:
            continue
        stored_descriptions = raw_descriptions(stored)
        entries, descriptions = _merge_contributions(
            _accessible_entries(
                stored.get("description_sources"),
                stored_descriptions,
                [],
                document_id,
                stored["id"],
            ),
            document_id,
            [],
        )
        chunk_ids = _surviving_chunk_ids(
            [str(chunk) for chunk in (stored.get("source_chunk_ids") or [])],
            state.chunk_ids,
            [],
        )
        changed = descriptions != stored_descriptions
        strength_entries, strength_value = _replace_strength(stored, document_id, None)
        if (
            not changed
            and chunk_ids == (stored.get("source_chunk_ids") or [])
            and encode_contributions(entries) == stored.get("description_sources")
            and encode_contributions(strength_entries) == stored.get("strength_sources")
        ):
            continue
        rows.append(
            {
                "id": stored.get("id"),
                "graph_name": graph_document.document.graph_name,
                "source_chunk_ids": chunk_ids,
                "observation_count": len(chunk_ids),
                "weight": float(len(chunk_ids)),
                "strength": strength_value,
                "strength_sources": encode_contributions(strength_entries),
                "description_sources": encode_contributions(entries),
                "descriptions": descriptions,
                "description_text": _rebuilt_description_text(stored, descriptions, changed),
                "descriptions_changed": changed,
            }
        )
    return rows


def build_rebuild_entity_rows(
    graph_document: GraphDocument,
    state: _DocumentState,
    retained_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build rebuild rows for entities omitted by the replacement."""
    document_id = graph_document.document.id
    retained_ids = {row["id"] for row in retained_rows}
    rows: list[dict[str, Any]] = []
    for stored in state.entities.values():
        if stored["id"] in retained_ids:
            continue
        stored_descriptions = raw_descriptions(stored)
        entries, descriptions = _merge_contributions(
            _accessible_entries(
                stored.get("description_sources"),
                stored_descriptions,
                [],
                document_id,
                stored["id"],
            ),
            document_id,
            [],
        )
        changed = descriptions != stored_descriptions
        if not changed and encode_contributions(entries) == stored.get(
            "description_sources"
        ):
            continue
        description_text = _rebuilt_description_text(stored, descriptions, changed)
        rows.append(
            {
                "id": stored["id"],
                "description_sources": encode_contributions(entries),
                "descriptions": descriptions,
                "description_text": description_text,
                "descriptions_changed": changed,
                "embedding_input_fingerprint": entity_embedding_fingerprint(
                    labels=stored.get("labels"),
                    name=stored.get("name") or stored["id"],
                    description=description_text,
                    entity_type=stored.get("type"),
                ),
            }
        )
    return rows
