"""Validation, lock-closure, provenance, and row builders for CypherGraphWriter."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from recon_graphrag.graphdb._provenance import (
    build_uid as _build_uid, contribution_entries, encode_contributions, raw_descriptions,
)
from recon_graphrag.models.graph import DocumentRecord, GraphDocument
from recon_graphrag.models.text import (
    entity_embedding_fingerprint, entity_summary_fingerprint, text_fingerprint,
)

_SDK_OWNED_KEYS = frozenset({
    "id", "graph_name", "created", "updated", "embedding",
    "description_summary_status", "description_input_fingerprint",
    "description_summary_updated", "description_summary_error",
    "description_summary_fallback", "description_sources", "strength_sources",
    "__recon_write_lock", "embedding_input_fingerprint",
    "embedding_content_fingerprint", "embedding_model_fingerprint", "uid",
})
_DOCUMENT_METADATA_RESERVED = _DOCUMENT_RESERVED = _SDK_OWNED_KEYS | {"text_hash"}
_CHUNK_METADATA_RESERVED = _CHUNK_RESERVED = _SDK_OWNED_KEYS | {"text", "index"}
_ENTITY_PROPERTIES_RESERVED = _ENTITY_RESERVED = _SDK_OWNED_KEYS | {"type", "descriptions", "observation_count"}
_RELATIONSHIP_PROPERTIES_RESERVED = _REL_RESERVED = _SDK_OWNED_KEYS | {"descriptions"}
_SUMMARY_RESET_FIELDS = (
    "description_summary_status", "description_summary_error",
    "description_summary_updated", "description_summary_fallback",
    "description_input_fingerprint",
)


@dataclass
class _DocumentState:
    """Stored records belonging to one document before a write starts."""

    chunk_ids: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    relationships: list[dict] = field(default_factory=list)
    entities: dict[str, dict] = field(default_factory=dict)


@dataclass(frozen=True)
class _EntityLock:
    """Locked entity identities for one transaction."""

    graph_name: str
    token: str
    ids: tuple[str, ...]


class _LockClosureConflict(Exception):
    """Post-lock state names an entity outside this attempt's lock set."""


def summary_reset_clause(alias: str) -> str:
    """Build Cypher assignments clearing summary fields when descriptions change."""
    return ",\n".join(
        f"{alias}.{f} = CASE WHEN row.descriptions_changed THEN NULL ELSE {alias}.{f} END"
        for f in _SUMMARY_RESET_FIELDS
    )


def incoming_entity_ids(graph_document: GraphDocument) -> set[str]:
    """Collect non-empty entity IDs referenced anywhere in graph_document."""
    ids = {eid for r in graph_document.relationships for eid in (r.source_id, r.target_id)}
    ids.update(link.entity_id for link in graph_document.evidence_links)
    for claim in graph_document.claims:
        ids.add(claim.entity_id)
        if claim.object_entity_id:
            ids.add(claim.object_entity_id)
    ids.update(entity.id for entity in graph_document.entities)
    return {eid for eid in ids if isinstance(eid, str) and eid}


def read_locked_entity_ids(result: list[dict[str, Any]], requested: int) -> set[str]:
    """Verify and return locked entity IDs reported by the lock query."""
    if not result or "locked" not in (result[0] or {}):
        raise _LockClosureConflict("Graph store did not report entity lock result; retry the write.")
    if (result[0] or {}).get("requested") != requested:
        raise _LockClosureConflict("Graph store reported a mismatched entity lock count; retry the write.")
    return {eid for eid in (result[0].get("locked") or []) if isinstance(eid, str)}


def assert_entity_lock_closure(
    graph_document: GraphDocument, state: _DocumentState, entity_lock: _EntityLock
) -> None:
    """Reject a post-lock state referencing an entity outside entity_lock."""
    required = incoming_entity_ids(graph_document) | set(state.entities)
    required.update(r["entity_id"] for r in state.evidence if isinstance(r.get("entity_id"), str) and r.get("entity_id"))
    required.update(
        eid for r in state.claims for eid in (r.get("entity_id"), r.get("object_entity_id"))
        if isinstance(eid, str) and eid
    )
    required.update(
        eid for r in state.relationships for eid in (r.get("source_id"), r.get("target_id"))
        if isinstance(eid, str) and eid
    )
    if missing := sorted(required - set(entity_lock.ids)):
        raise _LockClosureConflict(
            f"Entity lock closure conflict in graph {entity_lock.graph_name!r}: "
            f"entit(ies) {', '.join(missing)} were not locked before the authoritative read; retry the write."
        )


def raise_missing_entity_reference(graph_document: GraphDocument, entity_ids: set[str]) -> None:
    """Raise ValueError naming unresolved entity references."""
    raise ValueError(
        f"GraphDocument {graph_document.document.id!r} references missing entity(ies) "
        f"{', '.join(sorted(entity_ids))}; include referenced records in the document or write them first."
    )


def reject_reserved_keys(graph_document: GraphDocument) -> None:
    """Fail before querying when free-form metadata/properties collide with SDK keys."""
    sources = (
        ("DocumentRecord.metadata", _DOCUMENT_RESERVED, [graph_document.document.metadata]),
        ("ChunkRecord.metadata", _CHUNK_RESERVED, [c.metadata for c in graph_document.chunks]),
        ("EntityRecord.properties", _ENTITY_RESERVED, [e.properties for e in graph_document.entities]),
        ("RelationshipRecord.properties", _REL_RESERVED, [r.properties for r in graph_document.relationships]),
    )
    for field_path, reserved, maps in sources:
        if offending := sorted({k for m in maps for k in m if k in reserved}):
            raise ValueError(
                f"{field_path} contains reserved persistence field(s) {', '.join(offending)}; "
                "these graph properties are owned by the SDK. Supply document identity via metadata['document_id'], "
                "and rename application identifiers to a nonreserved name such as 'external_id' or 'employee_id', then resubmit."
            )


def _require_document_graph(kind: str, record_id: str, graph_name: str, document: DocumentRecord) -> None:
    if graph_name != document.graph_name:
        raise ValueError(
            f"{kind} {record_id!r} targets graph {graph_name!r}, but Document {document.id!r} "
            f"targets graph {document.graph_name!r}."
        )


def validate_document_scope(graph_document: GraphDocument) -> None:
    """Fail before querying when any child record leaves the document scope."""
    doc = graph_document.document
    chunk_ids = {chunk.id for chunk in graph_document.chunks}
    for chunk in graph_document.chunks:
        _require_document_graph("ChunkRecord", chunk.id, chunk.graph_name, doc)
        if chunk.document_id != doc.id:
            raise ValueError(f"ChunkRecord {chunk.id!r} belongs to Document {chunk.document_id!r}, expected {doc.id!r}.")
    for entity in graph_document.entities:
        _require_document_graph("EntityRecord", entity.id, entity.graph_name, doc)
        for obs in entity.description_observations:
            if (
                not isinstance(obs.description, str) or obs.entity_id != entity.id
                or obs.source.document_id != doc.id or obs.source.chunk_id not in chunk_ids
            ):
                raise ValueError("Entity description observation leaves the submitted document scope")
    for rel in graph_document.relationships:
        _require_document_graph("RelationshipRecord", rel.id, rel.graph_name, doc)
    for link in graph_document.evidence_links:
        _require_document_graph("EvidenceLink", f"{link.chunk_id}->{link.entity_id}", link.graph_name, doc)
    for claim in graph_document.claims:
        _require_document_graph("ClaimRecord", claim.id, claim.graph_name, doc)
        if claim.source.document_id != doc.id:
            raise ValueError(f"ClaimRecord {claim.id!r} cites Document {claim.source.document_id!r}, expected {doc.id!r}.")


def require_relationship_id(
    value: object,
    *,
    graph_name: str,
    source_id: object,
    rel_type: object,
    target_id: object,
    origin: str,
) -> None:
    """Reject missing or whitespace-only relationship IDs."""
    if isinstance(value, str) and value.strip():
        return
    raise ValueError(
        f"Relationship ({source_id})-[{rel_type}]->({target_id}) in graph {graph_name!r} "
        f"has an unusable id from a {origin}: {value!r}. "
        "Reconciling a document replacement needs a nonempty string relationship id."
    )


def validate_incoming_relationship_ids(graph_document: GraphDocument) -> None:
    """Reject missing or whitespace-only relationship IDs before querying."""
    graph_name = graph_document.document.graph_name
    for rel in graph_document.relationships:
        require_relationship_id(
            rel.id,
            graph_name=graph_name,
            source_id=rel.source_id,
            rel_type=rel.type,
            target_id=rel.target_id,
            origin="submitted relationship",
        )


def validate_stored_relationship_ids(graph_name: str, state: _DocumentState) -> None:
    """Fail before mutation when an affected stored edge has no usable ID."""
    for row in state.relationships:
        require_relationship_id(
            row.get("id"),
            graph_name=graph_name,
            source_id=row.get("source_id"),
            rel_type=row.get("type"),
            target_id=row.get("target_id"),
            origin="stored relationship",
        )


def reject_duplicate_relationship_identities(
    graph_document: GraphDocument, state: _DocumentState, targets: list[dict[str, Any]],
) -> None:
    """Fail rather than collapse two stored edges for one logical key."""
    graph_name = graph_document.document.graph_name
    owned = Counter(_relationship_key(row) for row in state.relationships)
    keyed = Counter(_relationship_key(row) for row in targets if row.get("rel_graph_name") == graph_name)
    counts = {key: max(owned.get(key, 0), keyed.get(key, 0)) for key in dict.fromkeys([*owned, *keyed])}
    keys = list(dict.fromkeys([*counts] + [_relationship_key(rel) for rel in graph_document.relationships]))
    if not (ambiguous := [key for key in keys if counts.get(key, 0) > 1]):
        return
    shown = ", ".join(f"({key[0]})-[{key[2]}]->({key[1]}) ({counts[key]} edges)" for key in ambiguous[:5])
    more = f" and {len(ambiguous) - 5} more" if len(ambiguous) > 5 else ""
    raise ValueError(
        f"Relationship identity is ambiguous in graph {graph_name!r}: {shown}{more}. "
        "The writer does not merge duplicate relationships. Rebuild or deduplicate the affected relationships, then retry."
    )


def reject_relationship_id_collisions(graph_document: GraphDocument, id_rows: list[dict[str, Any]]) -> None:
    """Fail when one ID identifies more than one logical edge in scope."""
    graph_name = graph_document.document.graph_name
    counts_by_id = Counter(row["id"] for row in id_rows)
    keys_by_id: dict[str, set[tuple[str, str, str]]] = {}
    for row in id_rows:
        keys_by_id.setdefault(row["id"], set()).add(_relationship_key(row))
    incoming: dict[str, set[tuple[str, str, str]]] = {}
    for rel in graph_document.relationships:
        incoming.setdefault(rel.id, set()).add(_relationship_key(rel))
    clashes = [
        rel.id for rel in graph_document.relationships
        if any(key != _relationship_key(rel) for key in keys_by_id.get(rel.id, ()))
        or len(incoming.get(rel.id, ())) > 1
    ]
    clashes.extend(rel_id for rel_id, count in counts_by_id.items() if count > 1)
    if not clashes:
        return
    shown_ids = ", ".join(repr(rel_id) for rel_id in dict.fromkeys(clashes))
    raise ValueError(
        f"Relationship id is ambiguous in graph {graph_name!r}: {shown_ids} already identifies more than one stored relationship. "
        "The writer does not reassign relationship ids. Repair or reimport the affected relationships, then retry."
    )


def reject_ambiguous_entity_identities(graph_name: str, entity_ids: list[str], rows: list[dict[str, Any]]) -> None:
    """Fail rather than merge when one identity has several stored nodes."""
    counts = Counter(row["id"] for row in rows)
    if not (ambiguous := [eid for eid in entity_ids if counts.get(eid, 0) > 1]):
        return
    shown = ", ".join(f"'{eid}' ({counts[eid]} nodes)" for eid in ambiguous[:5])
    more = f" and {len(ambiguous) - 5} more" if len(ambiguous) > 5 else ""
    raise ValueError(
        f"Entity identity is ambiguous in graph '{graph_name}': {shown}{more}. "
        "The writer does not merge duplicate entity nodes. Rebuild or deduplicate the affected entities, then retry."
    )


def validate_incoming_claim_ids(graph_document: GraphDocument) -> None:
    """Reject conflicting claim assertions sharing an ID before database access."""
    seen: dict[str, tuple] = {}
    for c in graph_document.claims:
        key = (
            c.graph_name, c.source.document_id, c.source.chunk_id,
            c.entity_id, c.object_entity_id, c.claim_type, c.description, c.start_date, c.end_date,
        )
        if c.id in seen and seen[c.id] != key:
            raise ValueError("Claim ID represents an incompatible assertion")
        seen[c.id] = key


def validate_references(
    graph_document: GraphDocument,
    state: _DocumentState,
    existing_entity_ids_fn: Callable[[str, list[str]], set[str]],
) -> None:
    """Fail before writing when any chunk or entity reference cannot resolve."""
    chunk_ids = {chunk.id for chunk in graph_document.chunks}
    entity_ids = {entity.id for entity in graph_document.entities} | set(state.entities)
    chunk_refs = [link.chunk_id for link in graph_document.evidence_links] + [c.source.chunk_id for c in graph_document.claims]
    entity_refs = (
        [link.entity_id for link in graph_document.evidence_links]
        + [c.entity_id for c in graph_document.claims]
        + [c.object_entity_id for c in graph_document.claims if c.object_entity_id]
        + [eid for rel in graph_document.relationships for eid in (rel.source_id, rel.target_id)]
    )
    missing_chunks = {ref for ref in chunk_refs if ref and ref not in chunk_ids}
    missing_entities = {ref for ref in entity_refs if ref and ref not in entity_ids}
    if missing_entities:
        missing_entities -= existing_entity_ids_fn(graph_document.document.graph_name, sorted(missing_entities))
    if not missing_chunks and not missing_entities:
        return
    parts = ([f"chunk(s) {', '.join(sorted(missing_chunks))}"] if missing_chunks else []) + (
        [f"entity(ies) {', '.join(sorted(missing_entities))}"] if missing_entities else []
    )
    raise ValueError(
        f"GraphDocument {graph_document.document.id!r} references missing {' and '.join(parts)}; "
        "include referenced records in the document or write them first."
    )


def _description_entries(value: Any) -> list[list[str]]:
    entries = contribution_entries(value)
    if any(not isinstance(text, str) or not text.strip() for _, text in entries):
        raise ValueError("Invalid description provenance; re-ingest the affected documents.")
    return entries


def _accessible_entries(
    stored_sources: Any, stored_descriptions: list[str], document_id: str, record_id: str,
) -> list[list[str]]:
    entries = _description_entries(stored_sources)
    if set(stored_descriptions) <= {text for _, text in entries}:
        return entries
    raise ValueError(
        f"Cannot replace record {record_id!r}: its stored descriptions predate per-document provenance "
        f"for document {document_id!r}. Rebuild the affected documents (re-ingest them) before replacing one."
    )


def _merge_contributions(
    entries: list[list[str]], document_id: str, new_descriptions: list[str],
) -> tuple[list[list[str]], list[str]]:
    merged = [entry for entry in entries if entry[0] != document_id]
    merged.extend([document_id, text] for text in new_descriptions if str(text).strip())
    descriptions = list(dict.fromkeys(text for _, text in merged))
    return merged, descriptions


def _surviving_chunk_ids(existing: list[str], owned: list[str], new_ids: list[str]) -> list[str]:
    owned_set = set(owned)
    return list(dict.fromkeys([cid for cid in existing if cid not in owned_set] + list(new_ids)))


def _replace_strength(stored: dict, document_id: str, strength: Any) -> tuple[list[list[Any]], float | None]:
    entries = contribution_entries(stored.get("strength_sources"))
    if stored.get("strength") is not None and not entries:
        raise ValueError(f"Cannot replace record {stored.get('id')!r}: strength ownership is unknown; re-ingest affected documents.")
    try:
        entries = [[owner, float(val)] for owner, val in entries if owner != document_id]
        if strength is not None:
            entries.append([document_id, float(strength)])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid strength provenance; re-ingest the affected documents.") from exc
    return entries, max((val for _, val in entries), default=None)


def _relationship_key(rel: Any) -> tuple[str, str, str]:
    if isinstance(rel, dict):
        return (str(rel.get("source_id") or ""), str(rel.get("target_id") or ""), str(rel.get("type") or ""))
    return (str(rel.source_id), str(rel.target_id), str(rel.type))


def _confirmed(result: Any, submitted: int) -> int:
    if result and isinstance(result[0], dict) and "written" in result[0]:
        return int(result[0]["written"])
    return submitted


def _rebuilt_description_text(stored: dict[str, Any], descriptions: list[str], changed: bool) -> Any:
    if stored.get("description_summary_status") is not None and not changed:
        return stored.get("description")
    return "\n".join(descriptions)


def group_by_type(records: list) -> dict[str, list]:
    """Group entity or relationship records by type attribute."""
    grouped: dict[str, list] = defaultdict(list)
    for record in records:
        grouped[record.type].append(record)
    return dict(grouped)


def group_entity_rows_by_type(entities: list, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group entity upsert rows under each label declared in EntityRecord."""
    grouped = group_by_type(entities)
    types_by_id: dict[str, list[str]] = {}
    for entity_type, group in grouped.items():
        for entity in group:
            types = types_by_id.setdefault(entity.id, [])
            if entity_type not in types:
                types.append(entity_type)
    rows_by_type: dict[str, list[dict[str, Any]]] = {etype: [] for etype in grouped}
    for row in rows:
        for entity_type in types_by_id.get(row["id"], ()):
            rows_by_type[entity_type].append(row)
    return rows_by_type


def adopt_key_relationships(graph_name: str, state: _DocumentState, targets: list[dict[str, Any]]) -> None:
    """Append graph-scoped target edges to state without duplicating rows."""
    row_id = lambda r: (r.get("id"), r.get("source_id"), r.get("target_id"), r.get("type"))
    seen = {row_id(row) for row in state.relationships}
    for row in targets:
        if row.get("rel_graph_name") != graph_name:
            continue
        ident = row_id(row)
        if ident not in seen:
            seen.add(ident)
            state.relationships.append(row)


def collect_reference_entity_ids(graph_document: GraphDocument, state: _DocumentState) -> list[str]:
    """Return ordered unique referenced entity IDs absent from state.entities."""
    return [
        eid for eid in dict.fromkeys(
            [rel.source_id for rel in graph_document.relationships]
            + [rel.target_id for rel in graph_document.relationships]
            + [link.entity_id for link in graph_document.evidence_links]
            + [claim.entity_id for claim in graph_document.claims]
            + [claim.object_entity_id for claim in graph_document.claims if claim.object_entity_id]
        )
        if isinstance(eid, str) and eid not in state.entities
    ]


def collect_state_entity_ids(graph_document: GraphDocument, state: _DocumentState) -> list[str]:
    """Return ordered unique entity IDs referenced by incoming entities or prior state."""
    return [
        eid for eid in dict.fromkeys(
            [e.id for e in graph_document.entities]
            + [r.get("entity_id") for r in state.evidence if r.get("entity_id")]
            + [r.get("entity_id") for r in state.claims if r.get("entity_id")]
            + [r.get("source_id") for r in state.relationships]
            + [r.get("target_id") for r in state.relationships]
        )
        if isinstance(eid, str)
    ]


def orphan_cleanup_candidates(
    state: _DocumentState, entity_rows: list[dict[str, Any]], rebuild_entities: list[dict[str, Any]],
) -> list[str]:
    """Return previously referenced entity IDs absent from the current write."""
    remaining = {row["id"] for row in entity_rows}
    candidates = list(dict.fromkeys(
        [row["id"] for row in entity_rows] + [row["id"] for row in rebuild_entities]
        + [r["entity_id"] for r in state.evidence if r.get("entity_id")]
        + [r["entity_id"] for r in state.claims if r.get("entity_id")]
        + [r["object_entity_id"] for r in state.claims if r.get("object_entity_id")]
        + [r["source_id"] for r in state.relationships]
        + [r["target_id"] for r in state.relationships]
    ))
    return [eid for eid in candidates if eid and eid not in remaining]


def build_document_rows(documents: list) -> list[dict[str, Any]]:
    return [{"id": d.id, "text_hash": d.text_hash, "graph_name": d.graph_name, "uid": _build_uid(d.graph_name, d.id), "metadata": d.metadata} for d in documents]


def build_chunk_rows(chunks: list) -> list[dict[str, Any]]:
    return [
        {
            "id": c.id, "document_id": c.document_id, "text": c.text, "index": c.index,
            "graph_name": c.graph_name, "uid": _build_uid(c.graph_name, c.id),
            "metadata": c.metadata, "embedding_input_fingerprint": text_fingerprint(c.text),
        }
        for c in chunks
    ]


def build_evidence_link_rows(links: list) -> list[dict[str, Any]]:
    return [{"chunk_id": l.chunk_id, "entity_id": l.entity_id, "graph_name": l.graph_name} for l in links]


def build_claim_rows(claims: list) -> list[dict[str, Any]]:
    return [
        {
            "id": c.id, "uid": _build_uid(c.graph_name, c.id), "entity_id": c.entity_id,
            "chunk_id": c.source.chunk_id, "claim_type": c.claim_type, "description": c.description,
            "status": c.status, "start_date": c.start_date, "end_date": c.end_date,
            "object_entity_id": c.object_entity_id, "source_text": c.source_text,
            "text_unit_id": c.text_unit_id, "graph_name": c.graph_name,
        }
        for c in claims
    ]


def build_entity_rows(graph_document: GraphDocument, state: _DocumentState) -> list[dict[str, Any]]:
    """Build entity upsert rows with recomputed per-document descriptions."""
    document_id = graph_document.document.id
    rows: list[dict[str, Any]] = []
    for entity in graph_document.entities:
        props = dict(entity.properties)
        desc = str(props.pop("description", "") or "")
        obs = list(dict.fromkeys(o.description.strip() for o in entity.description_observations if o.description and o.description.strip()))
        incoming = obs or ([desc] if desc else [])
        stored = state.entities.get(entity.id) or {}
        entries = _accessible_entries(stored.get("description_sources"), raw_descriptions(stored), document_id, entity.id)
        merged_entries, descriptions = _merge_contributions(entries, document_id, incoming)
        name = props.get("name") or props.get("title") or entity.human_readable_id or entity.id
        changed = entity_summary_fingerprint({**stored, "entity_id": entity.id}) != entity_summary_fingerprint({
            "entity_id": entity.id, "name": name, "type": entity.type,
            "descriptions": descriptions, "props": {**(stored.get("props") or {}), **props},
        })
        keep_desc = stored.get("description_summary_status") is not None and not changed
        desc_text = None if keep_desc else "\n".join(descriptions)
        final_desc = (stored.get("description") or "") if desc_text is None else desc_text
        rows.append({
            "id": entity.id, "type": entity.type, "graph_name": entity.graph_name,
            "uid": _build_uid(entity.graph_name, entity.id),
            "canonical_key": entity.canonical_key, "human_readable_id": entity.human_readable_id,
            "description_sources": encode_contributions(merged_entries),
            "descriptions": descriptions, "description_text": desc_text, "descriptions_changed": changed,
            "embedding_input_fingerprint": entity_embedding_fingerprint(
                labels=[entity.type, "__Entity__"], name=name, description=final_desc, entity_type=entity.type,
            ),
            "properties": props,
        })
    return rows


def build_relationship_rows(graph_document: GraphDocument, state: _DocumentState) -> list[dict[str, Any]]:
    """Build relationship upsert rows with recomputed chunk and description state."""
    document_id = graph_document.document.id
    stored_by_key = {_relationship_key(row): row for row in state.relationships}
    rows: list[dict[str, Any]] = []
    for rel in graph_document.relationships:
        props = dict(rel.properties)
        new_chunk_ids = list(dict.fromkeys(props.pop("source_chunk_ids", []) or []))
        for k in ("observation_count", "weight"):
            props.pop(k, None)
        strength = rel.strength if rel.strength is not None else props.get("strength")
        props.pop("strength", None)
        description = str(props.get("description") or "")
        stored = stored_by_key.get(_relationship_key(rel)) or {}
        stored_descs = raw_descriptions(stored)
        entries = _accessible_entries(stored.get("description_sources"), stored_descs, document_id, rel.id)
        merged_entries, descriptions = _merge_contributions(entries, document_id, [description])
        chunk_ids = _surviving_chunk_ids([str(c) for c in (stored.get("source_chunk_ids") or [])], state.chunk_ids, new_chunk_ids)
        strength_entries, strength_value = _replace_strength(stored, document_id, strength)
        obs_count = max(len(chunk_ids), rel.observation_count, 1)
        changed = descriptions != stored_descs
        rows.append({
            "id": stored.get("id") or rel.id, "type": rel.type,
            "source_id": rel.source_id, "target_id": rel.target_id, "graph_name": rel.graph_name,
            "source_chunk_ids": chunk_ids, "observation_count": obs_count, "weight": float(obs_count),
            "strength": strength_value, "strength_sources": encode_contributions(strength_entries),
            "description_sources": encode_contributions(merged_entries), "descriptions": descriptions,
            "description_text": _rebuilt_description_text(stored, descriptions, changed),
            "keep_description": stored.get("description_summary_status") is not None and not changed,
            "descriptions_changed": changed, "properties": props,
        })
    return rows


def build_rebuild_relationship_rows(
    graph_document: GraphDocument, state: _DocumentState, retained_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build rebuild rows for relationships omitted by the document replacement."""
    document_id = graph_document.document.id
    retained_keys = {_relationship_key(row) for row in retained_rows}
    rows: list[dict[str, Any]] = []
    for stored in state.relationships:
        if _relationship_key(stored) in retained_keys:
            continue
        stored_descs = raw_descriptions(stored)
        entries, descriptions = _merge_contributions(
            _accessible_entries(stored.get("description_sources"), stored_descs, document_id, stored["id"]), document_id, [],
        )
        chunk_ids = _surviving_chunk_ids([str(c) for c in (stored.get("source_chunk_ids") or [])], state.chunk_ids, [])
        changed = descriptions != stored_descs
        strength_entries, strength_value = _replace_strength(stored, document_id, None)
        if (
            not changed and chunk_ids == (stored.get("source_chunk_ids") or [])
            and encode_contributions(entries) == stored.get("description_sources")
            and encode_contributions(strength_entries) == stored.get("strength_sources")
        ):
            continue
        rows.append({
            "id": stored.get("id"), "graph_name": graph_document.document.graph_name,
            "source_chunk_ids": chunk_ids, "observation_count": len(chunk_ids), "weight": float(len(chunk_ids)),
            "strength": strength_value, "strength_sources": encode_contributions(strength_entries),
            "description_sources": encode_contributions(entries), "descriptions": descriptions,
            "description_text": _rebuilt_description_text(stored, descriptions, changed), "descriptions_changed": changed,
        })
    return rows


def build_rebuild_entity_rows(
    graph_document: GraphDocument, state: _DocumentState, retained_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build rebuild rows for entities omitted by the document replacement."""
    document_id = graph_document.document.id
    retained_ids = {row["id"] for row in retained_rows}
    rows: list[dict[str, Any]] = []
    for stored in state.entities.values():
        if stored["id"] in retained_ids:
            continue
        stored_descs = raw_descriptions(stored)
        entries, descriptions = _merge_contributions(
            _accessible_entries(stored.get("description_sources"), stored_descs, document_id, stored["id"]), document_id, [],
        )
        changed = descriptions != stored_descs
        if not changed and encode_contributions(entries) == stored.get("description_sources"):
            continue
        desc_text = _rebuilt_description_text(stored, descriptions, changed)
        rows.append({
            "id": stored["id"], "description_sources": encode_contributions(entries),
            "descriptions": descriptions, "description_text": desc_text, "descriptions_changed": changed,
            "embedding_input_fingerprint": entity_embedding_fingerprint(
                labels=stored.get("labels"), name=stored.get("name") or stored["id"],
                description=desc_text, entity_type=stored.get("type"),
            ),
        })
    return rows
