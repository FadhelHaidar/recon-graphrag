"""Validation and lock-closure boundary checks for CypherGraphWriter."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from recon_graphrag.extraction.types import DocumentRecord, GraphDocument
from recon_graphrag.pipelines._writer_rows import (
    _DocumentState,
    _EntityLock,
    _LockClosureConflict,
    _relationship_key,
)

# Properties the writer's own Cypher sets. A free-form metadata/property map
# that carries one would overwrite SDK-owned graph state after MERGE.
_SDK_OWNED_KEYS = frozenset(
    {
        "id",
        "graph_name",
        "created",
        "updated",
        "embedding",
        "description_summary_status",
        "description_input_fingerprint",
        "description_summary_updated",
        "description_summary_error",
        "description_summary_fallback",
        "description_sources",
        "strength_sources",
        "__recon_write_lock",
        "embedding_input_fingerprint",
        "embedding_content_fingerprint",
        "embedding_model_fingerprint",
        "uid",
    }
)
_DOCUMENT_METADATA_RESERVED = _SDK_OWNED_KEYS | {"text_hash"}
_CHUNK_METADATA_RESERVED = _SDK_OWNED_KEYS | {"text", "index"}
_ENTITY_PROPERTIES_RESERVED = _SDK_OWNED_KEYS | {
    "type",
    "descriptions",
    "observation_count",
}
_RELATIONSHIP_PROPERTIES_RESERVED = _SDK_OWNED_KEYS | {"descriptions"}


def incoming_entity_ids(graph_document: GraphDocument) -> set[str]:
    """Collect non-empty entity IDs referenced anywhere in the GraphDocument."""
    entity_ids = {
        entity_id
        for relationship in graph_document.relationships
        for entity_id in (relationship.source_id, relationship.target_id)
    }
    entity_ids.update(link.entity_id for link in graph_document.evidence_links)
    for claim in graph_document.claims:
        entity_ids.add(claim.entity_id)
        if claim.object_entity_id:
            entity_ids.add(claim.object_entity_id)
    entity_ids.update(entity.id for entity in graph_document.entities)
    return {
        entity_id
        for entity_id in entity_ids
        if isinstance(entity_id, str) and entity_id
    }


def read_locked_entity_ids(
    result: list[dict[str, Any]], requested: int
) -> set[str]:
    """Verify and return locked entity IDs reported by the lock query."""
    if not result or "locked" not in (result[0] or {}):
        raise _LockClosureConflict(
            "The graph store did not report the entity lock result; "
            "the writer cannot verify its lock set. Retry the write."
        )
    if (result[0] or {}).get("requested") != requested:
        raise _LockClosureConflict(
            "The graph store reported a mismatched entity lock count; "
            "the writer cannot verify its lock set. Retry the write."
        )
    return {
        entity_id
        for entity_id in (result[0].get("locked") or [])
        if isinstance(entity_id, str)
    }


def assert_entity_lock_closure(
    graph_document: GraphDocument,
    state: _DocumentState,
    entity_lock: _EntityLock,
) -> None:
    """Reject a post-lock state that names an identity outside the lock set."""
    required = incoming_entity_ids(graph_document)
    required.update(state.entities)
    required.update(
        row["entity_id"]
        for row in state.evidence
        if isinstance(row.get("entity_id"), str) and row.get("entity_id")
    )
    required.update(
        entity_id
        for row in state.claims
        for entity_id in (row.get("entity_id"), row.get("object_entity_id"))
        if isinstance(entity_id, str) and entity_id
    )
    for row in state.relationships:
        required.update(
            entity_id
            for entity_id in (row.get("source_id"), row.get("target_id"))
            if isinstance(entity_id, str) and entity_id
        )
    missing = sorted(required - set(entity_lock.ids))
    if not missing:
        return
    raise _LockClosureConflict(
        f"Entity lock closure conflict in graph {entity_lock.graph_name!r}: "
        f"entit(ies) {', '.join(missing)} were not locked before the "
        "authoritative read; a concurrent writer changed shared state. "
        "Retry the write."
    )


def raise_missing_entity_reference(
    graph_document: GraphDocument, entity_ids: set[str]
) -> None:
    """Raise ValueError naming unresolved entity references."""
    raise ValueError(
        f"GraphDocument {graph_document.document.id!r} references missing "
        f"entity(ies) {', '.join(sorted(entity_ids))}; relationships, "
        "evidence links, and claims are only written when their endpoints "
        "exist. Include the referenced records in the document, or write "
        "them first."
    )


def reject_reserved_keys(graph_document: GraphDocument) -> None:
    """Fail before any query when a free-form map would overwrite SDK fields."""
    sources = (
        (
            "DocumentRecord.metadata",
            _DOCUMENT_METADATA_RESERVED,
            [graph_document.document.metadata],
        ),
        (
            "ChunkRecord.metadata",
            _CHUNK_METADATA_RESERVED,
            [chunk.metadata for chunk in graph_document.chunks],
        ),
        (
            "EntityRecord.properties",
            _ENTITY_PROPERTIES_RESERVED,
            [entity.properties for entity in graph_document.entities],
        ),
        (
            "RelationshipRecord.properties",
            _RELATIONSHIP_PROPERTIES_RESERVED,
            [rel.properties for rel in graph_document.relationships],
        ),
    )
    for record_map, reserved, maps in sources:
        offending = sorted({key for m in maps for key in m if key in reserved})
        if offending:
            raise ValueError(
                f"{record_map} contains reserved persistence field(s) "
                f"{', '.join(offending)}; these graph properties are owned by "
                "the SDK. Supply document identity via metadata['document_id'], "
                "and rename application identifiers to a nonreserved name such "
                "as 'external_id' or 'employee_id', then resubmit."
            )


def require_document_graph(
    record_kind: str,
    record_id: str,
    graph_name: str,
    document: DocumentRecord,
) -> None:
    """Reject child records whose graph_name differs from the document."""
    if graph_name == document.graph_name:
        return
    raise ValueError(
        f"{record_kind} {record_id!r} targets graph {graph_name!r}, but "
        f"Document {document.id!r} targets graph {document.graph_name!r}. "
        "Child records must use the document graph name; the writer does "
        "not copy records into another graph."
    )


def validate_document_scope(graph_document: GraphDocument) -> None:
    """Fail before any query when a child record leaves the document scope."""
    document = graph_document.document
    for chunk in graph_document.chunks:
        require_document_graph(
            "ChunkRecord", chunk.id, chunk.graph_name, document
        )
        if chunk.document_id != document.id:
            raise ValueError(
                f"ChunkRecord {chunk.id!r} belongs to Document "
                f"{chunk.document_id!r}, but this write targets Document "
                f"{document.id!r}. Submit chunks that belong to the document."
            )
    chunk_ids = {chunk.id for chunk in graph_document.chunks}
    for entity in graph_document.entities:
        require_document_graph(
            "EntityRecord", entity.id, entity.graph_name, document
        )
        for observation in entity.description_observations:
            if (
                not isinstance(observation.description, str)
                or observation.entity_id != entity.id
                or observation.source.document_id != document.id
                or observation.source.chunk_id not in chunk_ids
            ):
                raise ValueError(
                    "Entity description observation leaves the submitted document scope"
                )
    for relationship in graph_document.relationships:
        require_document_graph(
            "RelationshipRecord",
            relationship.id,
            relationship.graph_name,
            document,
        )
    for link in graph_document.evidence_links:
        require_document_graph(
            "EvidenceLink",
            f"{link.chunk_id}->{link.entity_id}",
            link.graph_name,
            document,
        )
    for claim in graph_document.claims:
        require_document_graph(
            "ClaimRecord", claim.id, claim.graph_name, document
        )
        if claim.source.document_id != document.id:
            raise ValueError(
                f"ClaimRecord {claim.id!r} cites Document "
                f"{claim.source.document_id!r}, but this write targets "
                f"Document {document.id!r}. Claim sources must belong to the "
                "document."
            )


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
        f"Relationship ({source_id})-[{rel_type}]->({target_id}) in graph "
        f"{graph_name!r} has an unusable id from a {origin}: {value!r}. "
        "Reconciling a document replacement needs a nonempty string "
        "relationship id. Repair or reimport the affected data; the writer "
        "does not assign relationship ids."
    )


def validate_incoming_relationship_ids(graph_document: GraphDocument) -> None:
    """Fail before any query when a submitted relationship ID is unusable."""
    graph_name = graph_document.document.graph_name
    for relationship in graph_document.relationships:
        require_relationship_id(
            relationship.id,
            graph_name=graph_name,
            source_id=relationship.source_id,
            rel_type=relationship.type,
            target_id=relationship.target_id,
            origin="submitted relationship",
        )


def validate_incoming_claim_ids(graph_document: GraphDocument) -> None:
    """Reject conflicting assertions under one ID before database access."""
    assertions: dict[str, tuple] = {}
    for claim in graph_document.claims:
        assertion = (
            claim.graph_name,
            claim.source.document_id,
            claim.source.chunk_id,
            claim.entity_id,
            claim.object_entity_id,
            claim.claim_type,
            claim.description,
            claim.start_date,
            claim.end_date,
        )
        if claim.id in assertions and assertions[claim.id] != assertion:
            raise ValueError("Claim ID represents an incompatible assertion")
        assertions[claim.id] = assertion


def validate_stored_relationship_ids(
    graph_name: str, state: _DocumentState
) -> None:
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
    graph_document: GraphDocument,
    state: _DocumentState,
    targets: list[dict[str, Any]],
) -> None:
    """Fail rather than collapse two stored edges for one logical key."""
    graph_name = graph_document.document.graph_name
    owned = Counter(_relationship_key(row) for row in state.relationships)
    keyed = Counter(
        _relationship_key(row)
        for row in targets
        if row.get("rel_graph_name") == graph_name
    )
    counts = {
        key: max(owned.get(key, 0), keyed.get(key, 0))
        for key in dict.fromkeys([*owned, *keyed])
    }
    keys = list(
        dict.fromkeys(
            [*counts]
            + [_relationship_key(rel) for rel in graph_document.relationships]
        )
    )
    ambiguous = [key for key in keys if counts.get(key, 0) > 1]
    if not ambiguous:
        return
    shown = ", ".join(
        f"({key[0]})-[{key[2]}]->({key[1]}) ({counts[key]} edges)"
        for key in ambiguous[:5]
    )
    remainder = len(ambiguous) - 5
    more = f" and {remainder} more" if remainder > 0 else ""
    raise ValueError(
        f"Relationship identity is ambiguous in graph {graph_name!r}: "
        f"{shown}{more}. The writer does not merge duplicate relationships. "
        "Rebuild or deduplicate the affected relationships, then retry."
    )


def reject_relationship_id_collisions(
    graph_document: GraphDocument, id_rows: list[dict[str, Any]]
) -> None:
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
        rel.id
        for rel in graph_document.relationships
        if any(
            key != _relationship_key(rel)
            for key in keys_by_id.get(rel.id, ())
        )
        or len(incoming.get(rel.id, ())) > 1
    ]
    clashes.extend(rel_id for rel_id, count in counts_by_id.items() if count > 1)
    if not clashes:
        return
    shown_ids = ", ".join(repr(rel_id) for rel_id in dict.fromkeys(clashes))
    raise ValueError(
        f"Relationship id is ambiguous in graph {graph_name!r}: "
        f"{shown_ids} already identifies more than one stored relationship. "
        "The writer does not reassign relationship ids. Repair or reimport "
        "the affected relationships, then retry."
    )


def reject_ambiguous_entity_identities(
    graph_name: str, entity_ids: list[str], rows: list[dict[str, Any]]
) -> None:
    """Fail rather than merge when one identity has several stored nodes."""
    counts = Counter(row["id"] for row in rows)
    ambiguous = [
        entity_id for entity_id in entity_ids if counts.get(entity_id, 0) > 1
    ]
    if not ambiguous:
        return
    shown = ", ".join(
        f"'{entity_id}' ({counts[entity_id]} nodes)" for entity_id in ambiguous[:5]
    )
    remainder = len(ambiguous) - 5
    more = f" and {remainder} more" if remainder > 0 else ""
    raise ValueError(
        f"Entity identity is ambiguous in graph '{graph_name}': "
        f"{shown}{more}. The writer does not merge duplicate entity nodes. "
        "Rebuild or deduplicate the affected entities, then retry."
    )


def validate_references(
    graph_document: GraphDocument,
    state: _DocumentState,
    existing_entity_ids_fn: Callable[[str, list[str]], set[str]],
) -> None:
    """Fail before the first write when a chunk or entity reference cannot resolve."""
    chunk_ids = {chunk.id for chunk in graph_document.chunks}
    entity_ids = {entity.id for entity in graph_document.entities}
    entity_ids.update(state.entities)

    chunk_refs = [link.chunk_id for link in graph_document.evidence_links]
    chunk_refs += [claim.source.chunk_id for claim in graph_document.claims]
    entity_refs = [link.entity_id for link in graph_document.evidence_links]
    entity_refs += [claim.entity_id for claim in graph_document.claims]
    entity_refs += [
        claim.object_entity_id
        for claim in graph_document.claims
        if claim.object_entity_id
    ]
    for relationship in graph_document.relationships:
        entity_refs += [relationship.source_id, relationship.target_id]

    missing_chunks = {ref for ref in chunk_refs if ref and ref not in chunk_ids}
    missing_entities = {ref for ref in entity_refs if ref and ref not in entity_ids}
    if missing_entities:
        missing_entities -= existing_entity_ids_fn(
            graph_document.document.graph_name, sorted(missing_entities)
        )
    if not missing_chunks and not missing_entities:
        return

    missing = []
    if missing_chunks:
        missing.append(f"chunk(s) {', '.join(sorted(missing_chunks))}")
    if missing_entities:
        missing.append(f"entity(ies) {', '.join(sorted(missing_entities))}")
    raise ValueError(
        f"GraphDocument {graph_document.document.id!r} references missing "
        f"{' and '.join(missing)}; relationships, evidence links, and claims "
        "are only written when their endpoints exist. Include the referenced "
        "records in the document, or write them first."
        + (
            " A chunk reference must name a chunk in this document version;"
            " replacement removes omitted chunks."
            if missing_chunks
            else ""
        )
    )
