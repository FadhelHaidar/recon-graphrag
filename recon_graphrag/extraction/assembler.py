"""Assemble validated extractions into a neutral GraphDocument."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict
from typing import Any

from recon_graphrag.extraction.chunking import TextChunk
from recon_graphrag.extraction.schema import GraphSchema
from recon_graphrag.extraction.types import ExtractedClaim, ExtractedNode, GraphExtraction
from recon_graphrag.models.artifacts import ClaimRecord, DescriptionObservation, SourceReference
from recon_graphrag.models.graph import (
    ChunkRecord, DocumentRecord, EntityRecord, EvidenceLink,
    GraphDocument, RelationshipRecord,
)

DESCRIPTION_CONSOLIDATION_CAP = 2000


def _empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _plan_entity_keys(
    document_id: str, chunks: list[TextChunk], extractions: dict[str, GraphExtraction],
    metadata: dict, graph_name: str, identity_properties: dict[str, str] | None,
    schema: GraphSchema | None, conflict_properties: dict[str, list[str]] | list[str] | None,
) -> tuple[dict[tuple[str, int], str], set[str], list[dict[str, Any]]]:
    """Assign deterministic canonical keys and isolate conflicting untrusted observations."""
    identities = {lbl: prop for lbl, prop in (identity_properties or {}).items() if prop != "name"}
    if schema:
        identities.update({nt.label: nt.identity_property for nt in schema.node_types if nt.identity_property != "name"})
    groups: dict[tuple[str, str, bool], list[tuple[TextChunk, int, ExtractedNode, str]]] = {}
    labels_by_key: dict[str, set[str]] = {}
    trust_by_key: dict[str, set[bool]] = {}
    for chunk in chunks:
        if not (extraction := extractions.get(chunk.id)):
            continue
        for index, node in enumerate(extraction.nodes):
            identity_prop = identities.get(node.label)
            identity = node.properties.get(identity_prop) if identity_prop else None
            explicit = node.properties.get("canonical_key")
            valid_id = isinstance(identity, (str, int, float, bool)) and not _empty(identity)
            trusted = valid_id or (bool(explicit) and node.canonical_key_trusted)
            key = f"{node.label}:{identity}" if valid_id else (str(explicit) if explicit else f"{document_id}:{chunk.id}:{node.label}:{node.id}")
            candidate = key if explicit or trusted else str(node.properties.get("name") or key)
            groups.setdefault((node.label, candidate, trusted), []).append((chunk, index, node, key))
            labels_by_key.setdefault(key, set()).add(node.label)
            trust_by_key.setdefault(key, set()).add(trusted)

    if any(len(labels) > 1 and True in trust_by_key[key] for key, labels in labels_by_key.items()):
        raise ValueError("Cross-label canonical-key collision involving a trusted identity.")

    reserved_keys = set(labels_by_key)
    assigned_keys: set[str] = set()
    transformed_keys: dict[tuple, str] = {}
    keys: dict[tuple[str, int], str] = {}
    trusted_keys: set[str] = set()
    reviews: list[dict[str, Any]] = []
    for (label, _, trusted), observations in groups.items():
        node_type = schema.get_node_type(label) if schema else None
        list_props = {p.name for p in node_type.properties if p.type == "LIST"} if node_type else set()
        ignored = {"canonical_key", "human_readable_id", "description"} | (set() if trusted else {"name", "title"})
        configured = sum((conflict_properties.get(k, []) for k in ("*", "__default__", label)), []) if isinstance(conflict_properties, dict) else (conflict_properties or [])
        names = dict.fromkeys(
            name for _, _, node, _ in observations for name in node.properties
            if name not in ignored and (not trusted or name not in list_props)
        )
        names.update(dict.fromkeys(name for name in configured if name not in list_props))
        conflicts = []
        for name in names:
            values = [
                {"value": node.properties[name], "source": asdict(_build_source_ref(document_id, chunk, metadata))}
                for chunk, _, node, _ in observations if not _empty(node.properties.get(name))
            ]
            if values and any(item["value"] != values[0]["value"] for item in values[1:]):
                conflicts.append({"property": name, "observations": values})
        scalar_conflict = any(c["property"] not in list_props for c in conflicts)
        entity_keys: list[str] = []
        for chunk, index, node, key in observations:
            original_key = key
            if len(labels_by_key[key]) > 1:
                key = f"{node.label}:{key}"
            if len(trust_by_key[original_key]) > 1 and not trusted:
                key = f"{key}:untrusted"
            if scalar_conflict and not trusted:
                key = f"{key}:provisional:{uuid.uuid5(uuid.NAMESPACE_URL, f'{document_id}:{chunk.id}:{index}')}"
            if key != original_key:
                occ = (chunk.id, index) if scalar_conflict and not trusted else None
                alloc_id = (label, original_key, trusted, occ)
                if alloc_id not in transformed_keys:
                    candidate, suffix = key, 0
                    while candidate in reserved_keys or candidate in assigned_keys:
                        suffix += 1
                        candidate = f"{key}:{suffix}"
                    transformed_keys[alloc_id] = candidate
                    assigned_keys.add(candidate)
                key = transformed_keys[alloc_id]
            keys[(chunk.id, index)] = key
            if trusted:
                trusted_keys.add(key)
            if key not in entity_keys:
                entity_keys.append(key)
        if conflicts:
            reviews.append({
                "domain_label": label, "reason": "property_conflict",
                "decision": "identity_retained" if trusted else ("blocked" if scalar_conflict else "review_required"),
                "entity_ids": [_build_entity_uuid(graph_name, k) for k in entity_keys],
                "canonical_keys": entity_keys, "conflicts": conflicts,
                "scores": {"fuzzy": None, "embedding": None, "llm": None},
            })
    return keys, trusted_keys, reviews


class GraphDocumentAssembler:
    """Assemble validated per-chunk extractions and claims into a GraphDocument."""

    def assemble(
        self, document_id: str, text_hash: str, chunks: list[TextChunk],
        chunk_extractions: dict[str, GraphExtraction], metadata: dict, graph_name: str,
        chunk_claims: dict[str, list[ExtractedClaim]] | None = None,
        identity_properties: dict[str, str] | None = None,
        schema: GraphSchema | None = None,
        conflict_properties: dict[str, list[str]] | list[str] | None = None,
    ) -> GraphDocument:
        entities_by_id: dict[str, EntityRecord] = {}
        relationships_by_key: dict[tuple, RelationshipRecord] = {}
        rel_descriptions: dict[tuple, dict[str, None]] = {}
        evidence_links: list[EvidenceLink] = []
        claim_records: list[ClaimRecord] = []

        node_keys, trusted_keys, review_groups = _plan_entity_keys(
            document_id, chunks, chunk_extractions, metadata, graph_name,
            identity_properties, schema, conflict_properties,
        )
        list_props = {n.label: {p.name for p in n.properties if p.type == "LIST"} for n in schema.node_types} if schema else {}
        chunk_records = [ChunkRecord(id=c.id, document_id=document_id, text=c.text, index=c.index, metadata=c.metadata, graph_name=graph_name) for c in chunks]

        for chunk in chunks:
            if not (extraction := chunk_extractions.get(chunk.id)):
                continue
            chunk_keys: dict[str, str] = {}
            for index, node in enumerate(extraction.nodes):
                canonical_key = node_keys[(chunk.id, index)]
                chunk_keys[node.id] = canonical_key
                entity_id = _build_entity_uuid(graph_name, canonical_key)
                if canonical_key not in entities_by_id:
                    props = dict(node.properties)
                    title = str(props.get("title") or props.get("name") or canonical_key)
                    props.setdefault("name", title)
                    props.setdefault("title", title)
                    readable = str(props.get("human_readable_id") or canonical_key) if props.get("canonical_key") else str(node.id)
                    props["canonical_key"] = canonical_key
                    props["human_readable_id"] = readable
                    entities_by_id[canonical_key] = EntityRecord(
                        id=entity_id, type=node.label, properties=props, graph_name=graph_name,
                        canonical_key=canonical_key, human_readable_id=readable,
                    )
                else:
                    props = entities_by_id[canonical_key].properties
                    for k, v in node.properties.items():
                        if _empty(props.get(k)) and not _empty(v):
                            props[k] = v
                        elif canonical_key in trusted_keys and k in list_props.get(node.label, set()) and isinstance(props.get(k), list) and isinstance(v, list):
                            props[k] = list(dict.fromkeys(props[k] + v))

                desc = node.properties.get("description", "")
                entities_by_id[canonical_key].description_observations.append(
                    DescriptionObservation(entity_id=entity_id, description="" if desc is None else str(desc), source=_build_source_ref(document_id, chunk, metadata))
                )
                evidence_links.append(EvidenceLink(chunk_id=chunk.id, entity_id=entity_id, graph_name=graph_name))

            for rel in extraction.relationships:
                source_key = chunk_keys.get(str(rel.source_id), str(rel.source_id))
                target_key = chunk_keys.get(str(rel.target_id), str(rel.target_id))
                key = (source_key, rel.type, target_key)
                rel_key = f"{source_key}:{rel.type}:{target_key}"
                if key not in relationships_by_key:
                    w = rel.properties.get("weight")
                    props = {
                        **rel.properties, "canonical_key": rel_key, "human_readable_id": rel_key,
                        "source_canonical_key": source_key, "target_canonical_key": target_key,
                        "source_chunk_ids": [chunk.id], "weight": 1.0,
                    }
                    relationships_by_key[key] = RelationshipRecord(
                        id=_build_relationship_uuid(graph_name, rel_key),
                        source_id=_build_entity_uuid(graph_name, source_key),
                        target_id=_build_entity_uuid(graph_name, target_key),
                        type=rel.type, properties=props, graph_name=graph_name,
                        observation_count=1, strength=float(w) if w is not None else None,
                    )
                else:
                    existing = relationships_by_key[key]
                    existing.observation_count += 1
                    existing.properties["weight"] = float(existing.observation_count)
                    existing.properties.setdefault("source_chunk_ids", []).append(chunk.id)
                if isinstance(desc := rel.properties.get("description"), str) and desc.strip():
                    rel_descriptions.setdefault(key, {})[desc.strip()] = None

            if chunk_claims:
                for claim in chunk_claims.get(chunk.id, []):
                    subj_id = _build_entity_uuid(graph_name, chunk_keys.get(str(claim.subject_entity_id), str(claim.subject_entity_id)))
                    obj_id = (
                        _build_entity_uuid(graph_name, chunk_keys.get(str(claim.object_entity_id), str(claim.object_entity_id)))
                        if claim.object_entity_id else None
                    )
                    claim_records.append(ClaimRecord(
                        id=_build_claim_id(document_id, chunk.id, claim, subj_id, obj_id),
                        entity_id=subj_id, claim_type=claim.claim_type, description=claim.description,
                        source=_build_source_ref(document_id, chunk, metadata), status=claim.status,
                        graph_name=graph_name, start_date=claim.start_date, end_date=claim.end_date,
                        object_entity_id=obj_id, source_text=claim.source_text or chunk.text[:300],
                        text_unit_id=claim.text_unit_id or chunk.id,
                    ))

        for key, relationship in relationships_by_key.items():
            relationship.properties["description"] = "\n".join(rel_descriptions.get(key, {}))
        for entity in entities_by_id.values():
            entity.properties["description"] = _consolidate_descriptions(entity.description_observations)

        return GraphDocument(
            document=DocumentRecord(id=document_id, text_hash=text_hash, metadata=metadata, graph_name=graph_name),
            chunks=chunk_records, entities=list(entities_by_id.values()),
            relationships=list(relationships_by_key.values()), evidence_links=evidence_links,
            claims=claim_records, assembly_review_groups=review_groups,
        )


def _build_claim_id(document_id: str, chunk_id: str, claim: ExtractedClaim, subject_id: str, object_id: str | None) -> str:
    content = json.dumps({
        "document_id": document_id, "chunk_id": chunk_id, "subject_id": subject_id,
        "object_id": object_id, "claim_type": claim.claim_type, "description": claim.description,
        "start_date": claim.start_date, "end_date": claim.end_date,
    }, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return f"claim:v2:{document_id}:{chunk_id}:{hashlib.sha256(content.encode()).hexdigest()}"


def _build_entity_uuid(graph_name: str, canonical_key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"recon-graphrag/entity/{graph_name}/{canonical_key}"))


def _build_relationship_uuid(graph_name: str, canonical_key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"recon-graphrag/relationship/{graph_name}/{canonical_key}"))


def _build_source_ref(document_id: str, chunk: TextChunk, metadata: dict) -> SourceReference:
    return SourceReference(
        document_id=document_id, chunk_id=chunk.id,
        document_name=metadata.get("title") or metadata.get("source"),
        page_start=chunk.metadata.get("page_start"), page_end=chunk.metadata.get("page_end"),
        char_start=chunk.metadata.get("char_start"), char_end=chunk.metadata.get("char_end"),
    )


def _consolidate_descriptions(observations: list[DescriptionObservation], cap: int = DESCRIPTION_CONSOLIDATION_CAP) -> str:
    seen: set[str] = set()
    unique: list[DescriptionObservation] = []
    for obs in observations:
        if (norm := obs.description.strip()) and norm not in seen:
            seen.add(norm)
            unique.append(obs)
    unique.sort(key=lambda o: (o.source.document_id, o.source.chunk_id))
    result = "; ".join(o.description.strip() for o in unique)
    return result if len(result) <= cap else result[:cap] + "..."
