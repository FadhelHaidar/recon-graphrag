"""Database-neutral graph persistence records and JSON artifact helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from recon_graphrag.models.artifacts import ClaimRecord, DescriptionObservation, SourceReference


@dataclass
class DocumentRecord:
    """Persisted document record."""

    id: str
    text_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)
    graph_name: str = "entity-graph"


@dataclass
class ChunkRecord:
    """Persisted text chunk linked to a document."""

    id: str
    document_id: str
    text: str
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    graph_name: str = "entity-graph"


@dataclass
class EntityRecord:
    """Persisted entity node record."""

    id: str
    type: str
    properties: dict[str, Any] = field(default_factory=dict)
    graph_name: str = "entity-graph"
    canonical_key: str | None = None
    human_readable_id: str | None = None
    description_observations: list[DescriptionObservation] = field(default_factory=list)


@dataclass
class RelationshipRecord:
    """Persisted relationship edge record."""

    id: str
    source_id: str
    target_id: str
    type: str
    properties: dict[str, Any] = field(default_factory=dict)
    graph_name: str = "entity-graph"
    observation_count: int = 1
    strength: float | None = None


@dataclass
class EvidenceLink:
    """Chunk-to-entity provenance link."""

    chunk_id: str
    entity_id: str
    graph_name: str = "entity-graph"


@dataclass
class GraphDocument:
    """Assembled graph payload for a single document."""

    document: DocumentRecord
    chunks: list[ChunkRecord]
    entities: list[EntityRecord]
    relationships: list[RelationshipRecord]
    evidence_links: list[EvidenceLink]
    claims: list[ClaimRecord] = field(default_factory=list)
    assembly_review_groups: list[dict[str, Any]] = field(default_factory=list)


def graph_document_to_dict(graph_document: GraphDocument) -> dict[str, Any]:
    """Convert a GraphDocument into a JSON-serializable dictionary."""
    return asdict(graph_document)


def graph_document_from_dict(payload: dict[str, Any]) -> GraphDocument:
    """Load a GraphDocument from a dictionary produced by graph_document_to_dict."""
    return GraphDocument(
        document=DocumentRecord(**payload["document"]),
        assembly_review_groups=payload.get("assembly_review_groups", []),
        chunks=[ChunkRecord(**row) for row in payload.get("chunks", [])],
        entities=[
            EntityRecord(**{
                **row,
                "description_observations": [
                    DescriptionObservation(**{**obs, "source": SourceReference(**obs["source"])})
                    for obs in row.get("description_observations", [])
                ],
            })
            for row in payload.get("entities", [])
        ],
        claims=[
            ClaimRecord(**{**row, "source": SourceReference(**row["source"])})
            for row in payload.get("claims", [])
        ],
        relationships=[RelationshipRecord(**row) for row in payload.get("relationships", [])],
        evidence_links=[EvidenceLink(**row) for row in payload.get("evidence_links", [])],
    )


def save_graph_document_json(graph_document: GraphDocument, path: str | Path) -> None:
    """Write a GraphDocument JSON artifact."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(graph_document_to_dict(graph_document), indent=2, sort_keys=True), encoding="utf-8")


def load_graph_document_json(path: str | Path) -> GraphDocument:
    """Read a GraphDocument JSON artifact."""
    return graph_document_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = [
    "ChunkRecord",
    "DocumentRecord",
    "EntityRecord",
    "EvidenceLink",
    "GraphDocument",
    "RelationshipRecord",
    "graph_document_from_dict",
    "graph_document_to_dict",
    "load_graph_document_json",
    "save_graph_document_json",
]
