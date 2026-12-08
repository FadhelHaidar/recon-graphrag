"""Extraction-stage intermediate graph types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExtractedNode:
    """Entity extracted from a chunk before validation and assembly."""

    id: str
    label: str
    properties: dict[str, Any] = field(default_factory=dict)
    # Structured name keys are candidates, not authoritative identifiers.
    canonical_key_trusted: bool = True


@dataclass
class ExtractedRelationship:
    """Relationship extracted from a chunk before validation and assembly."""

    source_id: str
    target_id: str
    type: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedClaim:
    """Claim extracted by the LLM before validation and persistence."""

    subject_entity_id: str
    claim_type: str
    description: str
    status: str = "active"
    start_date: str | None = None
    end_date: str | None = None
    object_entity_id: str | None = None
    source_text: str | None = None
    text_unit_id: str | None = None


@dataclass
class GraphExtraction:
    """Nodes and relationships extracted from one or more chunks."""

    nodes: list[ExtractedNode] = field(default_factory=list)
    relationships: list[ExtractedRelationship] = field(default_factory=list)
