"""GraphSchema definitions and JSON builders."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional

PropertyDataType = Literal["STRING", "INTEGER", "FLOAT", "BOOLEAN", "DATE", "DATETIME", "LIST"]


@dataclass(frozen=True)
class PropertyType:
    """Property specification on a node or relationship type."""

    name: str
    type: PropertyDataType = "STRING"
    description: str = ""
    required: bool = False


@dataclass(frozen=True)
class NodeType:
    """Schema definition for an entity label."""

    label: str
    description: str = ""
    properties: list[PropertyType] = field(default_factory=list)
    identity_property: str = "name"

    @property
    def property_names(self) -> set[str]:
        return {prop.name for prop in self.properties}


_DEFAULT_NODE_PROPERTIES = [PropertyType(name="name", type="STRING"), PropertyType(name="description", type="STRING")]


@dataclass(frozen=True)
class RelationshipType:
    """Schema definition for a relationship type."""

    label: str
    description: str = ""
    properties: list[PropertyType] = field(default_factory=list)

    @property
    def property_names(self) -> set[str]:
        return {prop.name for prop in self.properties}


@dataclass(frozen=True)
class GraphSchema:
    """Allowed entity labels, relationship types, and directed graph patterns."""

    node_types: list[NodeType]
    relationship_types: list[RelationshipType]
    patterns: list[tuple[str, str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._inject_default_properties()
        self.validate()

    def _inject_default_properties(self) -> None:
        for node in self.node_types:
            if missing := [p for p in _DEFAULT_NODE_PROPERTIES if p.name not in node.property_names]:
                object.__setattr__(node, "properties", list(node.properties) + missing)

    def node_labels(self) -> set[str]:
        return {node.label for node in self.node_types}

    def relationship_labels(self) -> set[str]:
        return {rel.label for rel in self.relationship_types}

    def pattern_set(self) -> set[tuple[str, str, str]]:
        return set(self.patterns)

    def get_node_type(self, label: str) -> Optional[NodeType]:
        return next((node for node in self.node_types if node.label == label), None)

    def get_relationship_type(self, label: str) -> Optional[RelationshipType]:
        return next((rel for rel in self.relationship_types if rel.label == label), None)

    def is_valid_pattern(self, source_label: str, relationship_label: str, target_label: str) -> bool:
        if not self.patterns:
            return relationship_label in self.relationship_labels()
        return (source_label, relationship_label, target_label) in self.pattern_set()

    def validate(self) -> None:
        node_labels, rel_labels = self.node_labels(), self.relationship_labels()
        if dup_nodes := _find_duplicates([n.label for n in self.node_types]):
            raise ValueError(f"Duplicate node labels: {sorted(dup_nodes)}")
        if dup_rels := _find_duplicates([r.label for r in self.relationship_types]):
            raise ValueError(f"Duplicate relationship labels: {sorted(dup_rels)}")
        for source, rel, target in self.patterns:
            if source not in node_labels:
                raise ValueError(f"Pattern uses unknown source node label: {source}")
            if target not in node_labels:
                raise ValueError(f"Pattern uses unknown target node label: {target}")
            if rel not in rel_labels:
                raise ValueError(f"Pattern uses unknown relationship label: {rel}")


def _find_duplicates(values: list[str]) -> set[str]:
    seen, duplicates = set(), set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return duplicates


def _build_property_types(specs: list) -> list[PropertyType]:
    props = []
    for prop in specs:
        if isinstance(prop, str):
            props.append(PropertyType(name=prop, type="STRING"))
        elif isinstance(prop, dict):
            props.append(PropertyType(
                name=prop["name"], type=prop.get("type", "STRING"),
                description=prop.get("description", ""), required=prop.get("required", False),
            ))
    return props


def build_schema(node_types: list[dict], relationship_types: list[dict], patterns: list[tuple[str, str, str]]) -> GraphSchema:
    """Build a validated GraphSchema from raw dictionaries and pattern tuples."""
    nodes = [
        NodeType(
            label=nt["label"], description=nt.get("description", ""),
            properties=_build_property_types(nt.get("properties", [])),
            identity_property=nt.get("identity_property", "name"),
        )
        for nt in node_types
    ]
    rels = [
        RelationshipType(label=rt["label"], description=rt.get("description", ""), properties=_build_property_types(rt.get("properties", [])))
        for rt in relationship_types
    ]
    return GraphSchema(node_types=nodes, relationship_types=rels, patterns=patterns)


def schema_to_dict(schema: GraphSchema) -> dict:
    """Convert a GraphSchema to a JSON-serializable dictionary."""
    return {
        "node_types": [asdict(n) for n in schema.node_types],
        "relationship_types": [asdict(r) for r in schema.relationship_types],
        "patterns": [list(p) for p in schema.patterns],
    }


def save_schema_json(schema: GraphSchema, path: str | Path) -> None:
    """Save a GraphSchema as formatted JSON."""
    Path(path).write_text(json.dumps(schema_to_dict(schema), indent=2), encoding="utf-8")


def load_schema_json(path: str | Path) -> GraphSchema:
    """Load a GraphSchema from JSON created by save_schema_json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return build_schema(
        data.get("node_types") or [], data.get("relationship_types") or [],
        [tuple(p) for p in data.get("patterns") or []],
    )


__all__ = [
    "GraphSchema", "NodeType", "PropertyType", "RelationshipType",
    "build_schema", "load_schema_json", "save_schema_json", "schema_to_dict",
]
