"""Schema validation for extracted nodes, relationships, and property types."""

import math
from datetime import date, datetime
from typing import Any

from recon_graphrag.extraction.schema import GraphSchema, NodeType, RelationshipType
from recon_graphrag.extraction.types import ExtractedNode, ExtractedRelationship, GraphExtraction


class SchemaValidator:
    """Validate and filter GraphExtraction payloads against a GraphSchema."""

    def validate(self, extraction: GraphExtraction, schema: GraphSchema) -> GraphExtraction:
        schema.validate()
        allowed_nodes, allowed_rels = schema.node_labels(), schema.relationship_labels()
        valid_nodes, node_by_id = [], {}

        for index, node in enumerate(extraction.nodes):
            if node.label not in allowed_nodes:
                continue
            node_type = schema.get_node_type(node.label)
            assert node_type is not None
            path = f"nodes[{index}].properties"
            props = self._filter_properties(node.properties, node_type, path)
            self._validate_properties(props, node_type, path, required=False)
            ident = (props.get(node_type.identity_property) if node_type else None) or props.get("name") or props.get("title") or node.id
            declared_types = {p.name: p.type for p in node_type.properties}
            if declared_types.get("name", "STRING") == "STRING":
                props["name"] = str(ident)
            if declared_types.get("description", "STRING") == "STRING":
                props.setdefault("description", "")
            self._validate_properties(props, node_type, path)
            clean = ExtractedNode(id=node.id, label=node.label, properties=props, canonical_key_trusted=node.canonical_key_trusted)
            valid_nodes.append(clean)
            node_by_id[clean.id] = clean

        valid_rels = []
        for index, rel in enumerate(extraction.relationships):
            if rel.type not in allowed_rels:
                continue
            source, target = node_by_id.get(rel.source_id), node_by_id.get(rel.target_id)
            if not source or not target or not schema.is_valid_pattern(source.label, rel.type, target.label):
                continue
            rel_type = schema.get_relationship_type(rel.type)
            assert rel_type is not None
            path = f"relationships[{index}].properties"
            props = self._filter_properties(rel.properties, rel_type, path)
            declared_types = {p.name: p.type for p in rel_type.properties}
            if declared_types.get("description", "STRING") == "STRING":
                props.setdefault("description", "")
            props.setdefault("weight", 1 if declared_types.get("weight") == "INTEGER" else 1.0)
            self._validate_properties(props, rel_type, path)
            if not self._is_finite_number(props["weight"]):
                raise ValueError(f"{path}.weight: expected a finite number")
            valid_rels.append(ExtractedRelationship(source_id=rel.source_id, target_id=rel.target_id, type=rel.type, properties=props))

        return GraphExtraction(nodes=valid_nodes, relationships=valid_rels)

    @staticmethod
    def _filter_properties(properties: Any, schema_type: NodeType | RelationshipType, path: str) -> dict:
        if not isinstance(properties, dict):
            raise ValueError(f"{path}: expected an object")
        allowed = (schema_type.property_names if schema_type else set()) | {"name", "description", "weight"}
        return {k: v for k, v in properties.items() if k in allowed}

    def _validate_properties(
        self, properties: dict[str, Any], schema_type: NodeType | RelationshipType, path: str, *, required: bool = True,
    ) -> None:
        declared = {p.name: p for p in schema_type.properties}
        if required:
            for prop in declared.values():
                if prop.required and properties.get(prop.name) is None:
                    raise ValueError(f"{path}.{prop.name}: required property is missing or null")
        for key, value in properties.items():
            if value is None:
                continue
            prop = declared.get(key)
            ptype = prop.type if prop else ("STRING" if key in {"name", "description"} else "FLOAT")
            if not self._matches_type(value, ptype):
                raise ValueError(f"{path}.{key}: expected {ptype}")

    @staticmethod
    def _is_finite_number(value: Any) -> bool:
        if type(value) not in (int, float):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:
            return False

    def _matches_type(self, value: Any, ptype: str) -> bool:
        if ptype == "STRING":
            return isinstance(value, str)
        if ptype == "INTEGER":
            return type(value) is int
        if ptype == "FLOAT":
            return self._is_finite_number(value)
        if ptype == "BOOLEAN":
            return type(value) is bool
        if ptype in {"DATE", "DATETIME"}:
            if not isinstance(value, str):
                return False
            try:
                date.fromisoformat(value) if ptype == "DATE" else datetime.fromisoformat(value)
            except ValueError:
                return False
            return True
        if ptype == "LIST":
            return isinstance(value, list) and all(isinstance(i, str) or type(i) is bool or self._is_finite_number(i) for i in value)
        return False
