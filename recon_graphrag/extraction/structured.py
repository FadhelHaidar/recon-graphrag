"""Structured row mapping, coercion, and CSV/Excel/SQL iterators."""

from __future__ import annotations

import csv
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

from recon_graphrag.extraction.chunking import TextChunk
from recon_graphrag.extraction.schema import (
    GraphSchema, NodeType, PropertyDataType, PropertyType, RelationshipType,
)
from recon_graphrag.extraction.types import ExtractedNode, ExtractedRelationship, GraphExtraction


@dataclass(frozen=True)
class ColumnEntity:
    """Map row columns to one entity node per row."""

    label: str
    identity_column: str
    properties: dict[str, str] = field(default_factory=dict)
    types: dict[str, PropertyDataType] = field(default_factory=dict)
    description_template: str | None = None
    identity_property: str = "name"

    def scoped_key(self, identity_value: str) -> str:
        return f"{self.label}:{identity_value}"


@dataclass(frozen=True)
class RowRelationship:
    """Relationship between two ColumnEntity labels within the same row."""

    source_label: str
    type: str
    target_label: str
    properties: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TextColumn:
    """Free-text column that runs an LLM extraction pass linked to an anchor entity."""

    column: str
    anchor_label: str | None = None
    relationship: str = "MENTIONS"


@dataclass(frozen=True)
class RowMapping:
    """Mapping from flat tabular rows to entities, relationships, and optional text columns."""

    entities: list[ColumnEntity]
    relationships: list[RowRelationship] = field(default_factory=list)
    text_columns: list[TextColumn] = field(default_factory=list)
    record_id_column: str | None = None
    metadata_columns: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.entities:
            raise ValueError("RowMapping requires at least one ColumnEntity")
        labels = [e.label for e in self.entities]
        if duplicates := {label for label in labels if labels.count(label) > 1}:
            raise ValueError(f"Duplicate ColumnEntity labels: {sorted(duplicates)}")
        for entity in self.entities:
            if not isinstance(entity.identity_property, str) or not entity.identity_property.strip():
                raise ValueError("ColumnEntity.identity_property must be a non-empty string")
            if entity.identity_property != "name" and any(
                prop == entity.identity_property and col != entity.identity_column for col, prop in entity.properties.items()
            ):
                raise ValueError("ColumnEntity.identity_property must map from identity_column")
        known = set(labels)
        for rel in self.relationships:
            for endpoint in (rel.source_label, rel.target_label):
                if endpoint not in known:
                    raise ValueError(f"RowRelationship {rel.type!r} references unknown label {endpoint!r}; known labels: {sorted(known)}")
        for tc in self.text_columns:
            if tc.anchor_label is not None and tc.anchor_label not in known:
                raise ValueError(f"TextColumn {tc.column!r} anchors to unknown label {tc.anchor_label!r}; known labels: {sorted(known)}")

    def to_schema(self) -> GraphSchema:
        """Build a GraphSchema covering all mapped entities and relationships."""
        node_types = [
            NodeType(
                label=e.label,
                identity_property=e.identity_property,
                properties=[PropertyType(name=p, type=e.types.get(p, "STRING")) for p in e.properties.values()] + (
                    [PropertyType(name=e.identity_property, type=e.types.get(e.identity_property, "STRING"))]
                    if e.identity_property != "name" and e.identity_property not in e.properties.values() else []
                ),
            )
            for e in self.entities
        ]
        rel_labels = {rel.type for rel in self.relationships} | {tc.relationship for tc in self.text_columns}
        return GraphSchema(node_types=node_types, relationship_types=[RelationshipType(label=lbl) for lbl in sorted(rel_labels)])

    def resolution_context(self) -> dict[str, list[str]]:
        """Return per-label property names for entity resolution context."""
        return {e.label: sorted(e.properties.values()) for e in self.entities if e.properties}


_TRUTHY = {"true", "yes", "y", "t", "1"}
_FALSY = {"false", "no", "n", "f", "0"}


def coerce(value: Any, ptype: PropertyDataType, *, column: str, row_index: int) -> Any:
    """Coerce a cell value to ptype, mapping None and empty strings to None."""
    if value is None:
        return None
    if isinstance(value, str) and not (value := value.strip()):
        return None
    try:
        if ptype == "STRING":
            return str(value)
        if ptype == "INTEGER":
            return int(value)
        if ptype == "FLOAT":
            return float(value)
        if ptype == "BOOLEAN":
            if isinstance(value, bool):
                return value
            lowered = str(value).lower()
            if lowered in _TRUTHY:
                return True
            if lowered in _FALSY:
                return False
            raise ValueError(f"not a boolean: {value!r}")
        if ptype == "DATE":
            return value.date().isoformat() if isinstance(value, datetime) else (value.isoformat() if isinstance(value, date) else date.fromisoformat(str(value)).isoformat())
        if ptype == "DATETIME":
            return value.isoformat() if isinstance(value, datetime) else datetime.fromisoformat(str(value)).isoformat()
        if ptype == "LIST":
            return list(value) if isinstance(value, (list, tuple)) else [p.strip() for p in str(value).split(",") if p.strip()]
        raise ValueError(f"unsupported property type: {ptype}")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot coerce column {column!r} value {value!r} to {ptype} (row {row_index}): {exc}") from None


def row_text(row: dict) -> str:
    """Render a row dictionary into newline-separated 'column: value' lines."""
    return "\n".join(f"{col}: {cleaned}" for col, val in row.items() if (cleaned := _clean_cell(val)) is not None)


def rows_to_chunks_and_extractions(
    rows: list[dict], mapping: RowMapping, document_id: str,
) -> tuple[list[TextChunk], dict[str, GraphExtraction], dict[str, list[tuple[str, str, str]]]]:
    """Convert flat rows into chunks, deterministic extractions, and optional LLM anchors."""
    chunks: list[TextChunk] = []
    extractions: dict[str, GraphExtraction] = {}
    llm_rows: dict[str, list[tuple[str, str, str]]] = {}
    for index, row in enumerate(rows):
        chunk_id = f"{document_id}:row:{index}"
        meta: dict[str, Any] = {"row_index": index}
        rec_id = _clean_cell(row.get(mapping.record_id_column)) if mapping.record_id_column else None
        meta["record_id"] = rec_id if rec_id is not None else index
        for col in mapping.metadata_columns:
            if (cleaned := _clean_cell(row.get(col))) is not None:
                meta[col] = cleaned
        chunks.append(TextChunk(id=chunk_id, text=row_text(row), index=index, metadata=meta))

        nodes: list[ExtractedNode] = []
        keys_by_label: dict[str, tuple[str, str]] = {}
        for entity in mapping.entities:
            if (raw_ident := _clean_cell(row.get(entity.identity_column))) is None:
                continue
            identity = str(raw_ident)
            scoped = entity.scoped_key(identity)
            keys_by_label[entity.label] = (scoped, identity)
            props: dict[str, Any] = {"name": identity, "canonical_key": scoped}
            if entity.identity_property != "name":
                props[entity.identity_property] = coerce(
                    row[entity.identity_column], entity.types.get(entity.identity_property, "STRING"),
                    column=entity.identity_column, row_index=index,
                )
            for col, prop_name in entity.properties.items():
                if (coerced := coerce(row.get(col), entity.types.get(prop_name, "STRING"), column=col, row_index=index)) is not None:
                    props[prop_name] = coerced
            props["description"] = _entity_description(entity, identity, props, row)
            nodes.append(ExtractedNode(id=scoped, label=entity.label, properties=props, canonical_key_trusted=entity.identity_property != "name"))

        relationships: list[ExtractedRelationship] = []
        for rel in mapping.relationships:
            source, target = keys_by_label.get(rel.source_label), keys_by_label.get(rel.target_label)
            if source is None or target is None:
                continue
            rel_props = {p: c for col, p in rel.properties.items() if (c := _clean_cell(row.get(col))) is not None}
            relationships.append(ExtractedRelationship(source_id=source[0], target_id=target[0], type=rel.type, properties=rel_props))
        extractions[chunk_id] = GraphExtraction(nodes=nodes, relationships=relationships)

        if anchors := [
            (keys_by_label[tc.anchor_label][0], keys_by_label[tc.anchor_label][1], tc.relationship)
            if tc.anchor_label and tc.anchor_label in keys_by_label else ("", "", tc.relationship)
            for tc in mapping.text_columns if _clean_cell(row.get(tc.column)) is not None
        ]:
            llm_rows[chunk_id] = anchors
    return chunks, extractions, llm_rows


def _entity_description(entity: ColumnEntity, identity: str, properties: dict, row: dict) -> str:
    if entity.description_template is not None:
        return entity.description_template.format(**row)
    parts = [f"{name}: {val}" for name, val in properties.items() if name not in ("name", "canonical_key")]
    summary = f"{entity.label} {identity}"
    return f"{summary} — {'; '.join(parts)}" if parts else summary


def _clean_cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return stripped if (stripped := value.strip()) else None
    return value


def iter_csv(path: str | Path, encoding: str = "utf-8-sig", **fmtparams: Any) -> Iterator[dict]:
    """Yield rows from a CSV file as dictionaries."""
    with open(path, newline="", encoding=encoding) as handle:
        yield from csv.DictReader(handle, **fmtparams)


@contextmanager
def _open_excel_worksheet(path: str | Path, sheet: str | None) -> Iterator[tuple[str, Iterator[dict]]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError("openpyxl is required for Excel ingestion: pip install recon-graphrag[excel]") from exc
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook[sheet] if sheet else workbook.active
        if worksheet is None:
            raise ValueError(f"workbook has no active sheet: {path}")
        rows = worksheet.iter_rows(values_only=True)
        header = [str(cell) if cell is not None else "" for cell in next(rows, ())]
        yield worksheet.title, (dict(zip(header, row, strict=False)) for row in rows)
    finally:
        workbook.close()


def iter_excel(path: str | Path, sheet: str | None = None) -> Iterator[dict]:
    """Yield rows from an Excel worksheet as dictionaries."""
    with _open_excel_worksheet(path, sheet) as (_, rows):
        yield from rows


def iter_sql(connection: Any, query: str, params: Any = None) -> Iterator[dict]:
    """Yield rows from a DB-API 2.0 connection as dictionaries."""
    cursor = connection.cursor()
    try:
        cursor.execute(query, params or ())
        columns = [desc[0] for desc in cursor.description]
        for row in cursor:
            yield dict(zip(columns, row))
    finally:
        cursor.close()


__all__ = [
    "ColumnEntity", "RowRelationship", "TextColumn", "RowMapping",
    "coerce", "row_text", "rows_to_chunks_and_extractions",
    "iter_csv", "iter_excel", "iter_sql",
]
