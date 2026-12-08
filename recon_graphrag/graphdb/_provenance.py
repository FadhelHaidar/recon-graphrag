"""Property-compatible per-document contribution helpers shared by writers and resolvers."""

from __future__ import annotations

import json
from typing import Any


def contribution_entries(value: Any) -> list[list[Any]]:
    """Decode JSON [document_id, value] pairs, rejecting malformed provenance."""
    if value is None:
        return []
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, (list, tuple)):
        raise ValueError("Invalid contribution provenance; re-ingest the affected documents.")
    entries = []
    for item in items:
        try:
            pair = json.loads(item) if isinstance(item, str) else item
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid contribution provenance; re-ingest the affected documents.") from exc
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not isinstance(pair[0], str):
            raise ValueError("Invalid contribution provenance; re-ingest the affected documents.")
        if list(pair) not in entries:
            entries.append(list(pair))
    return entries


def encode_contributions(entries: list[list[Any]]) -> list[str]:
    """Encode contribution pairs as JSON strings for graph property lists."""
    return [json.dumps(entry, ensure_ascii=False) for entry in entries]


def property_list(value: Any) -> list:
    return value if isinstance(value, list) else ([] if value is None else [value])


def build_uid(graph_name: str, node_id: str) -> str:
    # Length-prefix disambiguates graph names that contain colons.
    return f"{len(graph_name)}:{graph_name}:{node_id}"


def raw_descriptions(properties: dict) -> list[str]:
    values = properties.get("descriptions")
    if values is None:
        values = properties.get("description")
    return [str(text) for text in property_list(values) if str(text).strip()]
