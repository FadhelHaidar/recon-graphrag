"""Property-compatible per-document contribution helpers shared by writers and resolvers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from recon_graphrag.graphdb.base import QueryStore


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


def reject_mixed_ownership(records: list[dict]) -> None:
    """Reject merges that mix tracked provenance with unowned legacy text or strength."""
    for key, value_key in (("description_sources", "descriptions"), ("strength_sources", "strength")):
        tracked, unknown = False, False
        for props in records:
            entries = contribution_entries(props.get(key))
            tracked = tracked or bool(entries)
            if value_key == "descriptions":
                unknown = unknown or any(t and t not in [v for _, v in entries] for t in raw_descriptions(props))
            else:
                unknown = unknown or (props.get(value_key) is not None and not entries)
        if tracked and unknown:
            raise ValueError(
                f"Cannot merge mixed tracked/legacy {value_key} ownership; "
                "re-ingest the affected documents before resolution."
            )


def preflight_merge_ownership(graph_store: QueryStore, groups: list[list[Any]], node_id_function: str) -> None:
    """Validate incident graph scope and contribution ownership before merging."""
    merged_node_ids = {entity.node_id: group[0].node_id for group in groups for entity in group}
    for group in groups:
        rows = graph_store.execute_query(
            f"""
            MATCH (s)-[r]->(t)
            WHERE {node_id_function}(s) IN $node_ids OR {node_id_function}(t) IN $node_ids
            RETURN s.graph_name AS source_graph, t.graph_name AS target_graph,
                   labels(s) AS source_labels, labels(t) AS target_labels,
                   type(r) AS scope_type, r.graph_name AS relationship_graph
            """,
            {"graph_name": group[0].graph_name, "node_ids": [e.node_id for e in group]},
        )
        graph = group[0].graph_name
        for row in rows:
            structural = any(
                row["scope_type"] == rel and s_lbl in row["source_labels"] and t_lbl in row["target_labels"]
                for rel, s_lbl, t_lbl in (
                    ("FROM_CHUNK", "Chunk", "__Entity__"),
                    ("SUBJECT_OF", "Claim", "__Entity__"),
                    ("IN_COMMUNITY", "__Entity__", "Community"),
                )
            )
            if (
                row["source_graph"] != graph or row["target_graph"] != graph
                or (row["relationship_graph"] != graph and not (structural and row["relationship_graph"] is None))
            ):
                raise ValueError(
                    "Cannot resolve entities with foreign or unscoped incident relationships; "
                    "re-ingest the affected documents before resolution."
                )
    for group in groups:
        reject_mixed_ownership([entity.properties for entity in group])
        rows = graph_store.execute_query(
            f"""
            MATCH (s:__Entity__ {{graph_name: $graph_name}})-[r]->(t:__Entity__ {{graph_name: $graph_name}})
            WHERE {node_id_function}(s) IN $node_ids OR {node_id_function}(t) IN $node_ids
            RETURN {node_id_function}(s) AS source_node_id, {node_id_function}(t) AS target_node_id,
                   type(r) AS rel_type, properties(r) AS rel_props
            """,
            {"graph_name": group[0].graph_name, "node_ids": [e.node_id for e in group]},
        )
        edges: dict[tuple, list[dict]] = {}
        for row in rows:
            src, tgt = row["source_node_id"], row["target_node_id"]
            edges.setdefault((merged_node_ids.get(src, src), merged_node_ids.get(tgt, tgt), row["rel_type"]), []).append(row["rel_props"])
        for records in edges.values():
            reject_mixed_ownership(records)
