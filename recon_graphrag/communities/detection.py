"""Shared community-detection orchestration for Cypher backends."""

from __future__ import annotations

from typing import Any

from recon_graphrag.graphdb._provenance import build_uid
from recon_graphrag.graphdb.base import QueryStore
from recon_graphrag.graphdb.cypher import escape_cypher_identifier

DEFAULT_GRAPH_NAME = "entity-graph"


class BaseCommunityDetector:
    """Shared state, queries, and hierarchy-row assembly for community detectors.

    Detection requires the ``CommunityGeneration`` uniqueness constraint created by
    ``IndexManager.create_indexes()`` and fails closed without it.
    """

    def __init__(
        self,
        graph_store: QueryStore,
        relationship_types: list[str] | None = None,
        max_levels: int = 3,
        gamma: float = 1.0,
        theta: float = 0.01,
        tolerance: float = 1e-4,
        graph_name: str = DEFAULT_GRAPH_NAME,
        relationship_weight_property: str | None = None,
        random_seed: int | None = 42,
        entity_label: str = "__Entity__",
        community_label: str = "Community",
    ):
        self.graph_store = graph_store
        self.relationship_types = relationship_types
        self.max_levels = max_levels
        self.gamma = gamma
        self.theta = theta
        self.tolerance = tolerance
        self.graph_name = graph_name
        self.relationship_weight_property = relationship_weight_property
        self.random_seed = random_seed
        self.entity_label = entity_label
        self.community_label = community_label

        if self.max_levels < 1:
            raise ValueError("max_levels must be >= 1")
        if self.gamma <= 0:
            raise ValueError("gamma must be > 0")
        if self.theta <= 0:
            raise ValueError("theta must be > 0")
        if self.tolerance <= 0:
            raise ValueError("tolerance must be > 0")

    def detect(self) -> list[dict[str, Any]]:
        """Run Leiden and replace Community nodes atomically.

        Returns stats dicts with ``community_id``, ``level``, ``entity_count``,
        and ``child_community_count``.
        """
        stats, _ = self.detect_with_generation()
        return stats

    def detect_with_generation(self) -> tuple[list[dict[str, Any]], str]:
        """Run detection and return its stats with this run's generation token."""
        raise NotImplementedError

    def _cleanup_communities(self, executor=None) -> None:
        community_label = escape_cypher_identifier(self.community_label)
        (executor or self.graph_store).execute_query(
            f"MATCH (c:{community_label} {{graph_name: $graph_name}}) DETACH DELETE c",
            {"graph_name": self.graph_name},
        )

    def _require_entity_nodes(self) -> None:
        """Raise RuntimeError when the target graph holds no entity nodes."""
        entity_label = escape_cypher_identifier(self.entity_label)
        count = self.graph_store.execute_query(
            f"MATCH (e:{entity_label} {{graph_name: $graph_name}}) RETURN count(e) AS cnt",
            {"graph_name": self.graph_name},
        )
        if not count or count[0]["cnt"] == 0:
            raise RuntimeError(
                f"No {self.entity_label} nodes found. Run ingestion before community detection."
            )

    def _existing_relationship_types(self) -> list[str]:
        """Return usable entity-to-entity relationship types in the target graph."""
        entity_label = escape_cypher_identifier(self.entity_label)
        existing = self.graph_store.execute_query(
            f"""
            MATCH (:{entity_label} {{graph_name: $graph_name}})-[r]-(:{entity_label} {{graph_name: $graph_name}})
            WHERE r.graph_name = $graph_name
            RETURN DISTINCT type(r) AS t
            """,
            {"graph_name": self.graph_name},
        )
        existing_types = {r["t"] for r in existing}
        if self.relationship_types is None:
            valid_types = sorted(existing_types - {"IN_COMMUNITY", "PARENT_COMMUNITY"})
        else:
            valid_types = [rt for rt in self.relationship_types if rt in existing_types]

        if not valid_types:
            requested = self.relationship_types if self.relationship_types is not None else "AUTO"
            raise RuntimeError(
                "No valid entity-to-entity relationship types found. "
                f"Requested: {requested}. Existing entity-to-entity relationship types: {sorted(existing_types)}"
            )
        return valid_types

    def _build_hierarchy_rows(
        self,
        paths: dict[Any, list[Any]],
        *,
        entity_id_key: str,
        create_communities: bool = False,
        cap_levels: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[tuple[str, int, str, int]]]:
        """Build community, membership, and parent-edge rows from coarsest-first paths."""
        if not paths:
            raise RuntimeError("Leiden returned no community assignments.")

        for entity_id, path in paths.items():
            if not path or any(cid is None for cid in path):
                raise RuntimeError(
                    f"Leiden returned a malformed community path for entity {entity_id!r}; "
                    "existing communities were left untouched."
                )

        max_depth = max(len(path) for path in paths.values())
        levels_to_write = min(max_depth, cap_levels) if cap_levels is not None else max_depth

        community_rows: list[dict[str, Any]] = []
        if create_communities:
            for level in range(levels_to_write):
                seen_ids = {str(path[level]) for path in paths.values() if level < len(path)}
                for cid in sorted(seen_ids):
                    community_rows.append(
                        {
                            "community_id": cid,
                            "level": level,
                            "graph_name": self.graph_name,
                            "uid": build_uid(self.graph_name, f"{level}:{cid}"),
                        }
                    )
            community_rows.sort(key=lambda row: (row["level"], row["community_id"]))

        membership_rows: list[dict[str, Any]] = []
        parent_edges: set[tuple[str, int, str, int]] = set()
        for entity_id, path in paths.items():
            depth = min(len(path), levels_to_write)
            for level in range(depth):
                membership_rows.append(
                    {entity_id_key: entity_id, "community_id": str(path[level]), "level": level}
                )
            for level in range(depth - 1):
                parent_edges.add((str(path[level + 1]), level + 1, str(path[level]), level))

        if not membership_rows:
            raise RuntimeError("Leiden returned no community assignments.")

        membership_rows.sort(key=lambda row: (row["level"], row["community_id"], row[entity_id_key]))
        return community_rows, membership_rows, parent_edges

    def _write_parent_community_edges(
        self, parent_edges: set[tuple[str, int, str, int]], executor=None
    ) -> None:
        if not parent_edges:
            return
        community_label = escape_cypher_identifier(self.community_label)
        rows = [
            {
                "child_id": child_id,
                "child_level": child_level,
                "parent_id": parent_id,
                "parent_level": parent_level,
            }
            for child_id, child_level, parent_id, parent_level in sorted(parent_edges)
        ]
        query = f"""
        UNWIND $rows AS row
        MATCH (child:{community_label} {{graph_name: $graph_name, id: row.child_id, level: row.child_level}})
        MATCH (parent:{community_label} {{graph_name: $graph_name, id: row.parent_id, level: row.parent_level}})
        MERGE (child)-[rel:PARENT_COMMUNITY]->(parent)
        ON CREATE SET rel.created = timestamp()
        """
        (executor or self.graph_store).execute_query(query, {"rows": rows, "graph_name": self.graph_name})

    def _get_community_stats(self, executor=None) -> list[dict[str, Any]]:
        entity_label = escape_cypher_identifier(self.entity_label)
        community_label = escape_cypher_identifier(self.community_label)
        query = f"""
        MATCH (c:{community_label} {{graph_name: $graph_name}})
        OPTIONAL MATCH (c)<-[:IN_COMMUNITY]-(e:{entity_label})
        WITH c, count(DISTINCT e) AS entity_count
        OPTIONAL MATCH (c)<-[:PARENT_COMMUNITY]-(child:{community_label})
        WITH c, entity_count, count(DISTINCT child) AS child_community_count
        RETURN c.id AS community_id,
               c.level AS level,
               entity_count,
               child_community_count
        ORDER BY c.level, entity_count DESC, community_id
        """
        return (executor or self.graph_store).execute_query(query, {"graph_name": self.graph_name})
