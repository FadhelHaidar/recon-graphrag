"""Memgraph MAGE Leiden community detection for the entity knowledge graph."""

from __future__ import annotations

from typing import Any

from recon_graphrag.communities.detection import BaseCommunityDetector
from recon_graphrag.graphdb._community_publication import (
    new_community_generation_token,
    replace_community_hierarchy,
    verify_memgraph_community_generation_constraint,
)
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.store_base import QueryExecutor


class MemgraphCommunityDetector(BaseCommunityDetector):
    """Run MAGE Leiden community detection on the entity graph in Memgraph."""

    def detect_with_generation(self) -> tuple[list[dict[str, Any]], str]:
        """Run detection and return stats plus this invocation's generation token."""
        token = new_community_generation_token()
        leiden_results = self._run_leiden()
        if not leiden_results:
            raise RuntimeError("Leiden returned no community assignments.")
        paths = self._normalize_paths(leiden_results)
        if not paths:
            raise RuntimeError("Leiden returned no community assignments.")
        return self._write_community_hierarchy(paths, token), token

    def _get_valid_relationship_types(self) -> list[str]:
        self._require_entity_nodes()
        valid_types = self._existing_relationship_types()
        entity_label = escape_cypher_identifier(self.entity_label)
        rel_count = self.graph_store.execute_query(
            f"""
            MATCH (:{entity_label} {{graph_name: $graph_name}})-[r]-(:{entity_label} {{graph_name: $graph_name}})
            WHERE r.graph_name = $graph_name
              AND type(r) IN $relationship_types
            RETURN count(r) AS cnt
            """,
            {"graph_name": self.graph_name, "relationship_types": valid_types},
        )
        if not rel_count or rel_count[0]["cnt"] == 0:
            raise RuntimeError(
                "Memgraph community projection has zero relationships. "
                "Community detection needs entity-to-entity relationships."
            )
        return valid_types

    def _run_leiden(self) -> list[dict[str, Any]]:
        valid_types = self._get_valid_relationship_types()
        entity_label = escape_cypher_identifier(self.entity_label)
        query = f"""
        MATCH (source:{entity_label} {{graph_name: $graph_name}})-[r]->(target:{entity_label} {{graph_name: $graph_name}})
        WHERE r.graph_name = $graph_name
          AND type(r) IN $relationship_types
        WITH COLLECT(DISTINCT source) + COLLECT(DISTINCT target) AS candidates,
             COLLECT(DISTINCT r) AS relationships
        UNWIND candidates AS candidate
        WITH DISTINCT candidate, relationships
        WITH COLLECT(candidate) AS nodes, relationships
        CALL leiden_community_detection.get_subgraph(
            nodes,
            relationships,
            $weight_property,
            $gamma,
            $theta,
            $tolerance
        )
        YIELD node, community_id, communities
        RETURN id(node) AS entity_id, community_id, communities
        ORDER BY entity_id
        """
        return self.graph_store.execute_query(
            query,
            {
                "graph_name": self.graph_name,
                "weight_property": self.relationship_weight_property or "weight",
                "gamma": self.gamma,
                "theta": self.theta,
                "tolerance": self.tolerance,
                "relationship_types": valid_types,
            },
        )

    @staticmethod
    def _normalize_paths(leiden_results: list[dict[str, Any]]) -> dict[int, list[int]]:
        """Return entity_id -> community path in coarsest-to-finest order."""
        paths: dict[int, list[int]] = {}
        for row in leiden_results:
            entity_id = row.get("entity_id")
            final_id = row.get("community_id")
            if entity_id is None or final_id is None:
                continue
            path = [int(x) for x in (row.get("communities") or [])]
            final_id_int = int(final_id)
            if not path or path[-1] != final_id_int:
                path.append(final_id_int)
            paths[entity_id] = path
        return paths

    def _write_community_hierarchy(
        self, paths: dict[int, list[int]], token: str
    ) -> list[dict[str, Any]]:
        community_rows, membership_rows, parent_edges = self._build_hierarchy_rows(
            paths,
            entity_id_key="entity_id",
            create_communities=True,
            cap_levels=self.max_levels,
        )
        return replace_community_hierarchy(
            self.graph_store,
            graph_name=self.graph_name,
            token=token,
            verify_constraint=verify_memgraph_community_generation_constraint,
            write_hierarchy=lambda executor, generation: self._replace_community_rows(
                executor, community_rows, membership_rows, parent_edges, generation
            ),
            read_stats=self._get_community_stats,
        )

    def _replace_community_rows(
        self,
        executor: QueryExecutor,
        community_rows: list[dict[str, Any]],
        membership_rows: list[dict[str, Any]],
        parent_edges: set[tuple[str, int, str, int]],
        generation: str,
    ) -> None:
        community_label = escape_cypher_identifier(self.community_label)
        entity_label = escape_cypher_identifier(self.entity_label)
        self._cleanup_communities(executor)
        executor.execute_query(
            f"""
            UNWIND $rows AS row
            MERGE (c:{community_label} {{graph_name: row.graph_name, level: row.level, id: row.community_id}})
            ON CREATE SET c.created = timestamp(), c.uid = row.uid
            SET c.updated = timestamp(), c.uid = row.uid, c.generation = $generation
            """,
            {"rows": community_rows, "generation": generation},
        )
        executor.execute_query(
            f"""
            UNWIND $rows AS row
            MATCH (e:{entity_label})
            WHERE id(e) = row.entity_id
            MATCH (c:{community_label} {{graph_name: $graph_name, level: row.level, id: row.community_id}})
            MERGE (e)-[rel:IN_COMMUNITY]->(c)
            ON CREATE SET rel.created = timestamp()
            """,
            {"rows": membership_rows, "graph_name": self.graph_name},
        )
        self._write_parent_community_edges(parent_edges, executor)
