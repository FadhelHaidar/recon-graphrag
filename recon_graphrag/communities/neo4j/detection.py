"""Neo4j GDS Leiden community detection for the entity knowledge graph."""

from __future__ import annotations

from contextlib import suppress
from typing import Any
from uuid import uuid4

from recon_graphrag.communities.detection import BaseCommunityDetector
from recon_graphrag.graphdb._community_publication import (
    new_community_generation_token,
    replace_community_hierarchy,
    verify_neo4j_community_generation_constraint,
)
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.store_base import QueryExecutor


class Neo4jCommunityDetector(BaseCommunityDetector):
    """Run Leiden community detection via Neo4j GDS on an isolated projection per call."""

    def detect_with_generation(self) -> tuple[list[dict[str, Any]], str]:
        """Run detection and return stats plus this invocation's generation token."""
        token = new_community_generation_token()
        projection_name = f"{self.graph_name}-{uuid4().hex}"
        try:
            self._project_graph(projection_name)
            leiden_results = self._run_leiden(projection_name)
            stats = self._write_community_hierarchy(leiden_results, token)
        except BaseException:
            self._discard_projection(projection_name)
            raise
        self._drop_projection(projection_name)
        return stats, token

    def _project_graph(self, projection_name: str) -> None:
        self._require_entity_nodes()
        entity_label = escape_cypher_identifier(self.entity_label)
        valid_types = self._existing_relationship_types()

        if self.relationship_weight_property:
            weight_prop = escape_cypher_identifier(self.relationship_weight_property)
            relationship_config = (
                "{relationshipType: type(r), relationshipProperties: "
                f"{{{weight_prop}: toFloat(coalesce(r.{weight_prop}, 1.0))}}}}"
            )
        else:
            relationship_config = "{relationshipType: type(r)}"

        query = f"""
        MATCH (source:{entity_label} {{graph_name: $graph_name}})-[r]->(target:{entity_label} {{graph_name: $graph_name}})
        WHERE r.graph_name = $graph_name
          AND type(r) IN $relationship_types
        WITH gds.graph.project(
            $projection_name,
            source,
            target,
            {relationship_config},
            {{undirectedRelationshipTypes: $relationship_types}}
        ) AS g
        RETURN g.graphName AS graphName, g.nodeCount AS nodeCount, g.relationshipCount AS relationshipCount
        """
        result = self.graph_store.execute_query(
            query,
            {"graph_name": self.graph_name, "projection_name": projection_name, "relationship_types": valid_types},
        )
        if not result or result[0]["relationshipCount"] == 0:
            raise RuntimeError(
                "GDS projection was created with zero relationships. "
                "Community detection needs entity-to-entity relationships."
            )

    def _drop_projection(self, projection_name: str) -> None:
        self.graph_store.execute_query(
            "CALL gds.graph.drop($projection_name, false)", {"projection_name": projection_name}
        )

    def _discard_projection(self, projection_name: str) -> None:
        with suppress(Exception):
            self._drop_projection(projection_name)

    def _run_leiden(self, projection_name: str) -> list[dict[str, Any]]:
        config_lines = [
            "maxLevels: $max_levels",
            "gamma: $gamma",
            "theta: $theta",
            "tolerance: $tolerance",
            "includeIntermediateCommunities: true",
        ]
        params: dict[str, Any] = {
            "projection_name": projection_name,
            "max_levels": self.max_levels,
            "gamma": self.gamma,
            "theta": self.theta,
            "tolerance": self.tolerance,
        }
        if self.relationship_weight_property:
            config_lines.append("relationshipWeightProperty: $relationship_weight_property")
            params["relationship_weight_property"] = self.relationship_weight_property
        if self.random_seed is not None:
            config_lines.append("randomSeed: $random_seed")
            params["random_seed"] = self.random_seed

        config = ",\n".join(config_lines)
        query = f"""
        CALL gds.leiden.stream($projection_name, {{
            {config}
        }})
        YIELD nodeId, communityId, intermediateCommunityIds
        WITH gds.util.asNode(nodeId) AS entity, communityId, intermediateCommunityIds
        RETURN elementId(entity) AS entity_element_id, communityId, intermediateCommunityIds
        """
        return self.graph_store.execute_query(query, params)

    def _normalize_community_path(self, rec: dict[str, Any]) -> list[str]:
        """Return community IDs in finest-to-coarsest order."""
        ids = rec.get("intermediateCommunityIds")
        path = [str(x) for x in ids] if ids else [str(rec["communityId"])]
        final_id = str(rec["communityId"])
        if not path or path[-1] != final_id:
            path.append(final_id)
        return path

    def _paths_from_leiden(self, leiden_results: list[dict[str, Any]]) -> dict[str, list[str]]:
        paths: dict[str, list[str]] = {}
        for rec in leiden_results:
            entity_element_id = rec.get("entity_element_id")
            if not entity_element_id:
                raise RuntimeError(
                    "Leiden returned a community assignment without a node id; "
                    "existing communities were left untouched."
                )
            path = self._normalize_community_path(rec)
            if not path:
                raise RuntimeError(
                    "Leiden returned an empty community path; existing communities were left untouched."
                )
            paths[entity_element_id] = list(reversed(path))
        return paths

    def _write_community_hierarchy(
        self, leiden_results: list[dict[str, Any]], token: str
    ) -> list[dict[str, Any]]:
        paths = self._paths_from_leiden(leiden_results)
        _, membership_rows, parent_edges = self._build_hierarchy_rows(
            paths, entity_id_key="entity_element_id"
        )
        return replace_community_hierarchy(
            self.graph_store,
            graph_name=self.graph_name,
            token=token,
            verify_constraint=verify_neo4j_community_generation_constraint,
            write_hierarchy=lambda executor, generation: self._replace_community_rows(
                executor, membership_rows, parent_edges, generation
            ),
            read_stats=self._get_community_stats,
        )

    def _replace_community_rows(
        self,
        executor: QueryExecutor,
        membership_rows: list[dict[str, Any]],
        parent_edges: set[tuple[str, int, str, int]],
        generation: str,
    ) -> None:
        self._cleanup_communities(executor)
        self._write_entity_memberships(membership_rows, executor, generation)
        self._write_parent_community_edges(parent_edges, executor)

    def _write_entity_memberships(
        self, rows: list[dict[str, Any]], executor: QueryExecutor, generation: str
    ) -> None:
        entity_label = escape_cypher_identifier(self.entity_label)
        community_label = escape_cypher_identifier(self.community_label)
        query = f"""
        UNWIND $rows AS row
        MATCH (e:{entity_label})
        WHERE elementId(e) = row.entity_element_id
        MERGE (c:{community_label} {{graph_name: $graph_name, level: row.level, id: row.community_id}})
        ON CREATE SET c.created = timestamp()
        SET c.updated = timestamp(), c.generation = $generation
        MERGE (e)-[rel:IN_COMMUNITY]->(c)
        ON CREATE SET rel.created = timestamp()
        """
        executor.execute_query(
            query, {"rows": rows, "graph_name": self.graph_name, "generation": generation}
        )
