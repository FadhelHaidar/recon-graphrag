"""GDS Leiden community detection for the entity knowledge graph.

Groups related entity nodes based on connectivity, forming a hierarchical
community structure stored as Community nodes with IN_COMMUNITY and
PARENT_COMMUNITY relationships.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any
from uuid import uuid4

from recon_graphrag.communities._detection_base import _BaseCommunityDetector
from recon_graphrag.graphdb._community_publication import (
    new_community_generation_token,
    replace_community_hierarchy,
    verify_neo4j_community_generation_constraint,
)
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.store_base import QueryExecutor


class CommunityDetector(_BaseCommunityDetector):
    """Run Leiden community detection via Neo4j GDS on the entity graph.

    Detection requires the ``CommunityGeneration`` uniqueness constraint that
    ``create_indexes()`` creates. Detection fails closed without that exact
    constraint.

    Steps:
    1. Create a projection name unique to this invocation
    2. Project the entity graph (undirected) into that projection
    3. Run gds.leiden.stream with hierarchical levels on that projection
    4. Build every community, membership, and parent row
    5. In one transaction: publish this invocation's generation token,
       replace existing communities for this graph_name, create Community
       nodes for every Leiden level with that token, link entities at every
       level, and build the PARENT_COMMUNITY hierarchy
    6. Clean up only this invocation's GDS projection

    Each invocation owns its projection, so concurrent invocations, including
    calls on one detector instance, cannot share or drop each other's
    projections. The projection name does not change the stored graph scope. A
    creation or validation failure still cleans up the invocation's projection
    without hiding the primary failure.
    """

    def _detect_with_generation(self) -> tuple[list[dict[str, Any]], str]:
        """Run detection and return its stats with this invocation's token.

        The token is minted for this invocation and never read back from the
        graph. A failed detection returns no token and advances no generation.
        """
        token = new_community_generation_token()
        projection_name = self._new_projection_name()
        try:
            self._project_graph(projection_name)
            leiden_results = self._run_leiden(projection_name)
            stats = self._write_community_hierarchy(leiden_results, token)
        except BaseException:
            self._discard_projection(projection_name)
            raise

        self._drop_projection(projection_name)
        return stats, token

    def _new_projection_name(self) -> str:
        """Return a projection name that belongs to one detection invocation."""
        return f"{self.graph_name}-{uuid4().hex}"

    def _project_graph(self, projection_name: str):
        self._require_entity_nodes()
        entity_label = escape_cypher_identifier(self.entity_label)

        valid_types = self._existing_relationship_types()

        if self.relationship_weight_property:
            escaped_weight = escape_cypher_identifier(
                self.relationship_weight_property
            )
            # A native map literal keeps weighted projections free of APOC.
            relationship_config = (
                "{"
                "relationshipType: type(r), "
                "relationshipProperties: {"
                f"{escaped_weight}: toFloat(coalesce(r.{escaped_weight}, 1.0))"
                "}"
                "}"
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
        RETURN g.graphName AS graphName,
               g.nodeCount AS nodeCount,
               g.relationshipCount AS relationshipCount
        """
        params = {
            "graph_name": self.graph_name,
            "projection_name": projection_name,
            "relationship_types": valid_types,
        }

        result = self.graph_store.execute_query(query, params)

        if not result or result[0]["relationshipCount"] == 0:
            raise RuntimeError(
                "GDS projection was created with zero relationships. "
                "Community detection needs entity-to-entity relationships."
            )

    def _drop_projection(self, projection_name: str):
        self.graph_store.execute_query(
            "CALL gds.graph.drop($projection_name, false)",
            {"projection_name": projection_name},
        )

    def _discard_projection(self, projection_name: str) -> None:
        """Drop a failed invocation's projection without hiding its error."""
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
            config_lines.append(
                "relationshipWeightProperty: $relationship_weight_property"
            )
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
        WITH gds.util.asNode(nodeId) AS entity,
             communityId,
             intermediateCommunityIds
        RETURN elementId(entity) AS entity_element_id,
               communityId,
               intermediateCommunityIds
        """
        return self.graph_store.execute_query(query, params)

    def _normalize_community_path(self, rec: dict[str, Any]) -> list[str]:
        """Return community IDs from finest level to coarsest level.

        The path is ordered finest-first internally; level assignment in
        _build_hierarchy_rows reverses it so level 0 = coarsest
        (Microsoft-compatible).

        Repeated community IDs stay in the path. Collapsing them would shorten
        the path for some entities only, so entities with the same Leiden depth
        would land on different levels.
        """
        ids = rec.get("intermediateCommunityIds")
        if ids:
            path = [str(x) for x in ids]
        else:
            path = [str(rec["communityId"])]

        final_id = str(rec["communityId"])
        if not path or path[-1] != final_id:
            path.append(final_id)
        return path

    def _write_community_hierarchy(
        self, leiden_results: list[dict[str, Any]], token: str
    ) -> list[dict[str, Any]]:
        membership_rows, parent_edges = self._build_hierarchy_rows(leiden_results)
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

    def _build_hierarchy_rows(
        self, leiden_results: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], set[tuple[str, int, str, int]]]:
        """Build and validate every row before any write happens.

        Each path maps to levels ``0`` (coarsest, ``path[-1]``) through
        ``len(path) - 1`` (finest, ``path[0]``). Entities with the same Leiden
        depth therefore share the same level indices.
        """
        membership_rows = []
        parent_edges = set()

        for rec in leiden_results:
            path = self._normalize_community_path(rec)
            entity_element_id = rec.get("entity_element_id")
            if not entity_element_id:
                raise RuntimeError(
                    "Leiden returned a community assignment without a node id; "
                    "existing communities were left untouched."
                )
            if not path:
                raise RuntimeError(
                    "Leiden returned an empty community path; "
                    "existing communities were left untouched."
                )
            max_level = len(path) - 1

            for index, community_id in enumerate(path):
                level = max_level - index
                membership_rows.append(
                    {
                        "entity_element_id": entity_element_id,
                        "community_id": community_id,
                        "level": level,
                    }
                )

            for index in range(len(path) - 1):
                child_level = max_level - index
                parent_level = max_level - (index + 1)
                parent_edges.add((path[index], child_level, path[index + 1], parent_level))

        if not membership_rows:
            raise RuntimeError("Leiden returned no community assignments.")

        membership_rows.sort(
            key=lambda r: (r["level"], r["community_id"], r["entity_element_id"])
        )
        return membership_rows, parent_edges

    def _write_entity_memberships(
        self, rows: list[dict[str, Any]], executor, generation: str
    ):
        entity_label = escape_cypher_identifier(self.entity_label)
        community_label = escape_cypher_identifier(self.community_label)
        query = f"""
        UNWIND $rows AS row
        MATCH (e:{entity_label})
        WHERE elementId(e) = row.entity_element_id
        MERGE (c:{community_label} {{
            graph_name: $graph_name,
            level: row.level,
            id: row.community_id
        }})
        ON CREATE SET c.created = timestamp()
        SET c.updated = timestamp(), c.generation = $generation
        MERGE (e)-[rel:IN_COMMUNITY]->(c)
        ON CREATE SET rel.created = timestamp()
        """
        executor.execute_query(
            query,
            {
                "rows": rows,
                "graph_name": self.graph_name,
                "generation": generation,
            },
        )

    def _write_parent_community_edges(
        self, parent_edges: set[tuple[str, int, str, int]], executor=None
    ):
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
            for child_id, child_level, parent_id, parent_level in parent_edges
        ]

        query = f"""
        UNWIND $rows AS row
        MATCH (child:{community_label} {{
            graph_name: $graph_name,
            id: row.child_id,
            level: row.child_level
        }})
        MATCH (parent:{community_label} {{
            graph_name: $graph_name,
            id: row.parent_id,
            level: row.parent_level
        }})
        MERGE (child)-[rel:PARENT_COMMUNITY]->(parent)
        ON CREATE SET rel.created = timestamp()
        """
        (executor or self.graph_store).execute_query(
            query, {"rows": rows, "graph_name": self.graph_name}
        )

    def _get_community_stats(self, executor=None) -> list[dict[str, Any]]:
        entity_label = escape_cypher_identifier(self.entity_label)
        community_label = escape_cypher_identifier(self.community_label)
        query = f"""
        MATCH (c:{community_label} {{graph_name: $graph_name}})
        OPTIONAL MATCH (c)<-[:IN_COMMUNITY]-(e:{entity_label})
        WITH c, count(DISTINCT e) AS entity_count
        OPTIONAL MATCH (c)<-[:PARENT_COMMUNITY]-(child:{community_label})
        RETURN c.id AS community_id,
               c.level AS level,
               entity_count,
               count(DISTINCT child) AS child_community_count
        ORDER BY c.level, entity_count DESC
        """
        return (executor or self.graph_store).execute_query(
            query, {"graph_name": self.graph_name}
        )
