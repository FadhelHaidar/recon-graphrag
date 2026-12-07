"""Shared community-detection orchestration for Cypher backends.

The base holds what every backend does identically: constructor storage and
validation, the public ``detect`` entry point, community cleanup, the
entity-existence check, and relationship-type discovery. Anything that touches
vendor syntax stays in the backend module: GDS projection lifecycle, the Leiden
call, hierarchy row building, and every write query.
"""

from __future__ import annotations

from typing import Any, Optional

from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.graphdb.cypher import escape_cypher_identifier

DEFAULT_GRAPH_NAME = "entity-graph"


class _BaseCommunityDetector:
    """Shared state and checks for one backend's community detector.

    Detection requires the ``CommunityGeneration`` uniqueness constraint that
    ``create_indexes()`` creates. Detection fails closed without that exact
    constraint.
    """

    def __init__(
        self,
        graph_store: GraphStore,
        relationship_types: Optional[list[str]] = None,  # noqa: UP045 - public signature compatibility
        max_levels: int = 3,
        gamma: float = 1.0,
        theta: float = 0.01,
        tolerance: float = 1e-4,
        graph_name: str = DEFAULT_GRAPH_NAME,
        relationship_weight_property: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        random_seed: Optional[int] = 42,  # noqa: UP045 - public signature compatibility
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
        """Run Leiden and create hierarchical Community nodes.

        Existing communities survive any failure before the replacement
        transaction commits. The invocation token is not returned here; use
        ``_detect_with_generation`` when a caller needs it.

        Returns list of {community_id, level, entity_count, child_community_count}.
        """
        stats, _ = self._detect_with_generation()
        return stats

    def _detect_with_generation(self) -> tuple[list[dict[str, Any]], str]:
        """Run detection and return its stats with this invocation's token."""
        raise NotImplementedError

    def _cleanup_communities(self, executor=None):
        community_label = escape_cypher_identifier(self.community_label)
        query = f"""
        MATCH (c:{community_label} {{graph_name: $graph_name}})
        DETACH DELETE c
        """
        (executor or self.graph_store).execute_query(
            query, {"graph_name": self.graph_name}
        )

    def _require_entity_nodes(self) -> None:
        """Fail when the graph holds no entity nodes to detect."""
        entity_label = escape_cypher_identifier(self.entity_label)
        count = self.graph_store.execute_query(
            f"""
            MATCH (e:{entity_label} {{graph_name: $graph_name}})
            RETURN count(e) AS cnt
            """,
            {"graph_name": self.graph_name},
        )
        if not count or count[0]["cnt"] == 0:
            raise RuntimeError(
                f"No {self.entity_label} nodes found. "
                "Run ingestion before community detection."
            )

    def _existing_relationship_types(self) -> list[str]:
        """Return the entity-to-entity types present in the graph.

        A caller that supplies ``relationship_types`` keeps only the types that
        exist. A caller that supplies none takes every existing type except the
        SDK's own community edges. No usable type is an error, because a
        projection without relationships cannot be clustered.
        """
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
            excluded_types = {"IN_COMMUNITY", "PARENT_COMMUNITY"}
            valid_types = sorted(existing_types - excluded_types)
        else:
            valid_types = [rt for rt in self.relationship_types if rt in existing_types]

        if not valid_types:
            requested = self.relationship_types if self.relationship_types is not None else "AUTO"
            raise RuntimeError(
                f"No valid entity-to-entity relationship types found. "
                f"Requested: {requested}. "
                f"Existing entity-to-entity relationship types: {sorted(existing_types)}"
            )

        return valid_types
