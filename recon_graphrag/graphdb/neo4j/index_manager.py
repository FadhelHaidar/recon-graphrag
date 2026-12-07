"""Vector and fulltext index creation + entity resolution.

Creates all required Neo4j indexes for semantic retrieval and runs
entity resolution to merge duplicate entities.
"""

from __future__ import annotations

from recon_graphrag.graphdb._community_publication import (
    COMMUNITY_GENERATION_CONSTRAINT_NAME,
    verify_neo4j_community_generation_constraint,
)
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.index_manager import _BaseIndexManager
from recon_graphrag.graphdb.neo4j.entity_resolution import _Neo4jEntityResolver


class IndexManager(_BaseIndexManager):
    """Create indexes and resolve duplicate entities in the graph."""

    def _make_resolver(self):
        return _Neo4jEntityResolver(self.graph_store)

    def create_indexes(self):
        """Create the required indexes, reusing compatible existing ones.

        Existing indexes are never dropped implicitly: a dropped vector index
        makes retrieval fail or degrade until it is rebuilt, so replacing an
        index stays an explicit administrative action (``drop_indexes()``).
        """
        existing = self._inspect_indexes()
        self._ensure_vector_index(
            existing,
            name=self.config.entity_vector_index,
            label=self.config.entity_label,
            embedding_property="embedding",
        )
        self._ensure_fulltext_index(
            existing,
            name=self.config.entity_fulltext_index,
            label=self.config.entity_label,
            node_properties=["name"],
        )
        self._ensure_vector_index(
            existing,
            name=self.config.community_vector_index,
            label=self.config.community_label,
            embedding_property=self.config.community_report_embedding_property,
        )
        self._create_constraints()

    def _inspect_indexes(self) -> dict[str, dict]:
        """Inspect extended columns, including the vector configuration."""
        try:
            rows = self.graph_store.execute_query("SHOW INDEXES YIELD *")
        except Exception:
            raise RuntimeError(
                "Cannot verify existing Neo4j indexes. Grant index-inspection "
                "access and retry; no indexes were changed."
            ) from None
        return {row["name"]: row for row in rows if row.get("name")}

    def _ensure_vector_index(
        self, existing: dict[str, dict], *, name: str, label: str, embedding_property: str
    ) -> None:
        current = existing.get(name)
        if current is None:
            self.graph_store.create_vector_index(
                name=name,
                label=label,
                embedding_property=embedding_property,
                dimensions=self.embedding_dim,
            )
            return

        problems = self._definition_problems(
            current, kind="VECTOR", label=label, properties=[embedding_property]
        )
        config = (current.get("options") or {}).get("indexConfig") or {}
        if "vector.dimensions" in config:
            if int(config["vector.dimensions"]) != int(self.embedding_dim):
                problems.append(
                    f"dimensions={config['vector.dimensions']}, "
                    f"expected {self.embedding_dim}"
                )
            similarity = config.get("vector.similarity_function")
            if str(similarity).lower() != "cosine":
                problems.append(
                    f"similarity_function={similarity!r}, expected 'cosine'"
                )
        else:
            problems.append(
                "vector configuration is unavailable; verify dimensions and "
                "similarity or explicitly rebuild the index"
            )
        self._raise_if_incompatible(name, problems)

    def _ensure_fulltext_index(
        self, existing: dict[str, dict], *, name: str, label: str, node_properties: list[str]
    ) -> None:
        current = existing.get(name)
        if current is None:
            self.graph_store.create_fulltext_index(
                name=name, label=label, node_properties=node_properties
            )
            return

        problems = self._definition_problems(
            current, kind="FULLTEXT", label=label, properties=node_properties
        )
        self._raise_if_incompatible(name, problems)

    @staticmethod
    def _definition_problems(
        current: dict, *, kind: str, label: str, properties: list[str]
    ) -> list[str]:
        problems = []
        if current.get("type") != kind:
            problems.append(f"type={current.get('type')!r}, expected {kind!r}")
        if list(current.get("labelsOrTypes") or []) != [label]:
            problems.append(
                f"labels={current.get('labelsOrTypes')!r}, expected {[label]!r}"
            )
        if list(current.get("properties") or []) != list(properties):
            problems.append(
                f"properties={current.get('properties')!r}, expected {properties!r}"
            )
        return problems

    def _drop_indexes(self):
        """Drop indexes so they can be recreated with updated settings.

        Constraints are schema contracts, not indexes. The Community and
        CommunityGeneration constraints stay in place.
        """
        for name in [
            self.config.entity_vector_index,
            self.config.entity_fulltext_index,
            self.config.community_vector_index,
        ]:
            try:
                self.graph_store.execute_query(
                    f"DROP INDEX {escape_cypher_identifier(name)} IF EXISTS"
                )
            except Exception:
                pass

    def _create_constraints(self):
        """Create constraints required by the SDK.

        Community hierarchy needs a composite uniqueness constraint; the
        writer needs per-label uid uniqueness for safe concurrent upserts
        (F8); community publication needs the graph-scoped generation
        constraint. Unexpected failures now propagate instead of being muted
        so a silently missing constraint cannot corrupt later ingestion.
        """
        self._create_community_constraint()
        self._create_community_generation_constraint()
        self._create_uid_constraints()

    def _create_community_constraint(self):
        try:
            self.graph_store.execute_query(
                """
                CREATE CONSTRAINT community_unique IF NOT EXISTS
                FOR (c:Community)
                REQUIRE (c.graph_name, c.level, c.id) IS UNIQUE
                """
            )
        except Exception as e:
            raise RuntimeError(
                "Failed to create the Community uniqueness constraint; "
                "duplicate communities already in the graph must be resolved "
                "before ingestion can continue safely."
            ) from e

    def _create_community_generation_constraint(self):
        """Create and verify the graph-scoped publication constraint.

        The check rejects a constraint that reuses the expected name with a
        different definition. It also rejects a missing constraint after
        creation, so publication never runs without the serialization anchor.
        """
        try:
            self.graph_store.execute_query(
                f"""
                CREATE CONSTRAINT {COMMUNITY_GENERATION_CONSTRAINT_NAME} IF NOT EXISTS
                FOR (g:CommunityGeneration)
                REQUIRE g.graph_name IS UNIQUE
                """
            )
        except Exception as e:
            raise RuntimeError(
                "Failed to create the CommunityGeneration uniqueness constraint; "
                "community publication requires an exact unique graph_name "
                f"constraint. Original error: {e}"
            ) from e
        verify_neo4j_community_generation_constraint(self.graph_store)

    def _create_uid_constraints(self):
        for label in self._UID_LABELS:
            self._preflight_unique_uids(label)
            self._backfill_uids(label)
            self.graph_store.execute_query(
                f"""
                CREATE CONSTRAINT uid_{label}_unique IF NOT EXISTS
                FOR (n:{label})
                REQUIRE n.uid IS UNIQUE
                """
            )

    def verify(self):
        """Print current graph schema info: indexes, node counts, relationship counts."""
        print("\n=== Indexes ===")
        indexes = self.graph_store.execute_query("SHOW INDEXES")
        for idx in indexes:
            print(
                f"  {idx.get('name', '?')}: {idx.get('type', '?')} "
                f"on {idx.get('labelsOrTypes', '?')}.{idx.get('properties', '?')}"
            )

        self._print_graph_counts()
