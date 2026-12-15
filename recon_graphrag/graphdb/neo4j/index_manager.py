"""Neo4j vector, fulltext, and uniqueness index setup."""

from __future__ import annotations

from recon_graphrag.graphdb._community_publication import (
    COMMUNITY_GENERATION_CONSTRAINT_NAME,
    verify_neo4j_community_generation_constraint,
)
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.index_manager import _BaseIndexManager


class IndexManager(_BaseIndexManager):
    """Manage Neo4j vector, fulltext, and uniqueness indexes."""

    def create_indexes(self) -> None:
        """Create required Neo4j indexes, reusing compatible existing definitions."""
        existing = self._inspect_indexes()
        self._ensure_vector_index(
            existing, name=self.config.entity_vector_index,
            label=self.config.entity_label, embedding_property="embedding",
        )
        self._ensure_fulltext_index(
            existing, name=self.config.entity_fulltext_index,
            label=self.config.entity_label, node_properties=["name"],
        )
        self._ensure_vector_index(
            existing, name=self.config.community_vector_index,
            label=self.config.community_label,
            embedding_property=self.config.community_report_embedding_property,
        )
        self._create_constraints()
        self._create_property_indexes()

    def _inspect_indexes(self) -> dict[str, dict]:
        try:
            rows = self.graph_store.execute_query("SHOW INDEXES YIELD *")
        except Exception:
            raise RuntimeError("Cannot verify existing Neo4j indexes. Grant index-inspection access and retry; no indexes changed.") from None
        return {row["name"]: row for row in rows if row.get("name")}

    def _ensure_vector_index(self, existing: dict[str, dict], *, name: str, label: str, embedding_property: str) -> None:
        if (current := existing.get(name)) is None:
            self.graph_store.create_vector_index(
                name=name, label=label, embedding_property=embedding_property, dimensions=self.embedding_dim,
            )
            return
        problems = self._definition_problems(
            str(current.get("type") or ""), current.get("labelsOrTypes"), list(current.get("properties") or []),
            expected_kind="VECTOR", expected_label=label, expected_properties=[embedding_property],
        )
        config = (current.get("options") or {}).get("indexConfig") or {}
        if "vector.dimensions" in config:
            if int(config["vector.dimensions"]) != int(self.embedding_dim):
                problems.append(f"dimensions={config['vector.dimensions']}, expected {self.embedding_dim}")
            similarity = config.get("vector.similarity_function")
            if str(similarity).lower() != "cosine":
                problems.append(f"similarity_function={similarity!r}, expected 'cosine'")
        else:
            problems.append("vector configuration is unavailable; verify dimensions and similarity or rebuild the index")
        self._raise_if_incompatible(name, problems)

    def _ensure_fulltext_index(self, existing: dict[str, dict], *, name: str, label: str, node_properties: list[str]) -> None:
        if (current := existing.get(name)) is None:
            self.graph_store.create_fulltext_index(name=name, label=label, node_properties=node_properties)
            return
        problems = self._definition_problems(
            str(current.get("type") or ""), current.get("labelsOrTypes"), list(current.get("properties") or []),
            expected_kind="FULLTEXT", expected_label=label, expected_properties=node_properties,
        )
        self._raise_if_incompatible(name, problems)

    def _drop_index_statements(self, name: str) -> tuple[str, ...]:
        return (f"DROP INDEX {escape_cypher_identifier(name)} IF EXISTS",)

    def _create_community_constraint(self) -> None:
        try:
            self.graph_store.execute_query(
                "CREATE CONSTRAINT community_unique IF NOT EXISTS FOR (c:Community) REQUIRE (c.graph_name, c.level, c.id) IS UNIQUE"
            )
        except Exception as e:
            raise RuntimeError(
                "Failed to create the Community uniqueness constraint; duplicate communities must be resolved before ingestion."
            ) from e

    def _create_community_generation_constraint(self) -> None:
        try:
            self.graph_store.execute_query(
                f"CREATE CONSTRAINT {COMMUNITY_GENERATION_CONSTRAINT_NAME} IF NOT EXISTS "
                "FOR (g:CommunityGeneration) REQUIRE g.graph_name IS UNIQUE"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to create the CommunityGeneration uniqueness constraint: {e}") from e
        verify_neo4j_community_generation_constraint(self.graph_store)

    def _uid_constraint_cypher(self, label: str) -> str:
        return f"CREATE CONSTRAINT uid_{label}_unique IF NOT EXISTS FOR (n:{label}) REQUIRE n.uid IS UNIQUE"

    def _create_property_indexes(self) -> None:
        for statement in (
            "CREATE INDEX chunk_graph_id_idx IF NOT EXISTS FOR (c:Chunk) ON (c.graph_name, c.id)",
            "CREATE INDEX entity_graph_id_idx IF NOT EXISTS FOR (e:__Entity__) ON (e.graph_name, e.id)",
            "CREATE INDEX entity_graph_canonical_idx IF NOT EXISTS FOR (e:__Entity__) ON (e.graph_name, e.canonical_key)",
            "CREATE INDEX entity_graph_hrid_idx IF NOT EXISTS FOR (e:__Entity__) ON (e.graph_name, e.human_readable_id)",
            "CREATE INDEX claim_graph_id_idx IF NOT EXISTS FOR (c:Claim) ON (c.graph_name, c.id)",
            "CREATE INDEX community_graph_level_idx IF NOT EXISTS FOR (c:Community) ON (c.graph_name, c.level)",
        ):
            self.graph_store.execute_query(statement)

    def verify(self) -> None:
        """Print current Neo4j indexes, node counts, and relationship counts."""
        print("\n=== Indexes ===")
        for idx in self.graph_store.execute_query("SHOW INDEXES"):
            print(f"  {idx.get('name', '?')}: {idx.get('type', '?')} on {idx.get('labelsOrTypes', '?')}.{idx.get('properties', '?')}")
        self._print_graph_counts()
