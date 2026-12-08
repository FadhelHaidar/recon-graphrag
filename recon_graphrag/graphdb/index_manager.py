"""Backend-neutral index manager base and backend-dispatching factory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from recon_graphrag.models.types import IndexConfig

if TYPE_CHECKING:
    from recon_graphrag.graphdb.base import GraphStore


class _BaseIndexManager:
    """Shared index verification, UID setup, and constraint lifecycle."""

    _UID_LABELS = ("Document", "Chunk", "__Entity__", "Claim")
    _ignore_existing_constraint = False

    def __init__(
        self,
        graph_store: GraphStore,
        *,
        embedding_dim: int = 1536,
        index_config: Optional[IndexConfig] = None,
    ):
        self.graph_store = graph_store
        self.config = index_config or IndexConfig()
        self.embedding_dim = 1536 if embedding_dim is None else int(embedding_dim)

    def _index_names(self) -> tuple[str, str, str]:
        return (
            self.config.entity_vector_index,
            self.config.entity_fulltext_index,
            self.config.community_vector_index,
        )

    @staticmethod
    def _definition_problems(
        kind: str,
        labels: list[str] | str | None,
        properties: list[str],
        *,
        expected_kind: str,
        expected_label: str,
        expected_properties: list[str],
    ) -> list[str]:
        normalized = [labels] if isinstance(labels, str) else ([] if labels is None else list(labels))
        problems: list[str] = []
        if kind != expected_kind:
            problems.append(f"type={kind!r}, expected {expected_kind!r}")
        if normalized != [expected_label]:
            problems.append(f"labels={normalized!r}, expected {[expected_label]!r}")
        if list(properties) != list(expected_properties):
            problems.append(f"properties={list(properties)!r}, expected {list(expected_properties)!r}")
        return problems

    @staticmethod
    def _raise_if_incompatible(name: str, problems: list[str]) -> None:
        if problems:
            raise ValueError(
                f"Index {name!r} already exists with an incompatible definition ({'; '.join(problems)}). "
                "Call store.drop_indexes() and re-run index setup; existing indexes are never dropped automatically."
            )

    def _drop_index_statements(self, name: str) -> tuple[str, ...]:
        raise NotImplementedError

    def _drop_indexes(self) -> None:
        """Drop vector and fulltext indexes while preserving schema constraints."""
        for name in self._index_names():
            for statement in self._drop_index_statements(name):
                try:
                    self.graph_store.execute_query(statement)
                except Exception:
                    pass

    def _create_constraints(self) -> None:
        """Create community, generation publication, and per-label UID constraints."""
        self._create_community_constraint()
        self._create_community_generation_constraint()
        self._create_uid_constraints()

    def _create_community_constraint(self) -> None:
        raise NotImplementedError

    def _create_community_generation_constraint(self) -> None:
        raise NotImplementedError

    def _uid_constraint_cypher(self, label: str) -> str:
        raise NotImplementedError

    def _create_uid_constraints(self) -> None:
        for label in self._UID_LABELS:
            self._preflight_unique_uids(label)
            self._backfill_uids(label)
            try:
                self.graph_store.execute_query(self._uid_constraint_cypher(label))
            except Exception as exc:
                if self._ignore_existing_constraint:
                    if "already exists" in str(exc).lower():
                        continue
                    raise RuntimeError(f"Failed to create the uid uniqueness constraint for label '{label}': {exc}") from exc
                raise

    def _preflight_unique_uids(self, label: str) -> None:
        rows = self.graph_store.execute_query(
            f"MATCH (n:{label}) WITH n.graph_name AS graph_name, n.id AS id, count(*) AS duplicates "
            "WHERE duplicates > 1 RETURN graph_name, id, duplicates ORDER BY duplicates DESC LIMIT 50"
        )
        if rows:
            dup = rows[0]
            raise ValueError(
                f"Cannot create uid uniqueness constraint for '{label}': duplicate (graph_name, id) pairs exist "
                f"(graph_name={dup['graph_name']!r}, id={dup['id']!r}, duplicates={dup['duplicates']})."
            )

    def _backfill_uids(self, label: str) -> None:
        self.graph_store.execute_query(
            f"MATCH (n:{label}) WHERE n.uid IS NULL "
            "SET n.uid = toString(size(n.graph_name)) + ':' + n.graph_name + ':' + n.id RETURN count(n) AS backfilled"
        )

    def _print_graph_counts(self) -> None:
        print("\n=== Node Counts ===")
        for rec in self.graph_store.execute_query("MATCH (n) RETURN labels(n) AS labels, count(*) AS count ORDER BY count DESC LIMIT 20"):
            print(f"  {rec['labels']}: {rec['count']}")
        print("\n=== Relationship Counts ===")
        for rec in self.graph_store.execute_query("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY count DESC LIMIT 20"):
            print(f"  {rec['type']}: {rec['count']}")


def IndexManager(graph_store, *, embedding_dim: int = 1536, index_config: Optional[IndexConfig] = None):
    """Return the backend IndexManager matching graph_store.backend_name or store class."""
    backend = getattr(graph_store, "backend_name", None)
    if backend not in ("neo4j", "memgraph"):
        from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore
        from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore

        if isinstance(graph_store, Neo4jGraphStore):
            backend = "neo4j"
        elif isinstance(graph_store, MemgraphGraphStore):
            backend = "memgraph"

    if backend == "neo4j":
        from recon_graphrag.graphdb.neo4j.index_manager import IndexManager as _Backend
    elif backend == "memgraph":
        from recon_graphrag.graphdb.memgraph.index_manager import IndexManager as _Backend
    else:
        raise TypeError(
            f"IndexManager does not support graph store type {type(graph_store).__name__!r} "
            f"(backend_name={backend!r}); expected 'neo4j' or 'memgraph'."
        )
    return _Backend(graph_store, embedding_dim=embedding_dim, index_config=index_config)
