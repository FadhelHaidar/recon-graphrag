"""Index manager base class and backend-dispatching factory.

Neo4j and Memgraph need different Cypher for dropping indexes and creating
constraints, so each backend ships its own IndexManager. This factory detects
the concrete graph store and returns the matching one, so callers use a single
``IndexManager(store, ...)`` entry point regardless of backend.

Work that is identical on both backends lives in ``_BaseIndexManager``: the
constructor, the per-label uid preflight/backfill, the incompatibility report,
the diagnostics counts, and the entity-resolution entry points. A backend
supplies its resolver class through ``_make_resolver``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from recon_graphrag.models.types import IndexConfig

if TYPE_CHECKING:
    from recon_graphrag.embeddings.base import BaseEmbedder
    from recon_graphrag.graphdb.base import GraphStore


class _BaseIndexManager:
    """Backend-neutral index setup and entity-resolution entry points."""

    # Labels whose per-graph (graph_name, id) pair must be unique.
    _UID_LABELS = ("Document", "Chunk", "__Entity__", "Claim")

    def __init__(
        self,
        graph_store: GraphStore,
        embedder: Optional[BaseEmbedder] = None,
        embedding_dim: Optional[int] = None,
        index_config: Optional[IndexConfig] = None,
    ):
        self.graph_store = graph_store
        self.embedder = embedder
        self.config = index_config or IndexConfig()

        if embedding_dim is not None:
            self.embedding_dim = embedding_dim
        elif embedder is not None:
            from recon_graphrag.embeddings.base import detect_embedding_dim

            self.embedding_dim = detect_embedding_dim(embedder) or 1536
        else:
            self.embedding_dim = 1536

    def _make_resolver(self):
        """Return the backend resolver for ``self.graph_store``.

        Resolved per call through the subclass module so the backend's
        resolver reference stays the one place to substitute.
        """
        raise NotImplementedError

    def _preflight_unique_uids(self, label: str) -> None:
        rows = self.graph_store.execute_query(
            f"""
            MATCH (n:{label})
            WITH n.graph_name AS graph_name, n.id AS id, count(*) AS duplicates
            WHERE duplicates > 1
            RETURN graph_name, id, duplicates
            ORDER BY duplicates DESC
            LIMIT 50
            """
        )
        if rows:
            dup = rows[0]
            raise ValueError(
                f"Cannot create the uid uniqueness constraint for label "
                f"'{label}': the graph already contains duplicate (graph_name, id) "
                f"pairs, e.g. graph_name={dup['graph_name']!r}, id={dup['id']!r} "
                f"with {dup['duplicates']} duplicates. Resolve existing "
                "duplicates (for example by re-ingesting the affected documents "
                "after upgrading) before re-running index setup."
            )

    def _backfill_uids(self, label: str) -> None:
        # Same length-prefixed encoding as the writer, so backfilled uids
        # match newly written ones for graphs ingested before F8.
        self.graph_store.execute_query(
            f"""
            MATCH (n:{label})
            WHERE n.uid IS NULL
            SET n.uid = toString(size(n.graph_name)) + ':' + n.graph_name + ':' + n.id
            RETURN count(n) AS backfilled
            """
        )

    @staticmethod
    def _raise_if_incompatible(name: str, problems: list[str]) -> None:
        if not problems:
            return
        raise ValueError(
            f"Index {name!r} already exists with an incompatible definition "
            f"({'; '.join(problems)}). Call store.drop_indexes() and re-run index "
            "setup; existing indexes are never dropped automatically."
        )

    def _print_graph_counts(self) -> None:
        """Print node and relationship counts for both backends."""
        print("\n=== Node Counts ===")
        counts = self.graph_store.execute_query(
            "MATCH (n) RETURN labels(n) AS labels, count(*) AS count "
            "ORDER BY count DESC LIMIT 20"
        )
        for rec in counts:
            print(f"  {rec['labels']}: {rec['count']}")

        print("\n=== Relationship Counts ===")
        rels = self.graph_store.execute_query(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count "
            "ORDER BY count DESC LIMIT 20"
        )
        for rec in rels:
            print(f"  {rec['type']}: {rec['count']}")

    async def resolve_entities_exact(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
    ) -> dict:
        resolver = self._make_resolver()
        return await resolver.resolve_exact(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
        )

    async def resolve_entities_normalized(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
    ) -> dict:
        resolver = self._make_resolver()
        return await resolver.resolve_normalized(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
        )

    async def resolve_entities_fuzzy(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
        merge_threshold: float = 95.0,
        review_threshold: float = 85.0,
        max_candidates_per_entity: int = 20,
    ) -> dict:
        resolver = self._make_resolver()
        return await resolver.resolve_fuzzy(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
            merge_threshold=merge_threshold,
            review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity,
        )

    async def resolve_entities_hybrid(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
        merge_threshold: float = 95.0,
        review_threshold: float = 85.0,
        max_candidates_per_entity: int = 20,
        aliases: Optional[dict] = None,
        embedder=None,
        llm=None,
        llm_guidance: Optional[str] = None,
        allow_ai_auto_merge: bool = False,
        context_properties: Optional[dict[str, list[str]] | list[str]] = None,
        conflict_properties: Optional[dict[str, list[str]] | list[str]] = None,
        context_mode: str = "safe_defaults",
    ) -> dict:
        resolver = self._make_resolver()
        return await resolver.resolve_hybrid(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
            merge_threshold=merge_threshold,
            review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity,
            aliases=aliases,
            embedder=embedder or self.embedder,
            llm=llm,
            llm_guidance=llm_guidance,
            allow_ai_auto_merge=allow_ai_auto_merge,
            context_properties=context_properties,
            conflict_properties=conflict_properties,
            context_mode=context_mode,
        )


def IndexManager(graph_store, *args, **kwargs):
    """Return the backend IndexManager matching the graph store's type."""
    from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore
    from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore

    if isinstance(graph_store, Neo4jGraphStore):
        from recon_graphrag.graphdb.neo4j.index_manager import (
            IndexManager as _Backend,
        )
    elif isinstance(graph_store, MemgraphGraphStore):
        from recon_graphrag.graphdb.memgraph.index_manager import (
            IndexManager as _Backend,
        )
    else:
        raise TypeError(
            f"IndexManager does not support graph store type "
            f"{type(graph_store).__name__!r}; expected Neo4jGraphStore or "
            f"MemgraphGraphStore."
        )
    return _Backend(graph_store, *args, **kwargs)
