"""Graph database store protocols, Cypher writer, and lazy backend entry points."""

from typing import TYPE_CHECKING

from recon_graphrag.graphdb.base import (
    CommunityStore, GraphReadStore, GraphStore, GraphWriter,
    IndexStore, QueryStore, SummaryStore, VectorStore,
)
from recon_graphrag.graphdb.writer import CypherGraphWriter

if TYPE_CHECKING:
    from recon_graphrag.graphdb.index_manager import IndexManager
    from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore
    from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore

__all__ = [
    "CommunityStore", "CypherGraphWriter", "GraphReadStore", "GraphStore",
    "GraphWriter", "IndexManager", "IndexStore", "MemgraphGraphStore",
    "Neo4jGraphStore", "QueryStore", "SummaryStore", "VectorStore",
]


def __getattr__(name: str):
    if name == "Neo4jGraphStore":
        from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore

        return Neo4jGraphStore
    if name == "MemgraphGraphStore":
        from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore

        return MemgraphGraphStore
    if name == "IndexManager":
        from recon_graphrag.graphdb.index_manager import IndexManager

        return IndexManager
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
