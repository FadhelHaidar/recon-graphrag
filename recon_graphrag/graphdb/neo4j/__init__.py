"""Neo4j graph database backend."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recon_graphrag.graphdb.neo4j.index_manager import IndexManager
    from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore

__all__ = ["Neo4jGraphStore", "IndexManager"]


def __getattr__(name: str):
    if name == "Neo4jGraphStore":
        from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore

        return Neo4jGraphStore
    if name == "IndexManager":
        from recon_graphrag.graphdb.neo4j.index_manager import IndexManager

        return IndexManager
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
