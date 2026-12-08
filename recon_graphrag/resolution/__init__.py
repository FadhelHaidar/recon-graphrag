"""Entity resolution package with backend factory and lazy backend classes."""

from typing import TYPE_CHECKING

from recon_graphrag.resolution.base import BaseEntityResolver
from recon_graphrag.resolution.factory import create_entity_resolver, register_entity_resolver

if TYPE_CHECKING:
    from recon_graphrag.resolution.memgraph.resolver import MemgraphEntityResolver
    from recon_graphrag.resolution.neo4j.resolver import Neo4jEntityResolver

__all__ = [
    "BaseEntityResolver", "MemgraphEntityResolver", "Neo4jEntityResolver",
    "create_entity_resolver", "register_entity_resolver",
]


def __getattr__(name: str):
    if name == "Neo4jEntityResolver":
        from recon_graphrag.resolution.neo4j.resolver import Neo4jEntityResolver

        return Neo4jEntityResolver
    if name == "MemgraphEntityResolver":
        from recon_graphrag.resolution.memgraph.resolver import MemgraphEntityResolver

        return MemgraphEntityResolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
