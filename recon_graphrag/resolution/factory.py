"""Factory registry for backend-specific entity resolvers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from recon_graphrag.graphdb.base import QueryStore
from recon_graphrag.resolution.base import BaseEntityResolver

ResolverFactory = Callable[[QueryStore, int], BaseEntityResolver]
_RESOLVER_FACTORIES: dict[str, Callable[..., BaseEntityResolver]] = {}


def register_entity_resolver(backend_name: str, factory: Callable[..., BaseEntityResolver]) -> None:
    """Register a custom entity resolver factory under backend_name."""
    if not backend_name or not isinstance(backend_name, str):
        raise ValueError("backend_name must be a non-empty string")
    _RESOLVER_FACTORIES[backend_name.lower()] = factory


def create_entity_resolver(graph_store: QueryStore, *, llm_concurrency: int = 5) -> BaseEntityResolver:
    """Create the entity resolver matching graph_store.backend_name."""
    backend = getattr(graph_store, "backend_name", None)
    key = backend.lower() if isinstance(backend, str) else None
    if key in _RESOLVER_FACTORIES:
        return _RESOLVER_FACTORIES[key](graph_store, llm_concurrency=llm_concurrency)
    if key not in ("neo4j", "memgraph"):
        from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore
        from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore

        if isinstance(graph_store, Neo4jGraphStore):
            key = "neo4j"
        elif isinstance(graph_store, MemgraphGraphStore):
            key = "memgraph"

    if key == "neo4j":
        from recon_graphrag.resolution.neo4j.resolver import Neo4jEntityResolver

        return Neo4jEntityResolver(graph_store, llm_concurrency=llm_concurrency)
    if key == "memgraph":
        from recon_graphrag.resolution.memgraph.resolver import MemgraphEntityResolver

        return MemgraphEntityResolver(graph_store, llm_concurrency=llm_concurrency)
    raise TypeError(
        f"No entity resolver registered for graph store {type(graph_store).__name__!r} (backend_name={backend!r})."
    )
