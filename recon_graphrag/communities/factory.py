"""Factory registry for backend-specific community detectors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from recon_graphrag.communities.detection import BaseCommunityDetector
from recon_graphrag.graphdb.base import QueryStore

_DETECTOR_FACTORIES: dict[str, Callable[..., BaseCommunityDetector]] = {}


def register_community_detector(
    backend_name: str, factory: Callable[..., BaseCommunityDetector]
) -> None:
    """Register a custom community detector factory under ``backend_name``."""
    if not backend_name or not isinstance(backend_name, str):
        raise ValueError("backend_name must be a non-empty string")
    _DETECTOR_FACTORIES[backend_name.lower()] = factory


def create_community_detector(graph_store: QueryStore, **kwargs: Any) -> BaseCommunityDetector:
    """Create the community detector matching ``graph_store.backend_name``."""
    backend = getattr(graph_store, "backend_name", None)
    key = backend.lower() if isinstance(backend, str) else None
    if key in _DETECTOR_FACTORIES:
        return _DETECTOR_FACTORIES[key](graph_store, **kwargs)
    if key not in ("neo4j", "memgraph"):
        from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore
        from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore

        if isinstance(graph_store, Neo4jGraphStore):
            key = "neo4j"
        elif isinstance(graph_store, MemgraphGraphStore):
            key = "memgraph"

    if key == "neo4j":
        from recon_graphrag.communities.neo4j.detection import Neo4jCommunityDetector

        return Neo4jCommunityDetector(graph_store, **kwargs)
    if key == "memgraph":
        from recon_graphrag.communities.memgraph.detection import MemgraphCommunityDetector

        return MemgraphCommunityDetector(graph_store, **kwargs)
    raise TypeError(
        f"No community detector registered for graph store {type(graph_store).__name__!r} "
        f"(backend_name={backend!r})."
    )
