"""Helpers for semantic community-level selection."""

from __future__ import annotations

from typing import Literal, TypeAlias

from recon_graphrag.graphdb.base import QueryStore

CommunityLevelSelector: TypeAlias = int | Literal["all", "finest", "coarsest"] | None


def resolve_community_level(
    graph_store: QueryStore, graph_name: str, selector: CommunityLevelSelector
) -> int | None:
    """Resolve ``coarsest``, ``finest``, ``all``, or integer selectors to a stored level."""
    if selector is None or selector == "all":
        return None
    if selector == "coarsest":
        return 0
    if selector == "finest":
        result = graph_store.execute_query(
            "MATCH (c:Community {graph_name: $graph_name}) WHERE c.level IS NOT NULL RETURN max(c.level) AS level",
            {"graph_name": graph_name},
        )
        return result[0].get("level") if result else None
    if isinstance(selector, int):
        if selector < 0:
            raise ValueError("community level must be >= 0")
        return selector
    raise ValueError("community level must be an integer, None, 'all', 'finest', or 'coarsest'")
