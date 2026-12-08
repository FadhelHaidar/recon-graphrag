"""Neo4j-specific Cypher retrieval query constants."""

from recon_graphrag.graphdb.queries import (
    COMMUNITY_CHILD_REPORT_QUERY, COMMUNITY_MEMBER_GRAPH_QUERY,
    COMMUNITY_REPORTS_BY_KEY_QUERY, drift_retrieval_query,
    local_retrieval_query, ranked_context_query,
)

DEFAULT_LOCAL_RETRIEVAL_QUERY = local_retrieval_query(order_by_score=False)
DEFAULT_DRIFT_RETRIEVAL_QUERY = drift_retrieval_query(order_by_score=False)
LOCAL_RETRIEVAL_QUERY_RANKED_SOURCES = local_retrieval_query(order_by_score=False, rank_sources=True)
DRIFT_RETRIEVAL_QUERY_RANKED_SOURCES = drift_retrieval_query(order_by_score=False, rank_sources=True)
COMMUNITY_RANKED_CONTEXT_QUERY = ranked_context_query()

__all__ = [
    "COMMUNITY_CHILD_REPORT_QUERY", "COMMUNITY_MEMBER_GRAPH_QUERY",
    "COMMUNITY_RANKED_CONTEXT_QUERY", "COMMUNITY_REPORTS_BY_KEY_QUERY",
    "DEFAULT_DRIFT_RETRIEVAL_QUERY", "DEFAULT_LOCAL_RETRIEVAL_QUERY",
    "DRIFT_RETRIEVAL_QUERY_RANKED_SOURCES", "LOCAL_RETRIEVAL_QUERY_RANKED_SOURCES",
]
