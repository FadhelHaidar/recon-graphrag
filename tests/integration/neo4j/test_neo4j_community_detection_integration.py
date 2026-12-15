"""Focused community-detection integration test for Neo4j."""

from __future__ import annotations

import pytest

from tests.integration.conftest import scoped_store_context
from tests.integration.database_scenarios import (
    assert_weighted_community_detection,
    cleanup_graph,
)


RUN_FLAG = "RUN_DATABASE_INTEGRATION_TESTS"
GRAPH_NAME = "neo4j-community-weight-integration"


def preflight_neo4j_graph_data_science(store) -> None:
    try:
        store.execute_query("RETURN gds.version() AS version")
    except Exception as exc:
        pytest.fail(f"Neo4j GDS preflight failed: {exc}")


def cleanup_neo4j_community_graph(store) -> None:
    cleanup_graph(store, GRAPH_NAME)
    store.execute_query(
        "CALL gds.graph.drop($graph_name, false)",
        {"graph_name": GRAPH_NAME},
    )


@pytest.fixture
def neo4j_store():
    with scoped_store_context(
        "neo4j", RUN_FLAG, GRAPH_NAME, "Neo4j community detection tests"
    ) as store:
        preflight_neo4j_graph_data_science(store)
        cleanup_neo4j_community_graph(store)
        try:
            yield store
        finally:
            cleanup_neo4j_community_graph(store)


@pytest.mark.integration
@pytest.mark.database
def test_neo4j_leiden_uses_configured_relationship_weight_property(neo4j_store):
    assert_weighted_community_detection(neo4j_store, GRAPH_NAME)
