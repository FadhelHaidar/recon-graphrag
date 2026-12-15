"""Focused community-detection integration test for Memgraph."""

from __future__ import annotations

import pytest

from tests.integration.conftest import scoped_store_context
from tests.integration.database_scenarios import (
    assert_weighted_community_detection,
)


RUN_FLAG = "RUN_DATABASE_INTEGRATION_TESTS"
GRAPH_NAME = "memgraph-community-weight-integration"


def preflight_memgraph_mage(store) -> None:
    procedures = store.execute_query("CALL mg.procedures() YIELD name RETURN name")
    if not any(
        row.get("name") == "leiden_community_detection.get_subgraph"
        for row in procedures
    ):
        pytest.fail("Memgraph MAGE Leiden procedure is not available.")


@pytest.fixture
def memgraph_store():
    with scoped_store_context(
        "memgraph", RUN_FLAG, GRAPH_NAME, "Memgraph community detection tests"
    ) as store:
        preflight_memgraph_mage(store)
        yield store


@pytest.mark.integration
@pytest.mark.database
def test_memgraph_leiden_uses_configured_relationship_weight_property(memgraph_store):
    assert_weighted_community_detection(memgraph_store, GRAPH_NAME)
