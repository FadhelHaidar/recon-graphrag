"""Integration smoke test for the Memgraph backend.

Requires a running Memgraph instance with MAGE and opt-in via the environment.
"""

from __future__ import annotations

import pytest

from tests.integration.conftest import scoped_store_context
from tests.integration.database_scenarios import (
    assert_cross_document_rerun_idempotent,
    assert_graph_document_write,
    assert_relationship_count_counts_each_stored_edge_once,
    assert_uid_contract,
)

RUN_FLAG = "RUN_DATABASE_INTEGRATION_TESTS"
GRAPH_NAME = "memgraph-store-smoke"


@pytest.fixture
def memgraph_store():
    with scoped_store_context(
        "memgraph", RUN_FLAG, GRAPH_NAME, "Memgraph store integration tests"
    ) as store:
        yield store


@pytest.mark.integration
@pytest.mark.database
def test_memgraph_writes_graph_document_and_reports_counts(memgraph_store):
    assert_graph_document_write(memgraph_store, GRAPH_NAME)


@pytest.mark.integration
@pytest.mark.database
def test_memgraph_uid_contract_is_written_backfilled_and_enforced(memgraph_store):
    assert_uid_contract(memgraph_store, GRAPH_NAME)


@pytest.mark.integration
@pytest.mark.database
def test_memgraph_cross_document_rerun_is_idempotent(memgraph_store):
    assert_cross_document_rerun_idempotent(memgraph_store, GRAPH_NAME)


@pytest.mark.integration
@pytest.mark.database
def test_memgraph_relationship_count_counts_each_stored_edge_once(memgraph_store):
    assert_relationship_count_counts_each_stored_edge_once(memgraph_store, GRAPH_NAME)
