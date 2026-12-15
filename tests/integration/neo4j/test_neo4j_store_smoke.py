"""Focused persistence smoke test for the Neo4j backend."""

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
GRAPH_NAME = "neo4j-store-smoke"


@pytest.fixture
def neo4j_store():
    with scoped_store_context(
        "neo4j", RUN_FLAG, GRAPH_NAME, "Neo4j store integration tests"
    ) as store:
        yield store


@pytest.mark.integration
@pytest.mark.database
def test_neo4j_writes_graph_document_and_reports_counts(neo4j_store):
    assert_graph_document_write(neo4j_store, GRAPH_NAME)


@pytest.mark.integration
@pytest.mark.database
def test_neo4j_uid_contract_is_written_backfilled_and_enforced(neo4j_store):
    assert_uid_contract(neo4j_store, GRAPH_NAME)


@pytest.mark.integration
@pytest.mark.database
def test_neo4j_cross_document_rerun_is_idempotent(neo4j_store):
    assert_cross_document_rerun_idempotent(neo4j_store, GRAPH_NAME)


@pytest.mark.integration
@pytest.mark.database
def test_neo4j_relationship_count_counts_each_stored_edge_once(neo4j_store):
    assert_relationship_count_counts_each_stored_edge_once(neo4j_store, GRAPH_NAME)
