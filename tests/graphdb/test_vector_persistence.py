"""Inspect vector write parameters; live backend tests own Cypher semantics."""

from unittest.mock import MagicMock

import pytest

from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore
from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore
from recon_graphrag.models.text import entity_embedding_fingerprint


@pytest.fixture(params=[Neo4jGraphStore, MemgraphGraphStore], ids=["neo4j", "memgraph"])
def store(request):
    store = request.param(None)
    store.execute_query = MagicMock(return_value=[])
    return store


@pytest.mark.parametrize("model", [None, "supplied-model"])
def test_vector_parameters_include_fingerprints_and_no_legacy_lookup(store, model):
    store.upsert_vectors(["1"], "embedding", [[0.1]], model_fingerprint=model)
    store.execute_query.assert_called_once()
    query, params = store.execute_query.call_args.args
    assert params["rows"] == [{"id": "1", "vector": [0.1], "content_fingerprint": None}]
    assert params["model_fingerprint"] == model
    assert "n.embedding_content_fingerprint = row.content_fingerprint" in query
    assert "n.embedding_model_fingerprint = $model_fingerprint" in query
    assert "n.embedding_input_fingerprint = coalesce(n.embedding_input_fingerprint, row.content_fingerprint)" in query


def test_neo4j_locks_before_freshness_guard(store):
    if not isinstance(store, Neo4jGraphStore):
        pytest.skip("Neo4j-specific locking query")
    store.upsert_vectors(["1"], "embedding", [[0.1]])
    execute = store.execute_query
    assert isinstance(execute, MagicMock)
    query = execute.call_args.args[0]
    lock = "SET n.__recon_embedding_write_lock = true"
    unlock = "REMOVE n.__recon_embedding_write_lock"
    assert query.index("WHERE elementId(n) = row.id") < query.index(lock)
    assert query.index(lock) < query.index(unlock)
    assert query.index(unlock) < query.index("WHERE (row.content_fingerprint IS NULL")
    assert "WITH n, row\n" in query and "CALL db.create.setNodeVectorProperty" in query


def test_memgraph_upsert_vectors_coerces_integer_node_ids(store):
    if not isinstance(store, MemgraphGraphStore):
        pytest.skip("Memgraph-specific id coercion")
    store.upsert_vectors(["1"], "embedding", [[0.1]], content_fingerprints=["fp-1"], model_fingerprint="model")
    assert store.execute_query.call_count == 2
    snapshot_query, snapshot_params = store.execute_query.call_args_list[0].args
    assert "id(n) IN [nid IN $node_ids | toInteger(nid)]" in snapshot_query
    assert snapshot_params == {"node_ids": ["1"]}
    query, params = store.execute_query.call_args_list[-1].args
    assert "WHERE id(n) = toInteger(row.id)" in query
    assert params["rows"] == [{"id": "1", "vector": [0.1], "content_fingerprint": "fp-1"}]


@pytest.mark.parametrize("vectors,fingerprints,message", [
    ([], None, "node_ids and vectors must have the same length"),
    ([[0.1]], [], "node_ids and content_fingerprints must have the same length"),
])
def test_vector_lengths_validated_before_queries(store, vectors, fingerprints, message):
    with pytest.raises(ValueError, match=message):
        store.upsert_vectors(["1"], "embedding", vectors, content_fingerprints=fingerprints)
    store.execute_query.assert_not_called()


def test_empty_vector_batch_does_not_query(store):
    store.upsert_vectors([], "embedding", [], content_fingerprints=[])
    store.execute_query.assert_not_called()


def test_legacy_null_fingerprint_snapshot_must_match_content(store):
    node_id = 1 if isinstance(store, MemgraphGraphStore) else "4:a"
    snapshot = {
        "id": node_id,
        "labels": ["__Entity__", "Person"],
        "name": "Alice",
        "description": "A",
        "text": None,
        "type": None,
    }
    expected_fp = entity_embedding_fingerprint(
        labels=["__Entity__", "Person"], name="Alice", description="A"
    )
    stale_fp = entity_embedding_fingerprint(
        labels=["__Entity__", "Person"], name="Alice", description="B"
    )

    store.execute_query = MagicMock(side_effect=[[snapshot], []])
    store.upsert_vectors([str(node_id)], "embedding", [[0.1]], content_fingerprints=[expected_fp])
    write_query, write_params = store.execute_query.call_args_list[1].args
    assert write_params["rows"][0]["legacy_input"] == snapshot
    assert "AND row.legacy_input IS NOT NULL" in write_query

    store.execute_query = MagicMock(side_effect=[[snapshot], []])
    store.upsert_vectors([str(node_id)], "embedding", [[0.1]], content_fingerprints=[stale_fp])
    _, stale_params = store.execute_query.call_args_list[1].args
    assert "legacy_input" not in stale_params["rows"][0]
