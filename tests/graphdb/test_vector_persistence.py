"""Inspect vector write parameters; live backend tests own Cypher semantics."""

from unittest.mock import MagicMock

import pytest

from recon_graphrag.entity_text import (
    entity_embedding_fingerprint,
    text_fingerprint,
)
from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore
from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore


@pytest.fixture(params=[Neo4jGraphStore, MemgraphGraphStore], ids=["neo4j", "memgraph"])
def store(request):
    store = request.param(None)
    store.execute_query = MagicMock(return_value=[])
    return store


@pytest.mark.parametrize("matches", [True, False])
def test_null_expected_snapshot_attached_only_for_matching_text(store, matches):
    snapshot = {"id": "1", "labels": ["Person"], "name": None, "description": "Alice"}
    fingerprint = entity_embedding_fingerprint(labels=["Person"], name=None, description="Alice")
    store.execute_query.side_effect = [[snapshot], []]
    supplied = fingerprint if matches else "stale"
    store.upsert_vectors(["1"], "embedding", [[0.1]], content_fingerprints=[supplied], model_fingerprint="model")
    read, write = store.execute_query.call_args_list
    assert read.args[1] == {"node_ids": ["1"]}
    assert "n.embedding_input_fingerprint IS NULL" in read.args[0]
    row = {"id": "1", "vector": [0.1], "content_fingerprint": supplied}
    if matches:
        row["legacy_input"] = snapshot
    assert write.args[1]["rows"] == [row]
    assert write.args[1]["model_fingerprint"] == "model"


@pytest.mark.parametrize("model", [None, "supplied-model"])
def test_legacy_vector_parameters_clear_unknown_certification(store, model):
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
    assert "n.embedding_input_fingerprint + ''" not in query
    assert "WITH n, row\n            CALL db.create.setNodeVectorProperty" in query


def test_memgraph_upsert_vectors_coerces_integer_node_ids(store):
    if not isinstance(store, MemgraphGraphStore):
        pytest.skip("Memgraph-specific id coercion")
    snapshot = {"id": 1, "labels": ["Person"], "name": None, "description": "Alice"}
    fingerprint = entity_embedding_fingerprint(
        labels=["Person"], name=None, description="Alice"
    )
    store.execute_query.side_effect = [[snapshot], []]

    store.upsert_vectors(
        ["1"],
        "embedding",
        [[0.1]],
        content_fingerprints=[fingerprint],
        model_fingerprint="model",
    )

    read, write = store.execute_query.call_args_list
    assert "WHERE id(n) IN [nid IN $node_ids | toInteger(nid)]" in read.args[0]
    assert "WHERE id(n) = toInteger(row.id)" in write.args[0]
    assert write.args[1]["rows"][0]["legacy_input"] == snapshot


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


def test_legacy_entity_with_own_text_property_certifies_entity_fingerprint(store):
    """An entity may keep a ``text`` property; only a Chunk label means chunk."""
    snapshot = {
        "id": "1",
        "labels": ["__Entity__", "Person"],
        "name": "Alice",
        "description": "Alice leads Acme.",
        "text": "free-form note",
        "type": "Person",
    }
    fingerprint = entity_embedding_fingerprint(
        labels=["__Entity__", "Person"],
        name="Alice",
        description="Alice leads Acme.",
        entity_type="Person",
    )
    store.execute_query.side_effect = [[snapshot], []]

    store.upsert_vectors(
        ["1"],
        "embedding",
        [[0.1]],
        content_fingerprints=[fingerprint],
        model_fingerprint="model",
    )

    read, write = store.execute_query.call_args_list
    row = {"id": "1", "vector": [0.1], "content_fingerprint": fingerprint}
    row["legacy_input"] = snapshot
    assert write.args[1]["rows"] == [row]


def test_legacy_chunk_attaches_the_text_it_was_built_from(store):
    snapshot = {
        "id": "1",
        "labels": ["Chunk"],
        "name": None,
        "description": None,
        "text": "hello",
        "type": None,
    }
    fingerprint = text_fingerprint("hello")
    store.execute_query.side_effect = [[snapshot], []]

    store.upsert_vectors(
        ["1"],
        "embedding",
        [[0.1]],
        content_fingerprints=[fingerprint],
        model_fingerprint="model",
    )

    read, write = store.execute_query.call_args_list
    row = {"id": "1", "vector": [0.1], "content_fingerprint": fingerprint}
    row["legacy_chunk_text"] = "hello"
    assert write.args[1]["rows"] == [row]


def test_legacy_entity_fingerprint_uses_the_recorded_type(store):
    """A retained label must not outrank the recorded entity type."""
    snapshot = {
        "id": "1",
        "labels": ["__Entity__", "Organization", "Person"],
        "name": "Alice",
        "description": "Alice leads Acme.",
        "text": None,
        "type": "Person",
    }
    fingerprint = entity_embedding_fingerprint(
        labels=["__Entity__", "Person"],
        name="Alice",
        description="Alice leads Acme.",
        entity_type="Person",
    )
    store.execute_query.side_effect = [[snapshot], []]

    store.upsert_vectors(
        ["1"],
        "embedding",
        [[0.1]],
        content_fingerprints=[fingerprint],
        model_fingerprint="model",
    )

    read, write = store.execute_query.call_args_list
    row = {"id": "1", "vector": [0.1], "content_fingerprint": fingerprint}
    row["legacy_input"] = snapshot
    assert write.args[1]["rows"] == [row]


def test_legacy_entity_write_rechecks_null_safe_type(store):
    store.upsert_vectors(["1"], "embedding", [[0.1]])
    query = store.execute_query.call_args.args[0]
    assert "n.type = row.legacy_input.type" in query
    assert "n.type IS NULL AND row.legacy_input.type IS NULL" in query
