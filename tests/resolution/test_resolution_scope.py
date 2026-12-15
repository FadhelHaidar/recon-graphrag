"""Resolvers check incident graph ownership before either backend mutates data."""

from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest  # pyright: ignore[reportMissingImports]

from recon_graphrag.resolution.base import preflight_merge_ownership
from recon_graphrag.resolution.memgraph.resolver import (
    MemgraphEntityResolver as _MemgraphEntityResolver,
)
from recon_graphrag.resolution.neo4j.resolver import Neo4jEntityResolver as _Neo4jEntityResolver
from tests.resolution.test_resolution_provenance import group


def _membership_rows(entities):
    return [
        {
            "node_id": entity.node_id,
            "props": {
                **entity.properties,
                "id": entity.entity_id,
                "graph_name": entity.graph_name,
            },
        }
        for entity in entities
    ]


def _install_transaction(store):
    @contextmanager
    def transaction():
        yield store

    store._transaction = transaction


@pytest.mark.parametrize("resolver_type", [_Neo4jEntityResolver, _MemgraphEntityResolver])
@pytest.mark.parametrize("recorded_type,expected", [("Organization", "Organization"), (None, "Person"), ("", "Person")])
def test_load_entities_prefers_recorded_type(resolver_type, recorded_type, expected):
    store = MagicMock()
    store.execute_query.return_value = [{
        "labels": ["__Entity__", "Person", "Organization"],
        "properties": {"type": recorded_type}, "resolve_value": "Acme",
    }]
    assert resolver_type(store)._load_entities("g", "name")[0].domain_label == expected


@pytest.mark.parametrize("resolver_type", [_Neo4jEntityResolver, _MemgraphEntityResolver])
@pytest.mark.parametrize("edge_graph,target_graph,rel_type,source_labels,target_labels,allowed", [
    (None, "g:1", "KNOWS", ["__Entity__"], ["__Entity__"], False),
    ("foreign", "g:1", "KNOWS", ["__Entity__"], ["__Entity__"], False),
    ("g:1", "foreign", "KNOWS", ["__Entity__"], ["__Entity__"], False),
    (None, "g:1", "FROM_CHUNK", ["Chunk"], ["__Entity__"], True),
    (None, "g:1", "SUBJECT_OF", ["Claim"], ["__Entity__"], True),
    (None, "g:1", "IN_COMMUNITY", ["__Entity__"], ["Community"], True),
    (None, "g:1", "FROM_CHUNK", ["__Entity__"], ["__Entity__"], False),
    ("foreign", "g:1", "FROM_CHUNK", ["Chunk"], ["__Entity__"], False),
])
def test_incident_scope_checked_before_mutation(resolver_type, edge_graph, target_graph, rel_type, source_labels, target_labels, allowed):
    store = MagicMock()
    _install_transaction(store)
    row = {"source_graph": "g:1", "target_graph": target_graph, "scope_type": rel_type,
           "source_labels": source_labels, "target_labels": target_labels, "relationship_graph": edge_graph}

    def execute(query, params):
        if "RETURN id(n) AS node_id, properties(n) AS props" in query:
            return _membership_rows(group())
        if "AS scope_type" in query:
            return [row]
        return []

    store.execute_query.side_effect = execute
    if allowed:
        preflight_merge_ownership(store, [group()], "id")
    else:
        with pytest.raises(ValueError, match="foreign or unscoped"):
            resolver_type(store)._merge_groups([group()], "name")
    assert all("SET " not in call.args[0] and "DELETE " not in call.args[0] for call in store.execute_query.call_args_list)


@pytest.mark.parametrize("resolver_type", [_Neo4jEntityResolver, _MemgraphEntityResolver])
def test_all_groups_are_scope_checked_before_first_merge(resolver_type):
    from copy import deepcopy

    first = group()
    second = deepcopy(first)
    for entity in second:
        entity.node_id += 10
    store = MagicMock()
    _install_transaction(store)

    def execute(query, params):
        if "AS scope_type" in query and params["node_ids"] == [11, 12]:
            return [{"source_graph": "g:1", "target_graph": "g:1",
                     "source_labels": ["__Entity__"], "target_labels": ["__Entity__"],
                     "scope_type": "KNOWS", "relationship_graph": None}]
        return []

    store.execute_query.side_effect = execute
    with pytest.raises(ValueError, match="foreign or unscoped"):
        resolver_type(store)._merge_groups([first, second], "name")
    assert all("SET " not in call.args[0] and "DELETE " not in call.args[0] for call in store.execute_query.call_args_list)
