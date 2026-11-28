"""Tests for the Neo4j index manager and internal entity resolver."""

from typing import Any, cast

import pytest

from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.graphdb.neo4j.index_manager import IndexManager

GENERATION_CONSTRAINT = {
    "name": "community_generation_unique",
    "type": "UNIQUENESS",
    "labelsOrTypes": ["CommunityGeneration"],
    "properties": ["graph_name"],
}


class FakeGraphStore:
    def __init__(self, apoc_available=True):
        self.calls = []
        self.vector_indexes = []
        self.fulltext_indexes = []
        self.apoc_available = apoc_available

    def execute_query(self, query, parameters=None):
        self.calls.append((query.strip(), parameters or {}))
        if "SHOW CONSTRAINTS" in query:
            return [dict(GENERATION_CONSTRAINT)]
        if "apoc.version" in query and not self.apoc_available:
            raise RuntimeError("There is no procedure with the name apoc.version")
        if "apoc.version" in query:
            return [{"version": "5.0"}]
        if "apoc.refactor.mergeNodes" in query:
            return [{"merged_groups": 2}]
        if "MATCH (e:__Entity__)" in query and "elementId(e) AS node_id" in query:
            return [
                {
                    "node_id": "4:a",
                    "entity_id": "e1",
                    "graph_name": "movie-graph",
                    "resolve_value": "OpenAI",
                    "labels": ["__Entity__", "Organization"],
                    "properties": {},
                },
                {
                    "node_id": "4:b",
                    "entity_id": "e2",
                    "graph_name": "movie-graph",
                    "resolve_value": "openai",
                    "labels": ["__Entity__", "Organization"],
                    "properties": {},
                },
            ]
        return []

    def create_vector_index(self, **kwargs):
        self.vector_indexes.append(kwargs)

    def create_fulltext_index(self, **kwargs):
        self.fulltext_indexes.append(kwargs)

    def upsert_vectors(self, **kwargs):
        pass


class ExistingIndexStore(FakeGraphStore):
    def __init__(self, existing=None, inspect_error=None):
        super().__init__()
        self.existing = existing or []
        self.inspect_error = inspect_error

    def execute_query(self, query, parameters=None):
        if query.strip() == "SHOW INDEXES YIELD *":
            self.calls.append((query.strip(), parameters or {}))
            if self.inspect_error:
                raise self.inspect_error
            return self.existing
        return super().execute_query(query, parameters)


COMPATIBLE_INDEXES = [
    {
        "name": "entity-embeddings",
        "type": "VECTOR",
        "labelsOrTypes": ["__Entity__"],
        "properties": ["embedding"],
        "options": {
            "indexConfig": {
                "vector.dimensions": 42,
                "vector.similarity_function": "cosine",
            }
        },
    },
    {
        "name": "entity-names",
        "type": "FULLTEXT",
        "labelsOrTypes": ["__Entity__"],
        "properties": ["name"],
    },
    {
        "name": "community-report-embeddings",
        "type": "VECTOR",
        "labelsOrTypes": ["Community"],
        "properties": ["report_embedding"],
        "options": {
            "indexConfig": {
                "vector.dimensions": 42,
                "vector.similarity_function": "cosine",
            }
        },
    },
]


def test_create_indexes_reuses_compatible_existing_indexes():
    store = ExistingIndexStore(COMPATIBLE_INDEXES)
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    manager.create_indexes()

    assert store.vector_indexes == []
    assert store.fulltext_indexes == []


def test_create_indexes_never_drops_existing_indexes():
    store = ExistingIndexStore(COMPATIBLE_INDEXES)
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    manager.create_indexes()

    assert not any("DROP INDEX" in query for query, _ in store.calls)


def test_create_indexes_raises_on_incompatible_definition():
    incompatible = [dict(COMPATIBLE_INDEXES[0])]
    incompatible[0]["options"] = {
        "indexConfig": {
            "vector.dimensions": 99,
            "vector.similarity_function": "cosine",
        }
    }
    store = ExistingIndexStore(incompatible)
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    with pytest.raises(ValueError) as excinfo:
        manager.create_indexes()

    message = str(excinfo.value)
    assert "entity-embeddings" in message
    assert "dimensions=99" in message
    assert not any("DROP INDEX" in query for query, _ in store.calls)


def test_create_indexes_stops_when_inspection_fails():
    store = ExistingIndexStore(inspect_error=RuntimeError("SHOW INDEXES unsupported"))
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    with pytest.raises(RuntimeError, match="Cannot verify existing Neo4j indexes"):
        manager.create_indexes()

    assert store.vector_indexes == []
    assert not any("DROP INDEX" in query for query, _ in store.calls)


def test_index_manager_create_indexes_uses_graph_store_methods():
    store = FakeGraphStore()
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    manager.create_indexes()

    assert len(store.vector_indexes) == 2
    assert store.vector_indexes[0]["dimensions"] == 42
    assert store.fulltext_indexes == [
        {
            "name": "entity-names",
            "label": "__Entity__",
            "node_properties": ["name"],
        }
    ]
    constraint_calls = [call for call in store.calls if "CREATE CONSTRAINT" in call[0]]
    assert len(constraint_calls) == 6
    assert "(c.graph_name, c.level, c.id) IS UNIQUE" in constraint_calls[0][0]
    # Community publication: graph-scoped generation uniqueness.
    assert any(
        "community_generation_unique" in query
        and "REQUIRE g.graph_name IS UNIQUE" in query
        for query, _ in constraint_calls
    )
    # F8: per-label uid uniqueness for Document/Chunk/__Entity__/Claim.
    assert sum("REQUIRE n.uid IS UNIQUE" in c[0] for c in constraint_calls) == 4


@pytest.mark.asyncio
async def test_index_manager_resolve_entities_normalized_forwards_graph_name():
    store = FakeGraphStore(apoc_available=True)
    manager = IndexManager(cast(GraphStore, store))

    result = await manager.resolve_entities_normalized(
        graph_name="movie-graph",
        dry_run=True,
    )

    assert result["strategy"] == "normalized"
    assert result["merged_groups"] == 1
    load_call = next(
        call
        for call in store.calls
        if "MATCH (e:__Entity__)" in call[0] and "elementId(e) AS node_id" in call[0]
    )
    assert load_call[1]["graph_name"] == "movie-graph"


@pytest.mark.asyncio
async def test_index_manager_resolve_entities_hybrid_uses_embedder():
    store = FakeGraphStore(apoc_available=True)
    embedder = cast(Any, object())
    manager = IndexManager(cast(GraphStore, store), embedder=embedder)
    captured = {}

    class CapturingResolver:
        def __init__(self, graph_store):
            self.graph_store = graph_store

        async def resolve_hybrid(self, **kwargs):
            captured["kwargs"] = kwargs
            return {"strategy": "hybrid"}

    import recon_graphrag.graphdb.neo4j.index_manager as im

    original_resolver = im._Neo4jEntityResolver
    im._Neo4jEntityResolver = CapturingResolver
    try:
        await manager.resolve_entities_hybrid(
            graph_name="movie-graph",
            dry_run=True,
        )
    finally:
        im._Neo4jEntityResolver = original_resolver

    assert captured["kwargs"]["embedder"] is embedder


def test_create_indexes_adds_the_generation_constraint():
    store = FakeGraphStore()
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    manager.create_indexes()

    assert any(
        "CREATE CONSTRAINT community_generation_unique IF NOT EXISTS" in query
        and "FOR (g:CommunityGeneration)" in query
        and "REQUIRE g.graph_name IS UNIQUE" in query
        for query, _ in store.calls
    )


def test_create_indexes_is_idempotent_for_the_generation_constraint():
    store = FakeGraphStore()
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    manager.create_indexes()
    manager.create_indexes()

    generation_creates = [
        query
        for query, _ in store.calls
        if "CREATE CONSTRAINT community_generation_unique" in query
    ]
    assert len(generation_creates) == 2


def test_create_indexes_fails_closed_when_the_generation_constraint_is_missing():
    class MissingConstraintStore(FakeGraphStore):
        def execute_query(self, query, parameters=None):
            if "SHOW CONSTRAINTS" in query:
                self.calls.append((query.strip(), parameters or {}))
                return []
            return super().execute_query(query, parameters)

    store = MissingConstraintStore()
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    with pytest.raises(RuntimeError, match="is missing"):
        manager.create_indexes()


def test_create_indexes_rejects_an_incompatible_generation_constraint():
    class IncompatibleConstraintStore(FakeGraphStore):
        def execute_query(self, query, parameters=None):
            if "SHOW CONSTRAINTS" in query:
                self.calls.append((query.strip(), parameters or {}))
                return [dict(GENERATION_CONSTRAINT, properties=["token"])]
            return super().execute_query(query, parameters)

    store = IncompatibleConstraintStore()
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    with pytest.raises(RuntimeError, match="incompatible definition"):
        manager.create_indexes()


def test_drop_indexes_keeps_the_generation_constraint():
    store = FakeGraphStore()
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    manager._drop_indexes()

    assert not any("DROP CONSTRAINT" in query for query, _ in store.calls)
