"""Tests for the Neo4j index manager: index reuse, constraints, uid preflight and backfill."""

from typing import cast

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
    """Fake Neo4j store for index inspection, uid setup, and constraint checks."""

    def __init__(self, constraint_error=None, pending_backfill=0):
        self.calls = []
        self.vector_indexes = []
        self.fulltext_indexes = []
        self.duplicates: dict[str, list[dict]] = {}
        self.constraint_error = constraint_error
        self.pending_backfill = pending_backfill

    def execute_query(self, query, parameters=None):
        self.calls.append((query.strip(), parameters or {}))
        if "SHOW CONSTRAINTS" in query:
            return [dict(GENERATION_CONSTRAINT)]
        if "duplicates > 1" in query and "count(*) AS duplicates" in query:
            label = query.split("MATCH (n:")[-1].split(")")[0]
            return self.duplicates.get(label, [])
        if "RETURN count(n) AS backfilled" in query:
            return [{"backfilled": self.pending_backfill}]
        if self.constraint_error and "n.uid IS UNIQUE" in query:
            raise self.constraint_error
        return []

    def create_vector_index(self, **kwargs):
        self.vector_indexes.append(kwargs)

    def create_fulltext_index(self, **kwargs):
        self.fulltext_indexes.append(kwargs)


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


def _make_manager(**kwargs) -> tuple[IndexManager, FakeGraphStore]:
    store = FakeGraphStore(
        pending_backfill=kwargs.pop("pending_backfill", 0),
        constraint_error=kwargs.pop("constraint_error", None),
    )
    if "duplicates" in kwargs:
        store.duplicates = kwargs.pop("duplicates")
    assert not kwargs
    return IndexManager(cast(GraphStore, store), embedding_dim=42), store


# --- Vector and fulltext index reuse ---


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
    assert sum("REQUIRE n.uid IS UNIQUE" in c[0] for c in constraint_calls) == 4


# --- Generation constraint ---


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


# --- uid constraints, preflight, and backfill ---


def test_create_indexes_preflights_then_backfills_then_constrains():
    manager, store = _make_manager(pending_backfill=3)
    manager.create_indexes()

    for label in ("Document", "Chunk", "__Entity__", "Claim"):
        sequence = [
            c[0]
            for c in store.calls
            if f"(n:{label})" in c[0] and "Community" not in c[0]
        ]
        assert len(sequence) == 3, sequence
        assert "duplicates > 1" in sequence[0]
        assert "WHERE n.uid IS NULL" in sequence[1]
        assert "REQUIRE n.uid IS UNIQUE" in sequence[2]


def test_create_indexes_creates_three_uid_constraints_and_community():
    manager, store = _make_manager()
    manager.create_indexes()

    uid_calls = [
        q for q, _ in store.calls if "CREATE CONSTRAINT" in q and "uid IS UNIQUE" in q
    ]
    assert len(uid_calls) == 4
    for label in ("Document", "Chunk", "__Entity__", "Claim"):
        assert any(f"(n:{label})" in c and "IF NOT EXISTS" in c for c in uid_calls)
    community = [
        q
        for q, _ in store.calls
        if "CREATE CONSTRAINT" in q and "IS UNIQUE" in q and "uid" not in q
    ]
    assert len(community) == 2
    assert any("(c.graph_name, c.level, c.id) IS UNIQUE" in q for q in community)
    assert any(
        "FOR (g:CommunityGeneration)" in q
        and "REQUIRE g.graph_name IS UNIQUE" in q
        for q in community
    )


def test_create_indexes_backfills_missing_uid():
    manager, store = _make_manager(pending_backfill=7)
    manager.create_indexes()

    backfills = [c for c in store.calls if "RETURN count(n) AS backfilled" in c[0]]
    assert len(backfills) == 4
    for query, _ in backfills:
        assert "SET n.uid = toString(size(n.graph_name))" in query


@pytest.mark.asyncio
async def test_preflight_duplicate_identity_raises_with_diagnostics():
    manager, _ = _make_manager(
        duplicates={
            "__Entity__": [{"graph_name": "movie-graph", "id": "dup", "duplicates": 2}]
        }
    )

    with pytest.raises(ValueError) as excinfo:
        manager.create_indexes()

    message = str(excinfo.value)
    assert "__Entity__" in message
    assert "movie-graph" in message
    assert "dup" in message
    assert "2" in message


def test_constraint_errors_propagate_with_context():
    manager, _ = _make_manager(constraint_error=RuntimeError("Unable to acquire lock"))

    with pytest.raises(RuntimeError, match="Unable to acquire lock"):
        manager.create_indexes()


def test_unexpected_preflight_error_propagates():
    manager, store = _make_manager()

    def raise_host_error(query, parameters=None):
        if "SHOW CONSTRAINTS" in query:
            return [dict(GENERATION_CONSTRAINT)]
        if "duplicates > 1" in query:
            raise RuntimeError("connection reset by peer")
        return []

    store.execute_query = raise_host_error

    with pytest.raises(RuntimeError, match="connection reset by peer"):
        manager.create_indexes()


# --- Teardown and property indexes ---


def test_drop_indexes_keeps_the_generation_constraint():
    store = FakeGraphStore()
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    manager._drop_indexes()

    assert not any("DROP CONSTRAINT" in query for query, _ in store.calls)


def test_create_indexes_creates_composite_property_indexes():
    store = FakeGraphStore()
    manager = IndexManager(cast(GraphStore, store), embedding_dim=42)

    manager.create_indexes()

    prop_index_queries = [query for query, _ in store.calls if query.startswith("CREATE INDEX ")]
    assert prop_index_queries == [
        "CREATE INDEX chunk_graph_id_idx IF NOT EXISTS FOR (c:Chunk) ON (c.graph_name, c.id)",
        "CREATE INDEX entity_graph_id_idx IF NOT EXISTS FOR (e:__Entity__) ON (e.graph_name, e.id)",
        "CREATE INDEX entity_graph_canonical_idx IF NOT EXISTS FOR (e:__Entity__) ON (e.graph_name, e.canonical_key)",
        "CREATE INDEX entity_graph_hrid_idx IF NOT EXISTS FOR (e:__Entity__) ON (e.graph_name, e.human_readable_id)",
        "CREATE INDEX claim_graph_id_idx IF NOT EXISTS FOR (c:Claim) ON (c.graph_name, c.id)",
        "CREATE INDEX community_graph_level_idx IF NOT EXISTS FOR (c:Community) ON (c.graph_name, c.level)",
    ]
