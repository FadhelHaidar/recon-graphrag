"""Unit tests for MemgraphGraphStore."""

from __future__ import annotations

import inspect
from typing import cast

import neo4j
import pytest

from recon_graphrag.communities.factory import create_community_detector
from recon_graphrag.communities.memgraph.detection import MemgraphCommunityDetector
from recon_graphrag.graphdb.base import (
    CommunityStore, GraphReadStore, GraphStore, GraphWriter, IndexStore, QueryStore, SummaryStore, VectorStore,
)
from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore, _format_tantivy_query
from recon_graphrag.graphdb.writer import CypherGraphWriter
from recon_graphrag.models.artifacts import CommunityReport
from recon_graphrag.resolution.factory import create_entity_resolver
from recon_graphrag.resolution.memgraph.resolver import MemgraphEntityResolver


class FakeRecord:
    def __init__(self, data: dict):
        self._data = data

    def __iter__(self):
        return iter(self._data.items())

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def __getitem__(self, key):
        return self._data[key]

    def __contains__(self, key):
        return key in self._data


class FakeResult:
    def __init__(self, records: list[dict]):
        self._records = [FakeRecord(r) for r in records]

    def __iter__(self):
        return iter(self._records)


class FakeSession:
    def __init__(self):
        self.queries: list[str] = []
        self.params: list[dict] = []
        self._next_result: FakeResult = FakeResult([])
        self._next_results: list[FakeResult | Exception] = []

    def run(self, query: str, parameters: dict | None = None):
        self.queries.append(query.strip())
        self.params.append(parameters or {})
        if self._next_results:
            response = self._next_results.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return self._next_result

    def begin_transaction(self):
        return FakeTransaction(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class FakeTransaction:
    """Explicit transaction over FakeSession; records commit/rollback."""

    def __init__(self, session: FakeSession):
        self._session = session
        self.committed = False
        self.rolled_back = False

    def run(self, query: str, parameters: dict | None = None):
        return self._session.run(query, parameters)

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


class FakeDriver:
    def __init__(self):
        self.session_obj = FakeSession()

    def session(self, database=None):
        return self.session_obj


@pytest.fixture
def fake_driver():
    return FakeDriver()


@pytest.fixture
def store(fake_driver):
    return MemgraphGraphStore(fake_driver, database="memgraph")


def test_execute_query_translates_result(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([{"cnt": 42}])

    result = store.execute_query("MATCH (n) RETURN count(n) AS cnt")
    assert result == [{"cnt": 42}]


def test_memgraph_store_protocols_and_service_factories(store):
    assert store.backend_name == "memgraph"
    for proto in (QueryStore, IndexStore, VectorStore, SummaryStore, CommunityStore, GraphReadStore, GraphStore):
        assert isinstance(store, proto)
    writer = CypherGraphWriter(store)
    assert isinstance(writer, GraphWriter)
    assert isinstance(create_entity_resolver(store), MemgraphEntityResolver)
    assert isinstance(create_community_detector(store), MemgraphCommunityDetector)


def test_cypher_writer_persists_with_memgraph_store(store, fake_driver):
    from recon_graphrag.models.graph import ChunkRecord, DocumentRecord, GraphDocument

    document = DocumentRecord(id="doc-1", text_hash="hash", graph_name="entity-graph", metadata={})
    chunks = [
        ChunkRecord(id="chunk-1", document_id="doc-1", text="hello world", index=0, graph_name="entity-graph", metadata={})
    ]
    graph_doc = GraphDocument(document=document, chunks=chunks, entities=[], relationships=[], evidence_links=[])
    result = CypherGraphWriter(store).write_graph_document(graph_doc)
    assert result["documents"] == 1
    assert result["chunks"] == 1


def test_create_vector_index_runs_create_query(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([])

    store.create_vector_index(
        name="entity-embeddings",
        label="__Entity__",
        embedding_property="embedding",
        dimensions=1536,
    )
    query_text = "\n".join(fake_driver.session_obj.queries)
    assert "CREATE VECTOR INDEX" in query_text
    assert "dimension: 1536" in query_text


def test_create_fulltext_index_runs_create_query(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([])

    store.create_fulltext_index(
        name="entity-names",
        label="__Entity__",
        node_properties=["name"],
    )
    query_text = "\n".join(fake_driver.session_obj.queries)
    assert "CREATE TEXT INDEX" in query_text
    assert "__Entity__" in query_text
    assert "name" in query_text


def test_upsert_vectors_runs_unwind_set(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([])

    store.upsert_vectors(
        node_ids=[1, 2],
        embedding_property="embedding",
        vectors=[[0.1, 0.2], [0.3, 0.4]],
    )
    query_text = "\n".join(fake_driver.session_obj.queries)
    assert "UNWIND $rows" in query_text
    assert "n.`embedding` = row.vector" in query_text


def test_get_unembedded_entities_selects_missing_or_stale_vectors(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([])

    store.get_unembedded_entities("g", limit=5, model_fingerprint="model-1")

    query_text = "\n".join(fake_driver.session_obj.queries)
    assert "e.embedding IS NULL" in query_text
    assert "e.embedding_content_fingerprint" in query_text
    assert "e.embedding_input_fingerprint" in query_text
    assert "e.embedding_model_fingerprint" in query_text
    assert "WHERE NOT (id(e) IN $exclude_ids)" in query_text
    assert "AND (e.embedding IS NULL" in query_text
    assert fake_driver.session_obj.params[-1]["exclude_ids"] == []
    store.get_unembedded_entities("g", limit=5, exclude_ids=[123])
    assert fake_driver.session_obj.params[-1]["exclude_ids"] == [123]


def test_upsert_vectors_records_content_and_model_fingerprints(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([])

    store.upsert_vectors(
        [1],
        "embedding",
        [[0.1]],
        content_fingerprints=["content-1"],
        model_fingerprint="model-1",
    )

    query_text = "\n".join(fake_driver.session_obj.queries)
    assert "n.embedding_content_fingerprint" in query_text
    assert "n.embedding_input_fingerprint" in query_text
    assert "n.embedding_model_fingerprint" in query_text
    assert fake_driver.session_obj.params[-1]["rows"] == [
        {"id": 1, "vector": [0.1], "content_fingerprint": "content-1"}
    ]
    assert fake_driver.session_obj.params[-1]["model_fingerprint"] == "model-1"


def test_upsert_vectors_rejects_mismatched_lengths(store):
    with pytest.raises(ValueError):
        store.upsert_vectors([1], "embedding", [])


def test_vector_search_runs_vector_procedure(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult(
        [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}]
    )

    result = store.vector_search(
        index_name="entity-embeddings",
        query_vector=[0.1, 0.2],
        k=5,
    )
    assert result == [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}]
    query_text = fake_driver.session_obj.queries[-1]
    assert "vector_search.search" in query_text


def test_community_report_vector_search_uses_memgraph_procedure(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult(
        [
            {"id": f"community:{i}", "level": 0, "score": 0.9 - i / 10}
            for i in range(3)
        ]
    )

    store.vector_search_community_reports([0.1, 0.2], "graph-a", top_k=3, level=0)

    query = fake_driver.session_obj.queries[-1]
    params = fake_driver.session_obj.params[-1]
    assert "vector_search.search" in query
    assert "c.graph_name = $graph_name" in query
    assert params["candidate_k"] == 15
    assert params["level"] == 0
    assert len(fake_driver.session_obj.queries) == 1


def test_vector_search_overfetches_when_label_filtering(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([])

    store.vector_search(
        index_name="entity-embeddings",
        query_vector=[0.1, 0.2],
        k=5,
        label="__Entity__",
    )

    query_text = fake_driver.session_obj.queries[-1]
    assert "WHERE node:`__Entity__`" in query_text
    assert fake_driver.session_obj.params[-1]["k"] == 25
    assert fake_driver.session_obj.params[-1]["top_k"] == 5


def test_vector_search_graph_filter_overfetches_and_scopes(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult(
        [{"id": i, "score": 1.0 - i / 10} for i in range(5)]
    )

    store.vector_search(
        index_name="entity-embeddings",
        query_vector=[0.1, 0.2],
        k=5,
        filters={"graph_name": "graph-a"},
    )

    query_text = fake_driver.session_obj.queries[-1]
    params = fake_driver.session_obj.params[-1]
    assert "node.graph_name = $graph_name" in query_text
    assert params["graph_name"] == "graph-a"
    assert params["k"] == 25  # over-fetch before post-filter trims to top_k
    assert params["top_k"] == 5
    assert len(fake_driver.session_obj.queries) == 1


def test_keyword_search_graph_filter_overfetches_and_scopes(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult(
        [{"id": i, "score": 1.0 - i / 10} for i in range(5)]
    )

    store.keyword_search(
        index_name="entity-names",
        query_text="Alice",
        k=5,
        filters={"graph_name": "graph-a"},
    )

    query_text = fake_driver.session_obj.queries[-1]
    params = fake_driver.session_obj.params[-1]
    assert "node.graph_name = $graph_name" in query_text
    assert params["graph_name"] == "graph-a"
    assert params["k"] == 25
    assert params["top_k"] == 5
    assert len(fake_driver.session_obj.queries) == 1


def test_keyword_search_runs_text_search_procedure(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult(
        [{"id": 1, "score": 0.9}]
    )

    result = store.keyword_search(
        index_name="entity-names",
        query_text="Alice",
        k=5,
    )
    assert result == [{"id": 1, "score": 0.9}]
    query_text = fake_driver.session_obj.queries[-1]
    assert "text_search.search" in query_text
    assert fake_driver.session_obj.params[-1]["query_text"] == '"Alice"'


def test_keyword_search_fields_natural_language_query_for_tantivy(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([])

    store.keyword_search(
        index_name="entity-names",
        query_text="Who directed Inception?",
        k=5,
    )

    assert fake_driver.session_obj.params[-1]["query_text"] == (
        '"Who" OR "directed" OR "Inception"'
    )


def test_keyword_search_handles_quoted_phrases_and_label_filter(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult([])

    store.keyword_search(
        index_name="entity-names",
        query_text='"Christopher Nolan" + Oppenheimer?',
        k=4,
        label="__Entity__",
    )

    query_text = fake_driver.session_obj.queries[-1]
    assert "WHERE node:`__Entity__`" in query_text
    assert fake_driver.session_obj.params[-1]["query_text"] == (
        '"Christopher Nolan" OR "Oppenheimer"'
    )
    assert fake_driver.session_obj.params[-1]["k"] == 20


def test_tantivy_query_falls_back_to_quoted_field_query_for_punctuation():
    assert _format_tantivy_query("???") == '"???"'


def test_tantivy_query_quotes_boolean_operator_words():
    assert _format_tantivy_query("Nolan and Murphy") == (
        '"Nolan" OR "and" OR "Murphy"'
    )


def test_keyword_search_returns_empty_when_tantivy_rejects_query(store, fake_driver):
    def raise_tantivy_error(query, parameters=None):
        fake_driver.session_obj.queries.append(query.strip())
        fake_driver.session_obj.params.append(parameters or {})
        raise RuntimeError("text_search.search: Tantivy error: Syntax Error")

    fake_driver.session_obj.run = raise_tantivy_error

    result = store.keyword_search(
        index_name="entity-names",
        query_text="Which movies were directed by Christopher Nolan and feature Cillian Murphy?",
        k=5,
    )

    assert result == []


def test_vector_search_retries_once_at_cap_when_graph_scoped_matches_starve(
    store, fake_driver
):
    first_rows = [{"id": 1, "score": 0.9}]
    wider_rows = [
        {"id": 1, "score": 0.9},
        {"id": 2, "score": 0.8},
        {"id": 3, "score": 0.7},
    ]
    fake_driver.session_obj._next_results = [
        FakeResult(first_rows),
        FakeResult(wider_rows),
    ]

    result = store.vector_search(
        index_name="entity-embeddings",
        query_vector=[0.1, 0.2],
        k=5,
        label="__Entity__",
        filters={"graph_name": "graph-a"},
    )

    assert result == wider_rows
    assert len(fake_driver.session_obj.queries) == 2
    assert fake_driver.session_obj.params[0]["k"] == 25
    assert fake_driver.session_obj.params[0]["top_k"] == 5
    assert fake_driver.session_obj.params[1]["k"] == 1000
    assert fake_driver.session_obj.params[1]["top_k"] == 1000
    assert "node:`__Entity__`" in fake_driver.session_obj.queries[1]
    assert "node.graph_name = $graph_name" in fake_driver.session_obj.queries[1]


def test_vector_search_retry_uses_best_score_and_identity_tie(store, fake_driver):
    fake_driver.session_obj._next_results = [
        FakeResult([]),
        FakeResult(
            [
                {"id": 1, "score": 0.2},
                {"id": 3, "score": 0.9},
                {"id": 1, "score": 0.7},
                {"id": 2, "score": 0.9},
            ]
        ),
    ]

    result = store.vector_search(
        index_name="entity-embeddings",
        query_vector=[0.1, 0.2],
        k=5,
        filters={"graph_name": "graph-a"},
    )

    assert result == [
        {"id": 2, "score": 0.9},
        {"id": 3, "score": 0.9},
        {"id": 1, "score": 0.7},
    ]


def test_vector_search_does_not_retry_without_graph_scope(store, fake_driver):
    result = store.vector_search(
        index_name="entity-embeddings",
        query_vector=[0.1, 0.2],
        k=5,
        label="__Entity__",
    )

    assert result == []
    assert len(fake_driver.session_obj.queries) == 1


def test_vector_search_does_not_retry_when_initial_width_reaches_cap(
    store, fake_driver
):
    result = store.vector_search(
        index_name="entity-embeddings",
        query_vector=[0.1, 0.2],
        k=200,
        filters={"graph_name": "graph-a"},
    )

    assert result == []
    assert len(fake_driver.session_obj.queries) == 1
    assert fake_driver.session_obj.params[0]["k"] == 1000
    assert fake_driver.session_obj.params[0]["top_k"] == 200


def test_vector_search_retry_error_returns_nonempty_first_round(
    store, fake_driver, caplog
):
    first_rows = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}]
    fake_driver.session_obj._next_results = [
        FakeResult(first_rows),
        neo4j.exceptions.ServiceUnavailable("driver lost"),
    ]

    with caplog.at_level("WARNING"):
        result = store.vector_search(
            index_name="entity-embeddings",
            query_vector=[0.1, 0.2],
            k=5,
            filters={"graph_name": "graph-a"},
        )

    assert result == first_rows
    assert len(fake_driver.session_obj.queries) == 2
    assert "retry failed" in caplog.text


def test_vector_search_retry_error_with_empty_first_round_propagates(
    store, fake_driver
):
    fake_driver.session_obj._next_results = [
        FakeResult([]),
        neo4j.exceptions.ServiceUnavailable("driver lost"),
    ]

    with pytest.raises(neo4j.exceptions.ServiceUnavailable, match="driver lost"):
        store.vector_search(
            index_name="entity-embeddings",
            query_vector=[0.1, 0.2],
            k=5,
            filters={"graph_name": "graph-a"},
        )


def test_vector_search_retry_propagates_unrelated_error(store, fake_driver):
    fake_driver.session_obj._next_results = [
        FakeResult([{"id": 1, "score": 0.9}]),
        TypeError("invalid query parameters"),
    ]

    with pytest.raises(TypeError, match="invalid query parameters"):
        store.vector_search(
            index_name="entity-embeddings",
            query_vector=[0.1, 0.2],
            k=5,
            filters={"graph_name": "graph-a"},
        )

    assert len(fake_driver.session_obj.queries) == 2


def test_keyword_search_retries_once_at_cap_when_graph_scoped_matches_starve(
    store, fake_driver
):
    first_rows = [{"id": 1, "score": 12.0}]
    wider_rows = [{"id": 1, "score": 12.0}, {"id": 2, "score": 8.0}]
    fake_driver.session_obj._next_results = [
        FakeResult(first_rows),
        FakeResult(wider_rows),
    ]

    result = store.keyword_search(
        index_name="entity-names",
        query_text="Alice",
        k=5,
        filters={"graph_name": "graph-a"},
    )

    assert result == wider_rows
    assert len(fake_driver.session_obj.queries) == 2
    assert fake_driver.session_obj.params[0]["k"] == 25
    assert fake_driver.session_obj.params[1]["k"] == 1000
    assert fake_driver.session_obj.params[1]["top_k"] == 1000


def test_keyword_search_retry_empty_is_authoritative(store, fake_driver):
    fake_driver.session_obj._next_results = [
        FakeResult([{"id": 1, "score": 12.0}]),
        FakeResult([]),
    ]

    result = store.keyword_search(
        index_name="entity-names",
        query_text="Alice",
        k=5,
        filters={"graph_name": "graph-a"},
    )

    assert result == []
    assert len(fake_driver.session_obj.queries) == 2


def test_keyword_search_retry_preserves_missing_tantivy_translation(
    store, fake_driver
):
    fake_driver.session_obj._next_results = [
        FakeResult([]),
        neo4j.exceptions.Neo4jError(
            "text_search.search: Tantivy error: Syntax Error"
        ),
    ]

    result = store.keyword_search(
        index_name="entity-names",
        query_text="Alice",
        k=5,
        filters={"graph_name": "graph-a"},
    )

    assert result == []
    assert len(fake_driver.session_obj.queries) == 2


def test_keyword_search_retry_propagates_unrelated_error(store, fake_driver):
    fake_driver.session_obj._next_results = [
        FakeResult([{"id": 1, "score": 12.0}]),
        RuntimeError("text_search.search: local defect"),
    ]

    with pytest.raises(RuntimeError, match="local defect"):
        store.keyword_search(
            index_name="entity-names",
            query_text="Alice",
            k=5,
            filters={"graph_name": "graph-a"},
        )

    assert len(fake_driver.session_obj.queries) == 2


def test_keyword_search_retry_driver_error_propagates_when_first_round_empty(
    store, fake_driver
):
    fake_driver.session_obj._next_results = [
        FakeResult([]),
        neo4j.exceptions.ServiceUnavailable("driver lost"),
    ]

    with pytest.raises(neo4j.exceptions.ServiceUnavailable, match="driver lost"):
        store.keyword_search(
            index_name="entity-names",
            query_text="Alice",
            k=5,
            filters={"graph_name": "graph-a"},
        )

    assert len(fake_driver.session_obj.queries) == 2


def test_keyword_search_retry_driver_error_returns_nonempty_first_round(
    store, fake_driver
):
    first_rows = [{"id": 1, "score": 12.0}, {"id": 2, "score": 8.0}]
    fake_driver.session_obj._next_results = [
        FakeResult(first_rows),
        neo4j.exceptions.Neo4jError(
            "text_search.search: Tantivy error: Syntax Error"
        ),
    ]

    result = store.keyword_search(
        index_name="entity-names",
        query_text="Alice",
        k=5,
        filters={"graph_name": "graph-a"},
    )

    assert result == first_rows
    assert len(fake_driver.session_obj.queries) == 2


def test_keyword_search_first_round_missing_tantivy_does_not_retry(
    store, fake_driver
):
    fake_driver.session_obj._next_results = [
        RuntimeError("text_search.search: Tantivy error: Syntax Error")
    ]

    result = store.keyword_search(
        index_name="entity-names",
        query_text="Alice",
        k=5,
        filters={"graph_name": "graph-a"},
    )

    assert result == []
    assert len(fake_driver.session_obj.queries) == 1


def test_community_report_search_retries_once_at_cap_when_matches_starve(
    store, fake_driver
):
    first_rows = [{"id": "community:1", "level": 0, "score": 0.9}]
    wider_rows = [
        {"id": "community:1", "level": 0, "score": 0.9},
        {"id": "community:2", "level": 0, "score": 0.8},
        {"id": "community:3", "level": 0, "score": 0.7},
    ]
    fake_driver.session_obj._next_results = [
        FakeResult(first_rows),
        FakeResult(wider_rows),
    ]

    result = store.vector_search_community_reports(
        [0.1, 0.2], "graph-a", top_k=3, level=0
    )

    assert result == wider_rows
    assert len(fake_driver.session_obj.queries) == 2
    assert fake_driver.session_obj.params[0]["candidate_k"] == 15
    assert fake_driver.session_obj.params[1]["candidate_k"] == 500
    assert fake_driver.session_obj.params[1]["top_k"] == 500
    assert fake_driver.session_obj.params[1]["level"] == 0


def test_community_report_search_retry_dedupes_by_id_and_level(store, fake_driver):
    fake_driver.session_obj._next_results = [
        FakeResult([]),
        FakeResult(
            [
                {"id": "community:1", "level": 0, "score": 0.4},
                {"id": "community:2", "level": 0, "score": 0.8},
                {"id": "community:1", "level": 1, "score": 0.8},
                {"id": "community:1", "level": 0, "score": 0.7},
            ]
        ),
    ]

    result = store.vector_search_community_reports([0.1, 0.2], "graph-a", top_k=3)

    assert result == [
        {"id": "community:1", "level": 1, "score": 0.8},
        {"id": "community:2", "level": 0, "score": 0.8},
        {"id": "community:1", "level": 0, "score": 0.7},
    ]


def test_community_report_search_does_not_retry_when_initial_width_reaches_cap(
    store, fake_driver
):
    result = store.vector_search_community_reports([0.1, 0.2], "graph-a", top_k=100)

    assert result == []
    assert len(fake_driver.session_obj.queries) == 1
    assert fake_driver.session_obj.params[0]["candidate_k"] == 500
    assert fake_driver.session_obj.params[0]["top_k"] == 100


def test_community_report_search_retry_error_returns_nonempty_first_round(
    store, fake_driver
):
    first_rows = [
        {"id": "community:1", "level": 0, "score": 0.9},
        {"id": "community:2", "level": 0, "score": 0.8},
    ]
    fake_driver.session_obj._next_results = [
        FakeResult(first_rows),
        neo4j.exceptions.ServiceUnavailable("driver lost"),
    ]

    result = store.vector_search_community_reports(
        [0.1, 0.2], "graph-a", top_k=3, level=0
    )

    assert result == first_rows
    assert len(fake_driver.session_obj.queries) == 2


def test_community_report_search_retry_propagates_unrelated_error(
    store, fake_driver
):
    fake_driver.session_obj._next_results = [
        FakeResult(
            [
                {"id": "community:1", "level": 0, "score": 0.9},
                {"id": "community:2", "level": 0, "score": 0.8},
            ]
        ),
        TypeError("invalid report parameters"),
    ]

    with pytest.raises(TypeError, match="invalid report parameters"):
        store.vector_search_community_reports(
            [0.1, 0.2], "graph-a", top_k=3, level=0
        )

    assert len(fake_driver.session_obj.queries) == 2


def test_store_community_report_sets_structured_fields(store, fake_driver):
    report = CommunityReport(
        id="report:community:1:0",
        community_id="community:1",
        level=0,
        title="Title",
        summary="Summary",
    )

    store.store_community_report(report, "graph-a")

    query = fake_driver.session_obj.queries[-1]
    params = fake_driver.session_obj.params[-1]
    assert "c.report_json" in query
    assert "c.report_status = 'success'" in query
    assert params["graph_name"] == "graph-a"
    assert params["cid"] == "community:1"
    assert params["title"] == "Title"


def test_mark_community_report_failed_sets_status(store, fake_driver):
    store.mark_community_report_failed("graph-a", "community:1", 0, "bad json")

    query = fake_driver.session_obj.queries[-1]
    params = fake_driver.session_obj.params[-1]
    assert "c.report_status = 'failed'" in query
    assert params == {
        "graph_name": "graph-a",
        "cid": "community:1",
        "level": 0,
        "error": "bad json",
        "expected_generation": None,
        "lock_token": params["lock_token"],
    }


def test_claim_and_citation_reads_are_graph_scoped(store, fake_driver):
    store.get_claims_for_entities("graph-a", ["person:alice"])
    query = fake_driver.session_obj.queries[-1]
    params = fake_driver.session_obj.params[-1]
    assert "graph_name: $graph_name" in query
    assert params["graph_name"] == "graph-a"

    store.resolve_chunk_citations("graph-a", ["chunk:1"])
    query = fake_driver.session_obj.queries[-1]
    params = fake_driver.session_obj.params[-1]
    assert "Chunk {id: cid, graph_name: $graph_name}" in query
    assert "properties(c) AS chunk_metadata" in query
    assert "properties(d) AS document_metadata" in query
    assert params == {"graph_name": "graph-a", "chunk_ids": ["chunk:1"]}


def test_local_context_uses_integer_id(store, fake_driver):
    fake_driver.session_obj._next_result = FakeResult(
        [
            {
                "title": "Alice (Person)",
                "relationships": [
                    "Person: Alice -[KNOWS]-> Person: Bob",
                    "Person: Alice -[WORKS_AT]-> Organization: Acme",
                ],
                "source_text": ["text1"],
                "score": 0.9,
            }
        ]
    )

    result = store.fetch_entity_context(
        matches=[{"id": "1", "score": 0.9}],
        mode="local",
    )
    assert len(result) == 1
    assert result[0]["title"] == "Alice (Person)"
    query_text = fake_driver.session_obj.queries[-1]
    assert "id(node) = toInteger(match.id)" in query_text


def test_validate_graph_build_runs_counts(store, fake_driver):
    def pick_result(query: str, params: dict):
        if "MATCH (e:__Entity__) RETURN count(e) AS cnt" in query:
            return FakeResult([{"cnt": 10}])
        if "MATCH (c:Chunk) RETURN count(c) AS cnt" in query:
            return FakeResult([{"cnt": 5}])
        if "FROM_CHUNK" in query:
            return FakeResult([{"cnt": 3}])
        if "MATCH (:__Entity__)-[r]->(:__Entity__)" in query:
            return FakeResult([{"cnt": 2}])
        if "MATCH (c:Community)" in query and "report_text" in query:
            return FakeResult([{"cnt": 6}])
        if "MATCH (c:Community)" in query:
            return FakeResult([{"cnt": 7}])
        if "MATCH (e:__Entity__)-[r]-(e)" in query:
            return FakeResult([{"cnt": 0}])
        return FakeResult([])

    def fake_run(query, parameters=None):
        fake_driver.session_obj.queries.append(query.strip())
        fake_driver.session_obj.params.append(parameters or {})
        return pick_result(query, parameters or {})

    fake_driver.session_obj.run = fake_run

    result = store.validate_graph_build()
    assert result["entity_count"] == 10
    assert result["chunk_count"] == 5
    assert result["evidence_link_count"] == 3
    assert result["entity_relationship_count"] == 2
    assert result["community_count"] == 7
    assert result["community_report_count"] == 6
    assert result["entity_self_loop_count"] == 0


def test_create_indexes_runs_uid_constraint(store, fake_driver):
    session = fake_driver.session_obj
    empty = FakeResult([])
    generation_constraint = FakeResult(
        [
            {
                "constraint type": "unique",
                "label": ":CommunityGeneration",
                "properties": ["graph_name"],
            }
        ]
    )

    def fake_run(query, parameters=None):
        session.queries.append(query.strip())
        session.params.append(parameters or {})
        if "SHOW CONSTRAINT INFO" in query:
            return generation_constraint
        return empty

    session.run = fake_run

    store.create_indexes(embedding_dim=1536)

    query_text = "\n".join(fake_driver.session_obj.queries)
    assert "CREATE VECTOR INDEX `entity-embeddings`" in query_text
    assert "CREATE TEXT INDEX `entity-names`" in query_text
    assert "CREATE CONSTRAINT" in query_text
    assert "c.uid IS UNIQUE" in query_text


def test_fetch_entity_context_ranks_sources_only_with_a_query_vector(store, fake_driver):
    matches = [{"id": "1", "score": 0.9}]

    store.fetch_entity_context(matches, graph_name="g")
    assert "source_score" not in fake_driver.session_obj.queries[-1]
    assert "ORDER BY chunk.id ASC" in fake_driver.session_obj.queries[-1]

    store.fetch_entity_context(
        matches, query_params={"query_vector": [1.0, 0.0]}, graph_name="g"
    )
    assert "source_score" in fake_driver.session_obj.queries[-1]
    assert fake_driver.session_obj.params[-1]["query_vector"] == [1.0, 0.0]


def test_fetch_entity_context_ranks_drift_sources_too(store, fake_driver):
    store.fetch_entity_context(
        [{"id": "1", "score": 0.9}],
        query_params={"query_vector": [1.0, 0.0]},
        mode="drift",
        graph_name="g",
    )

    assert "source_score" in fake_driver.session_obj.queries[-1]


def test_fetch_entity_context_custom_query_wins_over_ranking(store, fake_driver):
    store.fetch_entity_context(
        [{"id": "1", "score": 0.9}],
        retrieval_query="RETURN node AS context_row",
        query_params={"query_vector": [1.0, 0.0]},
        graph_name="g",
    )

    query = fake_driver.session_obj.queries[-1]
    assert "RETURN node AS context_row" in query
    assert "source_score" not in query


def test_raw_hits_below_width_skips_retry_for_vector_keyword_and_reports(store, fake_driver):
    # Entity vector search: initial_width = 25, raw_hits = 1 -> no retry.
    fake_driver.session_obj._next_results = [
        FakeResult([{"id": 1, "score": 0.9, "raw_hits": 1}]),
        FakeResult([{"id": 2, "score": 0.8}]),
    ]
    vec_rows = store.vector_search(
        index_name="entity-embeddings", query_vector=[0.1, 0.2], k=5, filters={"graph_name": "graph-a"}
    )
    assert vec_rows == [{"id": 1, "score": 0.9}]
    assert len(fake_driver.session_obj.queries) == 1

    # Entity keyword search: initial_width = 25, raw_hits = 0 -> no retry.
    fake_driver.session_obj.queries.clear()
    fake_driver.session_obj._next_results = [
        FakeResult([{"id": None, "score": None, "raw_hits": 0}]),
        FakeResult([{"id": 2, "score": 0.8}]),
    ]
    kw_rows = store.keyword_search(
        index_name="entity-names", query_text="alice", k=5, filters={"graph_name": "graph-a"}
    )
    assert kw_rows == []
    assert len(fake_driver.session_obj.queries) == 1

    # Community report search: initial_width = 15, raw_hits = 2 -> no retry.
    fake_driver.session_obj.queries.clear()
    fake_driver.session_obj._next_results = [
        FakeResult([{"id": "r1", "level": 0, "report_text": "t", "rating": 5.0, "score": 0.8, "raw_hits": 2}]),
        FakeResult([{"id": "r2", "level": 0, "report_text": "t2", "rating": 4.0, "score": 0.7}]),
    ]
    comm_rows = store.vector_search_community_reports([0.1, 0.2], "graph-a", top_k=3)
    assert comm_rows == [{"id": "r1", "level": 0, "report_text": "t", "rating": 5.0, "score": 0.8}]
    assert len(fake_driver.session_obj.queries) == 1


def test_saturated_raw_hits_with_starved_matches_still_retries(store, fake_driver):
    fake_driver.session_obj._next_results = [
        FakeResult([{"id": 1, "score": 0.9, "raw_hits": 25}]),
        FakeResult([{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}]),
    ]
    rows = store.vector_search(
        index_name="entity-embeddings", query_vector=[0.1, 0.2], k=5, filters={"graph_name": "graph-a"}
    )

    assert len(fake_driver.session_obj.queries) == 2
    assert rows == [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}]
