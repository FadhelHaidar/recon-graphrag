from recon_graphrag.graphdb.store_base import (
    BaseGraphStore,
    _dedupe_search_rows,
    _should_expand_search,
)
from recon_graphrag.models.artifacts import CommunityReport


class FakeBaseStore(BaseGraphStore):
    def __init__(self):
        self.calls = []

    def execute_query(self, query: str, parameters: dict | None = None):
        self.calls.append((query.strip(), parameters or {}))
        return []


def test_should_expand_search_requires_graph_scope():
    rows = [{"id": "a", "score": 1.0}]

    assert not _should_expand_search(
        rows,
        target=2,
        initial_width=10,
        cap=1000,
        key_fields=("id",),
        graph_scoped=False,
    )
    assert _should_expand_search(
        rows,
        target=2,
        initial_width=10,
        cap=1000,
        key_fields=("id",),
        graph_scoped=True,
    )


def test_should_expand_search_needs_room_below_the_cap():
    rows = []

    assert not _should_expand_search(
        rows,
        target=2,
        initial_width=0,
        cap=1000,
        key_fields=("id",),
        graph_scoped=True,
    )
    assert not _should_expand_search(
        rows,
        target=2,
        initial_width=1000,
        cap=1000,
        key_fields=("id",),
        graph_scoped=True,
    )


def test_should_expand_search_counts_distinct_report_keys():
    rows = [
        {"id": "community:1", "level": 0, "score": 1.0},
        {"id": "community:1", "level": 0, "score": 0.5},
        {"id": "community:1", "level": 1, "score": 0.4},
    ]

    assert _should_expand_search(
        rows,
        target=3,
        initial_width=15,
        cap=500,
        key_fields=("id", "level"),
        graph_scoped=True,
    )


def test_dedupe_search_rows_keeps_best_score_then_identity_tie():
    rows = [
        {"id": "a", "score": 0.2},
        {"id": "c", "score": 0.9},
        {"id": "a", "score": 0.7},
        {"id": "b", "score": 0.9},
    ]

    assert _dedupe_search_rows(rows, ("id",)) == [
        {"id": "b", "score": 0.9},
        {"id": "c", "score": 0.9},
        {"id": "a", "score": 0.7},
    ]


def test_base_store_relationship_count_traverses_each_relationship_once():
    store = FakeBaseStore()

    store.get_relationship_count()

    query, params = store.calls[-1]
    # An undirected pattern returns each stored relationship once per direction,
    # so it counts an entity self-loop twice.
    assert "MATCH (:__Entity__)-[r]->(:__Entity__) RETURN count(r) AS cnt" in query
    assert params == {}


def test_base_store_get_community_stats_uses_shared_result_shape():
    store = FakeBaseStore()

    store.get_community_stats("graph-a")

    query, params = store.calls[-1]
    assert "c.id AS community_id" in query
    assert "child_community_count" in query
    assert params == {"graph_name": "graph-a"}


def test_base_store_get_communities_reads_level_scope():
    store = FakeBaseStore()

    store.get_communities("graph-a", level=1)

    query, params = store.calls[-1]
    assert "MATCH (c:`Community` {graph_name: $graph_name, level: $level})" in query
    assert "child_community_count" in query
    assert params == {"graph_name": "graph-a", "level": 1}


def test_base_store_store_community_report_sets_structured_fields():
    store = FakeBaseStore()
    report = CommunityReport(
        id="report:community:1:0",
        community_id="community:1",
        level=0,
        title="Title",
        summary="Summary",
    )

    store.store_community_report(report, "graph-a")

    query, params = store.calls[-1]
    assert "c.report_json" in query
    assert "c.report_status = 'success'" in query
    assert params["graph_name"] == "graph-a"
    assert params["cid"] == "community:1"
    assert params["title"] == "Title"


def test_base_store_mark_community_report_failed_sets_status():
    store = FakeBaseStore()

    store.mark_community_report_failed("graph-a", "community:1", 0, "bad json")

    query, params = store.calls[-1]
    assert "c.report_status = 'failed'" in query
    assert params == {
        "graph_name": "graph-a",
        "cid": "community:1",
        "level": 0,
        "error": "bad json",
        "expected_generation": None,
        "lock_token": params["lock_token"],
    }


def test_base_store_claim_and_citation_reads_are_graph_scoped():
    store = FakeBaseStore()

    store.get_claims_for_entities("graph-a", ["person:alice"])
    query, params = store.calls[-1]
    assert "graph_name: $graph_name" in query
    assert params["graph_name"] == "graph-a"

    store.resolve_chunk_citations("graph-a", ["chunk:1"])
    query, params = store.calls[-1]
    assert "Chunk {id: cid, graph_name: $graph_name}" in query
    assert "properties(c) AS chunk_metadata" in query
    assert "properties(d) AS document_metadata" in query
    assert params == {"graph_name": "graph-a", "chunk_ids": ["chunk:1"]}


def test_community_vector_upsert_is_graph_and_level_scoped():
    from recon_graphrag.models.text import report_embedding_fingerprint

    store = FakeBaseStore()
    pair = {
        "id": "community:1",
        "level": 2,
        "title": "Title",
        "report_text": "Body",
        "generation": "gen-1",
        "embedding_revision": 0,
        "content_fingerprint": report_embedding_fingerprint("Title", "Body"),
        "vector": [0.1, 0.2],
        "new_embedding_revision": 1,
    }
    store.upsert_community_report_vectors("graph-a", [pair], model_fingerprint="m1")

    query, params = store.calls[-1]
    assert "graph_name: $graph_name" in query
    assert "level: pair.level" in query
    assert params["graph_name"] == "graph-a"
    assert params["pairs"] == [pair]


def test_base_store_graph_scoped_backfill_and_validation_use_graph_name():
    store = FakeBaseStore()

    store.backfill_descriptions("graph-a")
    query, params = store.calls[-1]
    assert "MATCH (e:__Entity__ {graph_name: $graph_name})" in query
    assert "SET e.description = ''" in query
    assert params == {"graph_name": "graph-a"}

    store.calls.clear()
    counts = store.validate_graph_build("graph-b")
    assert set(counts) == {
        "entity_count",
        "chunk_count",
        "evidence_link_count",
        "entity_relationship_count",
    }
    assert len(store.calls) == 4
    for query, params in store.calls:
        assert "graph_name: $graph_name" in query
        assert params == {"graph_name": "graph-b"}
