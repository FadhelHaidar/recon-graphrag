"""Unified generation-certified community report writes and freshness selection."""

from recon_graphrag.graphdb.store_base import BaseGraphStore
from recon_graphrag.models.artifacts import CommunityReport, report_to_text
from recon_graphrag.models.text import report_embedding_fingerprint

LOCK_PROPERTY = "`__recon_community_write_lock`"
VECTOR_PAIR = {
    "id": "community:1",
    "level": 0,
    "title": "Title",
    "report_text": "Title\nCommunity community:1 (level 0)",
    "generation": "generation-a",
    "embedding_revision": 4,
    "content_fingerprint": report_embedding_fingerprint("Title", "Title\nCommunity community:1 (level 0)"),
    "vector": [0.1, 0.2],
    "new_embedding_revision": 5,
}


class RecordingStore(BaseGraphStore):
    def __init__(self, results=None):
        self.calls = []
        self.results = list(results or [])

    def execute_query(self, query: str, parameters: dict | None = None):
        self.calls.append((query.strip(), parameters or {}))
        return self.results.pop(0) if self.results else []


def _report(
    *,
    title: str = "Title",
    summary: str = "Summary",
    community_id: str = "community:1",
    level: int = 0,
) -> CommunityReport:
    return CommunityReport(
        id=f"report:{community_id}:{level}",
        community_id=community_id,
        level=level,
        title=title,
        summary=summary,
    )


def test_report_write_locks_and_preserves_exact_text_vector():
    store = RecordingStore([[{"written": 1}]])
    report = _report()
    assert store.store_community_report(report, "graph-a") is True

    query, params = store.calls[-1]
    lock_set = f"SET c.{LOCK_PROPERTY} = $lock_token"
    lock_cleared = f"SET c.{LOCK_PROPERTY} = NULL"
    assert lock_set in query and lock_cleared in query
    assert query.index(lock_set) < query.index("AS same_text") < query.index(lock_cleared)
    assert "c.report_embedding_input_fingerprint = $report_text_fingerprint" in query
    assert "WHEN same_text THEN previous_vector ELSE NULL" in query
    assert "WHEN same_text THEN previous_content ELSE NULL" in query
    assert "WHEN same_text THEN previous_model ELSE NULL" in query
    assert "WHEN same_text THEN previous_error ELSE NULL" in query
    assert "RETURN sum(CASE WHEN accepted THEN 1 ELSE 0 END) AS written" in query
    assert "$expected_generation IS NULL OR c.generation = $expected_generation" in query
    assert params["expected_generation"] is None
    assert params["lock_token"]
    stored_text = report_to_text(report)
    assert params["report_text"] == stored_text
    assert "c.summary = $summary" in query
    assert params["summary"] == "Summary"
    assert params["report_text_fingerprint"] == report_embedding_fingerprint(report.title, stored_text)

    empty_summary_store = RecordingStore([[{"written": 1}]])
    assert empty_summary_store.store_community_report(_report(summary=""), "graph-a") is True
    assert empty_summary_store.calls[-1][1]["summary"] == ""


def test_report_write_guards_generation_and_returns_rejection():
    store = RecordingStore([[{"written": 1}]])
    report = _report()
    assert store.store_community_report(report, "graph-a", expected_generation="generation-a") is True
    query, params = store.calls[-1]
    assert params["expected_generation"] == "generation-a"
    assert "c.generation = $expected_generation" in query

    rejected = RecordingStore()
    assert rejected.store_community_report(report, "graph-a", expected_generation="generation-a") is False


def test_report_failure_mark_uses_expected_generation():
    store = RecordingStore([[{"written": 1}]])
    assert (
        store.mark_community_report_failed("graph-a", "community:1", 0, "bad json", expected_generation="generation-a")
        is True
    )
    query, params = store.calls[-1]
    assert LOCK_PROPERTY in query
    assert "$expected_generation IS NULL OR c.generation = $expected_generation" in query
    assert "SET c.report_status = 'failed'" in query
    assert params == {
        "graph_name": "graph-a",
        "cid": "community:1",
        "level": 0,
        "error": "bad json",
        "expected_generation": "generation-a",
        "lock_token": params["lock_token"],
    }
    assert RecordingStore().mark_community_report_failed("graph-a", "community:1", 0, "bad json", expected_generation="g") is False


def test_get_community_generations_returns_observed_values():
    store = RecordingStore([[{"generation": "generation-a"}, {"generation": None}]])
    assert store.get_community_generations("graph-a", level=2) == ["generation-a", None]
    query, params = store.calls[-1]
    assert "RETURN DISTINCT c.generation AS generation" in query
    assert "ORDER BY generation" in query
    assert params == {"graph_name": "graph-a", "level": 2}


def test_selection_excludes_before_limit_and_returns_snapshot():
    row = {
        "id": "community:1",
        "level": 0,
        "report_text": "Title\nCommunity community:1 (level 0)",
        "title": "Title",
        "generation": "generation-a",
        "embedding_revision": 4,
    }
    store = RecordingStore([[row]])
    result = store.get_unembedded_community_reports(
        "graph-a",
        limit=7,
        model_fingerprint="model-a",
        exclude_keys=[{"id": "community:1", "level": 0}, {"id": "community:9", "level": 2}],
    )
    assert result == [row]
    query, params = store.calls[-1]
    assert params == {
        "graph_name": "graph-a",
        "limit": 7,
        "model_fingerprint": "model-a",
        "exclude_key_strings": ["0:community:1", "2:community:9"],
        "expected_generation": None,
    }
    assert "NOT ((toString(c.level) + ':' + c.id) IN $exclude_key_strings)" in query
    assert query.index("$exclude_key_strings") < query.index("LIMIT $limit")
    assert "ORDER BY c.level, c.id" in query
    assert "c.generation AS generation" in query
    assert "c.report_embedding_revision AS embedding_revision" in query
    assert "$expected_generation IS NULL OR c.generation = $expected_generation" in query


def test_vector_upsert_checks_snapshot_fields_and_rejects_mismatched_certificate():
    store = RecordingStore([[{"updated_count": 1}]])
    assert store.upsert_community_report_vectors("graph-a", [VECTOR_PAIR], model_fingerprint="model-a") == 1
    query, params = store.calls[-1]
    assert LOCK_PROPERTY in query
    assert query.index(f"SET c.{LOCK_PROPERTY} = NULL") < query.index("FOREACH")
    assert "pair.generation IS NOT NULL" in query
    assert "coalesce(c.title, '') = coalesce(pair.title, '')" in query
    assert "coalesce(c.report_text, '') = coalesce(pair.report_text, '')" in query
    assert "c.report_embedding_input_fingerprint = pair.content_fingerprint" in query
    assert "c.report_embedding_model_fingerprint = $model_fingerprint" in query
    assert "c.report_embedding_error = NULL" in query
    assert params["pairs"] == [VECTOR_PAIR]
    assert params["model_fingerprint"] == "model-a"

    bad = dict(VECTOR_PAIR, content_fingerprint="not-the-text-fingerprint")
    try:
        store.upsert_community_report_vectors("graph-a", [bad], model_fingerprint="model-a")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

    assert RecordingStore().upsert_community_report_vectors("graph-a", [VECTOR_PAIR], model_fingerprint="m") == 0
    empty = RecordingStore()
    assert empty.upsert_community_report_vectors("graph-a", [], model_fingerprint="m") == 0
    assert empty.calls == []


def test_embedding_failure_mark_is_batched_and_snapshot_scoped():
    pair = {k: v for k, v in VECTOR_PAIR.items() if k not in {"vector", "new_embedding_revision"}}
    pair["error"] = "provider timeout"
    store = RecordingStore([[{"written": 1}]])
    assert store.mark_community_report_embeddings_failed("graph-a", [pair]) == 1

    query, params = store.calls[-1]
    assert LOCK_PROPERTY in query
    assert query.index(f"SET c.{LOCK_PROPERTY} = NULL") < query.index("FOREACH")
    assert "SET c.report_embedding_error = pair.error" in query
    assert params["graph_name"] == "graph-a"
    assert params["pairs"] == [pair]
    assert RecordingStore().mark_community_report_embeddings_failed("graph-a", [pair]) == 0
