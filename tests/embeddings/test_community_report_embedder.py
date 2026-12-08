"""Tests for generation-certified CommunityReportEmbedder."""

import asyncio
import threading
from copy import deepcopy
from typing import Any, cast

import pytest

from recon_graphrag.communities.embedder import CommunityReportEmbedder
from recon_graphrag.models.text import embedder_fingerprint, report_embedding_fingerprint
from tests.pipelines.test_async_offload import BlockingCalls, with_heartbeat


class FakeStore:
    """Minimal VectorStore honoring failure marks and certified vector writes."""

    max_fetches = 10

    def __init__(self, reports=None):
        self.reports = reports if reports is not None else [
            {"id": "c1", "level": 0, "title": "Good", "report_text": "good"},
            {"id": "c1", "level": 1, "title": "Bad", "report_text": "bad"},
        ]
        self.embedded = set()
        self.failed = set()
        self.upserts = []
        self.fetches = 0
        self.fail_writes = False

    def get_unembedded_community_reports(
        self, graph_name, limit=500, *, model_fingerprint=None, exclude_keys=None, expected_generation=None
    ):
        self.fetches += 1
        assert self.fetches <= self.max_fetches, "embed_reports did not converge"
        excluded = {(k["id"], k["level"]) for k in (exclude_keys or [])}
        return [
            report
            for report in self.reports
            if (report["id"], report["level"]) not in self.embedded | self.failed | excluded
        ][:limit]

    def upsert_community_report_vectors(self, graph_name, pairs, *, model_fingerprint=None):
        ids = [p["id"] for p in pairs]
        vectors = [p["vector"] for p in pairs]
        levels = [p["level"] for p in pairs]
        self.upserts.append((ids, vectors, graph_name, levels))
        self.embedded.update(zip(ids, levels, strict=True))
        return len(pairs)

    def mark_community_report_embeddings_failed(self, graph_name, pairs):
        if self.fail_writes:
            raise RuntimeError("store rejected the failure mark")
        for pair in pairs:
            self.failed.add((pair["id"], pair["level"]))
        return len(pairs)


class NoopMarkStore(FakeStore):
    """Store that silently ignores failure marks and writes."""

    def mark_community_report_embeddings_failed(self, graph_name, pairs):
        return 0

    def upsert_community_report_vectors(self, graph_name, pairs, *, model_fingerprint=None):
        self.upserts.append(
            ([p["id"] for p in pairs], [p["vector"] for p in pairs], graph_name, [p["level"] for p in pairs])
        )
        return len(pairs)


class PartialEmbedder:
    async def async_embed_query(self, text):
        if "bad" in text.lower():
            raise RuntimeError("provider failure")
        return [0.1, 0.2]


class CountingEmbedder:
    def __init__(self):
        self.calls = []

    async def async_embed_query(self, text):
        self.calls.append(text)
        return [0.1, 0.2]


def _blank_report(report_id="c0", level=0):
    return {"id": report_id, "level": level, "title": "", "report_text": "   \n\t  "}


def _embedder(store, embedder, graph_name="graph-a") -> CommunityReportEmbedder:
    return CommunityReportEmbedder(cast(Any, store), cast(Any, embedder), graph_name)


@pytest.mark.asyncio
async def test_embed_reports_scopes_keys_and_terminates_after_failure():
    store = FakeStore()
    count = await _embedder(store, PartialEmbedder()).embed_reports()
    assert count == 1
    assert store.upserts == [(["c1"], [[0.1, 0.2]], "graph-a", [0])]
    assert store.failed == {("c1", 1)}


@pytest.mark.asyncio
async def test_blank_report_is_marked_failed_without_calling_the_provider():
    store = FakeStore([_blank_report()])
    embedder = CountingEmbedder()
    count = await _embedder(store, embedder).embed_reports()
    assert count == 0
    assert store.failed == {("c0", 0)}
    assert embedder.calls == []
    assert store.fetches == 2


@pytest.mark.asyncio
async def test_blank_report_does_not_discard_embeddable_reports():
    store = FakeStore([
        {"id": "c1", "level": 0, "title": "Good", "report_text": "good"},
        _blank_report("c2"),
    ])
    embedder = CountingEmbedder()
    count = await _embedder(store, embedder).embed_reports()
    assert count == 1
    assert "Good - good" in embedder.calls
    assert store.failed == {("c2", 0)}


@pytest.mark.asyncio
async def test_title_only_report_is_still_embeddable():
    store = FakeStore([{"id": "c1", "level": 0, "title": "Only Title", "report_text": "   "}])
    embedder = CountingEmbedder()
    count = await _embedder(store, embedder).embed_reports()
    assert count == 1
    assert store.failed == set()


@pytest.mark.asyncio
async def test_unchanged_batch_stops_when_the_store_ignores_marks_and_writes():
    store = NoopMarkStore([_blank_report()])
    embedder = CountingEmbedder()
    count = await _embedder(store, embedder).embed_reports()
    assert count == 0
    assert store.fetches == 2
    assert embedder.calls == []


@pytest.mark.asyncio
async def test_failure_mark_error_keeps_the_running_count():
    store = FakeStore([_blank_report()])
    store.fail_writes = True
    count = await _embedder(store, CountingEmbedder()).embed_reports()
    assert count == 0
    assert store.failed == set()


@pytest.mark.asyncio
async def test_corrected_report_is_embedded_after_the_error_is_cleared():
    store = FakeStore([_blank_report()])
    embedder = CountingEmbedder()
    project = _embedder(store, embedder)
    assert await project.embed_reports() == 0
    assert store.failed == {("c0", 0)}
    store.reports[0]["report_text"] = "recovered"
    store.failed.clear()
    assert await project.embed_reports() == 1
    assert store.embedded == {("c0", 0)}


class GuardedFakeStore:
    """Stateful fake of the unified certified report VectorStore operations."""

    def __init__(self, reports=None):
        self.rows = {}
        for report in reports or []:
            self.add(**report) if isinstance(report, dict) else self.add(*report)
        self.select_calls = []
        self.upsert_calls = []
        self.mark_calls = []
        self.fail_marks = False

    def add(
        self,
        report_id="c1",
        level=0,
        title="Good",
        report_text="good",
        generation="gen-a",
        embedding_revision=0,
        vector=None,
        input_fingerprint=None,
        content_fingerprint=None,
        model_fingerprint=None,
        error=None,
    ):
        row = {
            "id": report_id,
            "level": level,
            "title": title,
            "report_text": report_text,
            "generation": generation,
            "embedding_revision": embedding_revision,
            "vector": vector,
            "input_fingerprint": input_fingerprint,
            "content_fingerprint": content_fingerprint,
            "model_fingerprint": model_fingerprint,
            "error": error,
        }
        self.rows[(level, report_id)] = row
        return row

    def rewrite(self, report_id, level, title, report_text):
        row = self.rows[(level, report_id)]
        old_fp = report_embedding_fingerprint(row["title"], row["report_text"])
        new_fp = report_embedding_fingerprint(title, report_text)
        row["title"], row["report_text"], row["input_fingerprint"], row["error"] = title, report_text, new_fp, None
        if old_fp != new_fp:
            row["vector"] = row["content_fingerprint"] = row["model_fingerprint"] = None

    @staticmethod
    def _row_view(row):
        return {
            "id": row["id"],
            "level": row["level"],
            "title": row["title"],
            "report_text": row["report_text"],
            "generation": row["generation"],
            "embedding_revision": row["embedding_revision"],
        }

    def _is_stale(self, row, model_fingerprint):
        return (
            row["vector"] is None
            or row["input_fingerprint"] is None
            or row["content_fingerprint"] is None
            or row["content_fingerprint"] != row["input_fingerprint"]
            or (model_fingerprint is not None and row["model_fingerprint"] != model_fingerprint)
        )

    def _generation_matches(self, row, generation):
        return True if generation is None else row["generation"] == generation

    def get_unembedded_community_reports(
        self,
        graph_name,
        limit=500,
        *,
        model_fingerprint=None,
        exclude_keys=None,
        expected_generation=None,
    ):
        self.select_calls.append((graph_name, limit, model_fingerprint, expected_generation))
        excluded = {(key["level"], key["id"]) for key in (exclude_keys or [])}
        rows = [
            row
            for (level, report_id), row in sorted(self.rows.items())
            if (level, report_id) not in excluded
            and self._generation_matches(row, expected_generation)
            and self._is_stale(row, model_fingerprint)
        ]
        return [self._row_view(row) for row in rows[:limit]]

    def _snapshot_matches(self, row, pair):
        if not self._generation_matches(row, pair["generation"]):
            return False
        if row["embedding_revision"] != pair["embedding_revision"]:
            return False
        if row["title"] != pair["title"] or row["report_text"] != pair["report_text"]:
            return False
        if row["input_fingerprint"] is not None and row["input_fingerprint"] != pair["content_fingerprint"]:
            return False
        return True

    def upsert_community_report_vectors(self, graph_name, pairs, *, model_fingerprint=None):
        self.upsert_calls.append((deepcopy(pairs), model_fingerprint))
        confirmed = 0
        for pair in pairs:
            assert pair["content_fingerprint"] == report_embedding_fingerprint(pair["title"], pair["report_text"])
            row = self.rows.get((pair["level"], pair["id"]))
            if row is None or not self._snapshot_matches(row, pair):
                continue
            if pair.get("vector") is None or pair.get("content_fingerprint") is None:
                continue
            new_revision = pair.get("new_embedding_revision")
            if new_revision is None or new_revision == pair["embedding_revision"]:
                continue
            row.update(
                vector=pair["vector"],
                content_fingerprint=pair["content_fingerprint"],
                input_fingerprint=row["input_fingerprint"] or pair["content_fingerprint"],
                model_fingerprint=model_fingerprint,
                embedding_revision=new_revision,
                error=None,
            )
            confirmed += 1
        return confirmed

    def mark_community_report_embeddings_failed(self, graph_name, pairs):
        self.mark_calls.append((graph_name, deepcopy(pairs)))
        if self.fail_marks:
            raise RuntimeError("store rejected the diagnostic write")
        accepted = 0
        for pair in pairs:
            row = self.rows.get((pair["level"], pair["id"]))
            if row is None or not self._snapshot_matches(row, pair):
                continue
            row["error"] = pair["error"]
            accepted += 1
        return accepted


class FlakyEmbedder:
    def __init__(self):
        self.calls = []
        self.fail = False

    async def async_embed_query(self, text):
        self.calls.append(text)
        if self.fail and "bad" in text.lower():
            raise RuntimeError("provider failure")
        return [0.1, 0.2]


class ModelEmbedder:
    def __init__(self, model, vector=None):
        self.model = model
        self.vector = [0.1, 0.2] if vector is None else vector
        self.calls = []

    async def async_embed_query(self, text):
        self.calls.append(text)
        return self.vector


class HookEmbedder:
    def __init__(self, hook=None, model="model-a"):
        self.model = model
        self.hook = hook
        self.calls = []

    async def async_embed_query(self, text):
        self.calls.append(text)
        if self.hook is not None:
            self.hook(text)
        return [0.1, 0.2]


@pytest.mark.asyncio
async def test_guarded_pass_binds_the_exact_generation():
    store = GuardedFakeStore([
        {"report_id": "c1", "generation": "gen-a"},
        {"report_id": "c2", "generation": "gen-a"},
        {"report_id": "c3", "generation": "gen-b"},
    ])
    embedder = CountingEmbedder()
    count = await _embedder(store, embedder).embed_reports(expected_generation="gen-a")
    assert count == 2
    assert store.select_calls[0][3] == "gen-a"
    pairs, model_fingerprint = store.upsert_calls[0]
    assert {pair["generation"] for pair in pairs} == {"gen-a"}
    assert model_fingerprint == embedder_fingerprint(embedder)


@pytest.mark.asyncio
async def test_public_pass_samples_each_rows_generation():
    store = GuardedFakeStore([
        {"report_id": "c1", "generation": "gen-a"},
        {"report_id": "c2", "generation": "gen-b"},
    ])
    count = await _embedder(store, CountingEmbedder()).embed_reports()
    assert count == 2
    assert store.select_calls[0][3] is None
    pairs, _ = store.upsert_calls[0]
    assert {pair["generation"] for pair in pairs} == {"gen-a", "gen-b"}


@pytest.mark.asyncio
async def test_permanent_failure_does_not_starve_later_reports_and_retries_later():
    store = GuardedFakeStore([
        {"report_id": "c0", "title": "Bad", "report_text": "bad", "generation": "g1"},
        {"report_id": "c1", "title": "Good", "report_text": "good", "generation": "g1"},
    ])
    embedder = FlakyEmbedder()
    embedder.fail = True
    worker = _embedder(store, embedder)
    count = await worker.embed_reports(batch_size=1, expected_generation="g1")
    assert count == 1
    assert embedder.calls == ["Bad - bad", "Good - good"]
    assert store.rows[(0, "c0")]["error"] == "provider failure"
    assert store.rows[(0, "c1")]["vector"] == [0.1, 0.2]

    embedder.fail = False
    assert await worker.embed_reports(batch_size=1, expected_generation="g1") == 1
    assert store.rows[(0, "c0")]["vector"] == [0.1, 0.2]


@pytest.mark.asyncio
async def test_failure_mark_storage_error_keeps_batch_successes():
    store = GuardedFakeStore([
        {"report_id": "bad", "title": "Bad", "report_text": "bad"},
        {"report_id": "good", "title": "Good", "report_text": "good"},
    ])
    store.fail_marks = True
    count = await _embedder(store, PartialEmbedder()).embed_reports()
    assert count == 1
    assert store.rows[(0, "good")]["vector"] == [0.1, 0.2]
    assert store.rows[(0, "bad")]["vector"] is None


@pytest.mark.asyncio
async def test_blank_text_calls_no_provider_and_marks_failure():
    store = GuardedFakeStore([
        {"report_id": "blank", "title": "", "report_text": " "},
        {"report_id": "good", "title": "Good", "report_text": "good"},
    ])
    embedder = CountingEmbedder()
    count = await _embedder(store, embedder).embed_reports(batch_size=1, expected_generation="gen-a")
    assert count == 1
    assert embedder.calls == ["Good - good"]
    assert store.rows[(0, "blank")]["error"] == "community report has no embeddable text"


@pytest.mark.asyncio
async def test_legacy_vector_is_refreshed_once_and_certified():
    store = GuardedFakeStore([
        {"report_id": "c1", "vector": [0.9], "input_fingerprint": None, "content_fingerprint": None, "model_fingerprint": None}
    ])
    worker = _embedder(store, CountingEmbedder())
    assert await worker.embed_reports() == 1
    row = store.rows[(0, "c1")]
    assert row["vector"] == [0.1, 0.2]
    assert row["input_fingerprint"] == report_embedding_fingerprint("Good", "good")
    assert row["content_fingerprint"] == row["input_fingerprint"]
    assert row["model_fingerprint"] == worker.model_fingerprint
    assert row["embedding_revision"] == 1
    assert await worker.embed_reports() == 0


@pytest.mark.asyncio
async def test_model_change_refreshes_and_the_fingerprint_is_stable():
    row_fp = report_embedding_fingerprint("Good", "good")
    store = GuardedFakeStore([
        {
            "report_id": "c1", "vector": [0.9], "input_fingerprint": row_fp,
            "content_fingerprint": row_fp, "model_fingerprint": "old-model", "embedding_revision": 2,
        }
    ])
    embedder = ModelEmbedder("new-model")
    worker = _embedder(store, embedder)
    before = worker.model_fingerprint
    assert await worker.embed_reports() == 1
    assert store.rows[(0, "c1")]["model_fingerprint"] == before
    assert store.rows[(0, "c1")]["embedding_revision"] == 3
    embedder.model = "different-model"
    assert worker.model_fingerprint == before
    assert await worker.embed_reports() == 0


@pytest.mark.asyncio
async def test_text_rewrite_during_provider_call_rejects_the_old_vector():
    store = GuardedFakeStore([{"report_id": "c1", "generation": "g1"}])
    rewrote = {"done": False}

    def rewrite(text):
        if not rewrote["done"]:
            rewrote["done"] = True
            store.rewrite("c1", 0, "New", "new text")

    embedder = HookEmbedder(rewrite)
    worker = _embedder(store, embedder)
    assert await worker.embed_reports(expected_generation="g1") == 0
    assert store.rows[(0, "c1")]["vector"] is None
    assert store.mark_calls == []
    assert await worker.embed_reports(expected_generation="g1") == 1
    assert store.rows[(0, "c1")]["vector"] == [0.1, 0.2]


@pytest.mark.asyncio
async def test_generation_replacement_during_provider_call_rejects_the_old_vector():
    store = GuardedFakeStore([{"report_id": "c1", "generation": "g1"}])
    worker = _embedder(store, HookEmbedder(lambda _: store.rows[(0, "c1")].__setitem__("generation", "g2")))
    assert await worker.embed_reports(expected_generation="g1") == 0
    assert store.upsert_calls[0][0][0]["generation"] == "g1"
    assert store.rows[(0, "c1")]["vector"] is None
    assert await worker.embed_reports() == 1
    assert store.rows[(0, "c1")]["vector"] == [0.1, 0.2]


@pytest.mark.asyncio
async def test_older_success_cannot_overwrite_a_newer_success():
    store = GuardedFakeStore([{"report_id": "c1", "generation": "g1"}])

    def newer_success(text):
        row = store.rows[(0, "c1")]
        store.upsert_community_report_vectors(
            "graph-a",
            [{
                "id": "c1", "level": 0, "title": row["title"], "report_text": row["report_text"],
                "generation": row["generation"], "embedding_revision": row["embedding_revision"],
                "content_fingerprint": report_embedding_fingerprint(row["title"], row["report_text"]),
                "vector": [9.0], "new_embedding_revision": 1,
            }],
            model_fingerprint="newer-model",
        )

    worker = _embedder(store, HookEmbedder(newer_success))
    assert await worker.embed_reports(expected_generation="g1") == 0
    row = store.rows[(0, "c1")]
    assert row["vector"] == [9.0] and row["embedding_revision"] == 1


@pytest.mark.asyncio
async def test_older_failure_cannot_overwrite_a_newer_success():
    store = GuardedFakeStore([{"report_id": "c1", "generation": "g1"}])

    def newer_success_then_fail(text):
        row = store.rows[(0, "c1")]
        store.upsert_community_report_vectors(
            "graph-a",
            [{
                "id": "c1", "level": 0, "title": row["title"], "report_text": row["report_text"],
                "generation": row["generation"], "embedding_revision": row["embedding_revision"],
                "content_fingerprint": report_embedding_fingerprint(row["title"], row["report_text"]),
                "vector": [9.0], "new_embedding_revision": 1,
            }],
            model_fingerprint="newer-model",
        )
        raise RuntimeError("late provider failure")

    worker = _embedder(store, HookEmbedder(newer_success_then_fail))
    assert await worker.embed_reports(expected_generation="g1") == 0
    row = store.rows[(0, "c1")]
    assert row["vector"] == [9.0] and row["embedding_revision"] == 1 and row["error"] is None


@pytest.mark.asyncio
async def test_zero_acknowledgment_is_not_counted_or_marked_failed():
    store = GuardedFakeStore([{"report_id": "c1"}])
    store.upsert_community_report_vectors = lambda *args, **kwargs: 0
    count = await _embedder(store, CountingEmbedder()).embed_reports()
    assert count == 0
    assert store.rows[(0, "c1")]["vector"] is None
    assert store.mark_calls == []


@pytest.mark.asyncio
async def test_deleted_community_is_not_counted_and_has_no_failure_mark():
    store = GuardedFakeStore([{"report_id": "c1"}])
    worker = _embedder(store, HookEmbedder(lambda _: store.rows.clear()))
    assert await worker.embed_reports() == 0
    assert store.mark_calls == []


@pytest.mark.asyncio
async def test_one_attempt_per_key_when_the_store_repeats_the_row():
    store = GuardedFakeStore([{"report_id": "c1"}])
    original = store.get_unembedded_community_reports
    store.get_unembedded_community_reports = lambda *a, **kw: original(*a, **kw) * 2
    embedder = CountingEmbedder()
    assert await _embedder(store, embedder).embed_reports() == 1
    assert embedder.calls == ["Good - good"]


class BlockingGuardedEmbeddingStore(GuardedFakeStore, BlockingCalls):
    def __init__(self, reports=None):
        GuardedFakeStore.__init__(self, reports)
        BlockingCalls.__init__(self)

    def get_unembedded_community_reports(self, *args, **kwargs):
        self.block("embedding_select")
        return super().get_unembedded_community_reports(*args, **kwargs)

    def upsert_community_report_vectors(self, *args, **kwargs):
        self.block("embedding_upsert")
        return super().upsert_community_report_vectors(*args, **kwargs)

    def mark_community_report_embeddings_failed(self, *args, **kwargs):
        self.block("embedding_failure")
        return super().mark_community_report_embeddings_failed(*args, **kwargs)


@pytest.mark.asyncio
async def test_guarded_embedding_select_upsert_and_failure_run_off_loop():
    store = BlockingGuardedEmbeddingStore([
        {"report_id": "c1", "generation": "gen-a"},
        {"report_id": "c2", "title": "Bad", "report_text": "bad", "generation": "gen-a"},
    ])
    embedder = FlakyEmbedder()
    embedder.fail = True
    count = await with_heartbeat(
        _embedder(store, embedder).embed_reports(expected_generation="gen-a")
    )
    assert count == 1
    store.assert_offloaded("embedding_select", "embedding_upsert", "embedding_failure")


class GatedVectorStore(GuardedFakeStore):
    def __init__(self):
        super().__init__([{"report_id": "c1", "generation": "gen-a"}])
        self.upsert_started = threading.Event()
        self.release_upsert = threading.Event()
        self.upsert_finished = threading.Event()
        self.upsert_thread: int | None = None

    def upsert_community_report_vectors(self, *args, **kwargs):
        self.upsert_thread = threading.get_ident()
        self.upsert_started.set()
        self.release_upsert.wait(5)
        confirmed = super().upsert_community_report_vectors(*args, **kwargs)
        self.upsert_finished.set()
        return confirmed


@pytest.mark.asyncio
async def test_cancelled_guarded_vector_write_leaves_a_replaced_generation_untouched():
    store = GatedVectorStore()
    worker = _embedder(store, CountingEmbedder())
    task = asyncio.create_task(worker.embed_reports(expected_generation="gen-a"))
    assert await asyncio.to_thread(store.upsert_started.wait, 2)
    task.cancel()
    await asyncio.sleep(0.01)
    row = store.rows[(0, "c1")]
    row["generation"] = "gen-b"
    store.release_upsert.set()
    assert await asyncio.to_thread(store.upsert_finished.wait, 2)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    assert store.upsert_thread != threading.get_ident()
    assert store.upsert_calls[0][0][0]["generation"] == "gen-a"
    assert row["vector"] is None and row["embedding_revision"] == 0 and row["error"] is None and store.mark_calls == []
