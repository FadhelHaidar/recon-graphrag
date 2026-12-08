"""Tests for chunk embedding — the vectors that enable relevance-ranked sources."""

import asyncio
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from recon_graphrag.pipelines import ChunkEmbedder
from recon_graphrag.pipelines.chunk_embedder import _normalize
from recon_graphrag.models.text import text_fingerprint
from recon_graphrag.graphdb.base import GraphStore


class FakeChunkStore:
    def __init__(self, chunks=None):
        self._chunks = list(chunks or [])
        self.graph_names = []
        self.upserts = []

    def get_unembedded_chunks(self, graph_name, limit=500, model_fingerprint=None, *, exclude_ids=None):
        self.graph_names.append(graph_name)
        batch, self._chunks = self._chunks[:limit], self._chunks[limit:]
        return batch

    def upsert_vectors(self, ids, property_name, vectors, **kwargs):
        self.upserts.append((ids, property_name, vectors, kwargs))


class StuckChunkStore:
    """Never clears unembedded chunks — models persistent embed failure."""

    def __init__(self, chunks):
        self._chunks = chunks
        self.fetches = 0
        self.upserts = []

    def get_unembedded_chunks(self, graph_name, limit=500, model_fingerprint=None, *, exclude_ids=None):
        self.fetches += 1
        return list(self._chunks[:limit])

    def upsert_vectors(self, ids, property_name, vectors, **kwargs):
        self.upserts.append((ids, property_name, vectors, kwargs))


@pytest.fixture
def fake_embedder():
    embedder = MagicMock()
    embedder.async_embed_query = AsyncMock(return_value=[3.0, 4.0])
    return embedder


def test_normalize_scales_to_unit_length():
    assert _normalize([3.0, 4.0]) == [0.6, 0.8]


def test_normalize_leaves_zero_vector_alone():
    # A dot product with a zero vector is 0.0 (lowest rank) rather than a crash.
    assert _normalize([0.0, 0.0]) == [0.0, 0.0]


@pytest.mark.asyncio
async def test_embed_chunks_stores_normalized_vectors(fake_embedder):
    store = FakeChunkStore(chunks=[{"id": "c1", "chunk_id": "doc:0:0", "text": "alpha"}])

    await ChunkEmbedder(cast(GraphStore, store), fake_embedder).embed_chunks(batch_size=500)

    assert len(store.upserts) == 1
    ids, property_name, vectors, kwargs = store.upserts[0]
    assert ids == ["c1"]
    assert property_name == "embedding"
    assert vectors == [[0.6, 0.8]]
    # The vector records the text it was built from, so a later text change
    # cannot be certified by this vector.
    assert kwargs["content_fingerprints"] == [text_fingerprint("alpha")]
    assert kwargs["model_fingerprint"] is not None
    assert set(store.graph_names) == {"entity-graph"}


@pytest.mark.asyncio
async def test_embed_chunks_keeps_successes_when_one_chunk_fails(fake_embedder):
    async def embed(text):
        # Fail by content, not by call order: chunks are embedded concurrently,
        # so a side_effect list would make this test flaky.
        if text == "alpha":
            raise RuntimeError("embedder down")
        return [0.0, 5.0]

    fake_embedder.async_embed_query = AsyncMock(side_effect=embed)
    store = FakeChunkStore(
        chunks=[
            {"id": "c1", "chunk_id": "doc:0:0", "text": "alpha"},
            {"id": "c2", "chunk_id": "doc:0:1", "text": "beta"},
        ]
    )

    await ChunkEmbedder(cast(GraphStore, store), fake_embedder).embed_chunks(batch_size=500)

    ids, _, vectors, kwargs = store.upserts[0]
    assert ids == ["c2"]
    assert vectors == [[0.0, 1.0]]
    # Only the successful chunk contributes a fingerprint: the lists stay aligned.
    assert kwargs["content_fingerprints"] == [text_fingerprint("beta")]


@pytest.mark.asyncio
async def test_embed_chunks_fingerprints_the_text_it_embedded(fake_embedder):
    store = FakeChunkStore(chunks=[{"id": "c1", "chunk_id": "doc:0:0", "text": "new text"}])

    await ChunkEmbedder(cast(GraphStore, store), fake_embedder).embed_chunks()

    _, _, _, kwargs = store.upserts[0]
    assert kwargs["content_fingerprints"] == [text_fingerprint("new text")]
    assert kwargs["content_fingerprints"] != [text_fingerprint("old text")]


@pytest.mark.asyncio
async def test_embed_chunks_drains_in_batches(fake_embedder):
    store = FakeChunkStore(
        chunks=[{"id": f"c{i}", "chunk_id": f"doc:0:{i}", "text": f"t{i}"} for i in range(3)]
    )

    await ChunkEmbedder(cast(GraphStore, store), fake_embedder).embed_chunks(batch_size=2)

    assert [upsert[0] for upsert in store.upserts] == [["c0", "c1"], ["c2"]]


@pytest.mark.asyncio
async def test_embed_chunks_terminates_when_batch_never_clears(fake_embedder):
    store = StuckChunkStore(chunks=[{"id": "c1", "chunk_id": "doc:0:0", "text": "alpha"}])
    fake_embedder.async_embed_query = AsyncMock(side_effect=RuntimeError("embedder down"))

    # Without the no-progress guard this loops forever; bound it so a regression
    # fails loudly instead of hanging.
    await asyncio.wait_for(
        ChunkEmbedder(cast(GraphStore, store), fake_embedder).embed_chunks(batch_size=500),
        timeout=5,
    )

    assert store.upserts == []
    assert store.fetches == 2  # first attempt, then the repeat that trips the guard


@pytest.mark.asyncio
async def test_embed_chunks_excludes_failed_chunks_so_later_batches_make_progress(
    fake_embedder,
):
    class ExcludingChunkStore:
        def __init__(self, chunks):
            self._chunks = list(chunks)
            self.excluded_history = []
            self.upserts = []

        def get_unembedded_chunks(
            self, graph_name, limit=500, model_fingerprint=None, *, exclude_ids=None
        ):
            excluded = set(exclude_ids or [])
            self.excluded_history.append(list(exclude_ids or []))
            return [c for c in self._chunks if c["id"] not in excluded][:limit]

        def upsert_vectors(self, ids, property_name, vectors, **kwargs):
            self.upserts.append((ids, property_name, vectors, kwargs))
            done = set(ids)
            self._chunks = [c for c in self._chunks if c["id"] not in done]

    async def embed(text):
        if text == "bad":
            raise RuntimeError("embedder down")
        return [3.0, 4.0]

    fake_embedder.async_embed_query = AsyncMock(side_effect=embed)
    store = ExcludingChunkStore(
        chunks=[
            {"id": "c1", "chunk_id": "doc:0:0", "text": "bad"},
            {"id": "c2", "chunk_id": "doc:0:1", "text": "good-1"},
            {"id": "c3", "chunk_id": "doc:0:2", "text": "good-2"},
        ]
    )

    await ChunkEmbedder(cast(GraphStore, store), fake_embedder).embed_chunks(batch_size=1)

    assert [ids for ids, _, _, _ in store.upserts] == [["c2"], ["c3"]]
    assert "c1" in store.excluded_history[1]
