"""Focused regression tests for internal batch embedding and DB round-trip cuts."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import neo4j
import pytest

from recon_graphrag.embeddings import (
    ChunkEmbedder,
    CommunityReportEmbedder,
    EntityEmbedder,
    ModelParamsEmbedder,
)
from recon_graphrag.embeddings.base import TruncatingEmbedder, _can_batch_embed
from recon_graphrag.embeddings.factory import (
    OllamaEmbeddings,
    OpenAIEmbeddings,
    SentenceTransformerEmbeddings,
)
from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore


@pytest.mark.asyncio
async def test_openai_async_embed_batch_orders_by_index_and_validates_errors(monkeypatch):
    async_create = AsyncMock(
        return_value=SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[0.2, 0.3]),
                SimpleNamespace(index=0, embedding=[0.1, 0.4]),
            ]
        )
    )
    fake_openai = SimpleNamespace(
        OpenAI=lambda **_: SimpleNamespace(embeddings=SimpleNamespace(create=lambda **__: None)),
        AsyncOpenAI=lambda **_: SimpleNamespace(embeddings=SimpleNamespace(create=async_create)),
        AzureOpenAI=MagicMock(),
        AsyncAzureOpenAI=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    embedder = OpenAIEmbeddings(model="text-embedding-3-small", api_key="k")
    assert _can_batch_embed(embedder) is True
    assert await embedder._async_embed_batch([]) == []

    vectors = await embedder._async_embed_batch(["first", "second"])
    assert vectors == [[0.1, 0.4], [0.2, 0.3]]
    async_create.assert_awaited_once_with(
        input=["first", "second"], model="text-embedding-3-small"
    )

    async_create.return_value = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.1])])
    with pytest.raises(ValueError, match="count mismatch"):
        await embedder._async_embed_batch(["first", "second"])


@pytest.mark.asyncio
async def test_ollama_and_sentence_transformer_async_embed_batch(monkeypatch):
    async_embed = AsyncMock(return_value={"embeddings": [[1.0, 2.0], [3.0, 4.0]]})
    fake_ollama = SimpleNamespace(
        Client=lambda **_: SimpleNamespace(embed=lambda **__: None),
        AsyncClient=lambda **_: SimpleNamespace(embed=async_embed),
    )
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    ollama_emb = OllamaEmbeddings(model="nomic-embed-text")
    assert _can_batch_embed(ollama_emb) is True
    assert await ollama_emb._async_embed_batch(["a", "b"]) == [[1.0, 2.0], [3.0, 4.0]]

    class FakeArray:
        def __init__(self, rows):
            self._rows = rows

        def tolist(self):
            return self._rows

    fake_np = SimpleNamespace(ndarray=FakeArray)
    fake_torch = SimpleNamespace(Tensor=FakeArray)
    fake_st = SimpleNamespace(
        SentenceTransformer=lambda *args, **kwargs: SimpleNamespace(
            encode=lambda texts, **kw: FakeArray([[float(i), 1.0] for i in range(len(texts))])
        )
    )
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    st_emb = SentenceTransformerEmbeddings(model="all-MiniLM-L6-v2")
    assert _can_batch_embed(st_emb) is True
    assert await st_emb._async_embed_batch(["a", "b"]) == [[0.0, 1.0], [1.0, 1.0]]


@pytest.mark.asyncio
async def test_wrappers_propagate_batch_support_only_when_inner_supports_it():
    class BatchInner:
        _supports_batch_embed = True

        def __init__(self):
            self.calls = []

        def embed_query(self, text: str, **kwargs):
            return [1.0, 1.0, 1.0]

        async def async_embed_query(self, text: str, **kwargs):
            return [1.0, 1.0, 1.0]

        async def _async_embed_batch(self, texts: list[str], **kwargs):
            self.calls.append((texts, kwargs))
            return [[3.0, 4.0, 5.0] for _ in texts]

    inner = BatchInner()
    wrapped = TruncatingEmbedder(
        ModelParamsEmbedder(inner, {"dimensions": 2}), target_dim=2
    )
    assert _can_batch_embed(wrapped) is True
    vecs = await wrapped._async_embed_batch(["hello", "world"])
    assert inner.calls == [(["hello", "world"], {"dimensions": 2})]
    assert vecs == [[0.6, 0.8], [0.6, 0.8]]

    mock_inner = MagicMock()
    mock_inner.async_embed_query = AsyncMock(return_value=[1.0, 2.0])
    assert _can_batch_embed(mock_inner) is False
    assert _can_batch_embed(ModelParamsEmbedder(mock_inner, {"x": 1})) is False
    assert _can_batch_embed(TruncatingEmbedder(mock_inner, 1)) is False


@pytest.mark.asyncio
async def test_entity_chunk_and_report_embedders_batch_and_fallback_on_error():
    class FlakyBatchEmbedder:
        _supports_batch_embed = True

        def __init__(self):
            self.batch_calls = []
            self.single_calls = []

        def embed_query(self, text: str, **kwargs):
            return [3.0, 4.0]

        async def async_embed_query(self, text: str, **kwargs):
            self.single_calls.append(text)
            if "bad" in text:
                raise RuntimeError("item failed")
            return [3.0, 4.0]

        async def _async_embed_batch(self, texts: list[str], **kwargs):
            self.batch_calls.append(list(texts))
            if any("bad" in text for text in texts):
                raise RuntimeError("batch rejected")
            return [[3.0, 4.0] for _ in texts]

    # 1. EntityEmbedder: batch fails, falls back per item and persists good one.
    class EntityStore:
        def __init__(self):
            self.entities = [
                {"id": "e1", "labels": ["Person"], "name": "good", "description": "ok"},
                {"id": "e2", "labels": ["Person"], "name": "bad", "description": "no"},
            ]
            self.upserted = []

        def get_unembedded_entities(self, graph_name, limit=500, model_fingerprint=None, *, exclude_ids=None):
            return [e for e in self.entities if e["id"] not in (exclude_ids or [])][:limit]

        def upsert_vectors(self, ids, prop, vectors, **kwargs):
            self.upserted.append(ids)
            self.entities = [e for e in self.entities if e["id"] not in ids]

    emb = FlakyBatchEmbedder()
    estore = EntityStore()
    await EntityEmbedder(cast(GraphStore, estore), emb).embed_entities()
    assert estore.upserted == [["e1"]]
    assert len(emb.batch_calls) == 1
    assert len(emb.single_calls) == 2

    # 2. ChunkEmbedder: batch succeeds in one API call without per-item fallback.
    class ChunkStore:
        def __init__(self):
            self.chunks = [
                {"id": "c1", "chunk_id": "ch1", "text": "alpha"},
                {"id": "c2", "chunk_id": "ch2", "text": "beta"},
            ]
            self.upserts = []

        def get_unembedded_chunks(self, graph_name, limit=500, model_fingerprint=None):
            batch, self.chunks = self.chunks[:limit], self.chunks[limit:]
            return batch

        def upsert_vectors(self, ids, prop, vectors, **kwargs):
            self.upserts.append((ids, vectors))

    emb2 = FlakyBatchEmbedder()
    cstore = ChunkStore()
    await ChunkEmbedder(cast(GraphStore, cstore), emb2).embed_chunks()
    assert cstore.upserts == [(["c1", "c2"], [[0.6, 0.8], [0.6, 0.8]])]
    assert emb2.batch_calls == [["alpha", "beta"]]
    assert emb2.single_calls == []

    # 3. CommunityReportEmbedder: skips blank text, batches embeddables.
    class ReportStore:
        def __init__(self):
            self.reports = [
                {"id": "r1", "level": 0, "title": "A", "report_text": "body a"},
                {"id": "r2", "level": 0, "title": "", "report_text": "  "},
                {"id": "r3", "level": 0, "title": "B", "report_text": "body b"},
            ]
            self.upserts = []
            self.failed = set()

        def get_unembedded_community_reports(self, graph_name, limit=500):
            done = {i for ids, *_ in self.upserts for i in ids} | self.failed
            return [r for r in self.reports if r["id"] not in done][:limit]

        def upsert_community_report_vectors(self, ids, vectors, graph_name, levels):
            self.upserts.append((ids, vectors))

        def execute_query(self, query, parameters=None):
            self.failed.add((parameters or {})["id"])
            return []

    emb3 = FlakyBatchEmbedder()
    rstore = ReportStore()
    written = await CommunityReportEmbedder(cast(GraphStore, rstore), emb3).embed_reports()
    assert written == 2
    assert rstore.upserts == [(["r1", "r3"], [[3.0, 4.0], [3.0, 4.0]])]
    assert rstore.failed == {"r2"}
    assert len(emb3.batch_calls) == 1
    assert emb3.single_calls == []


@pytest.mark.asyncio
async def test_entity_embedder_skips_legacy_read_when_all_rows_have_input_fingerprint():
    calls = []

    class FakeDriver:
        pass

    store = Neo4jGraphStore(cast(neo4j.Driver, FakeDriver()))

    def fake_execute(query, parameters=None):
        calls.append((query, parameters))
        if "RETURN elementId(e) AS id" in query:
            if any(c for c in calls[:-1] if "RETURN elementId(e) AS id" in c[0]):
                return []
            return [
                {
                    "id": "4:1",
                    "labels": ["Person"],
                    "name": "Alice",
                    "description": "Alice leads Acme.",
                    "type": "Person",
                    "has_input_fingerprint": True,
                }
            ]
        return [{"updated_count": 1}]

    store.execute_query = fake_execute  # type: ignore[method-assign]
    embedder = MagicMock()
    embedder.async_embed_query = AsyncMock(return_value=[0.1, 0.2])

    await EntityEmbedder(cast(GraphStore, store), embedder).embed_entities()

    # Only 2 selection reads + 1 write; legacy_inputs read was skipped.
    assert not any("AND n.embedding_input_fingerprint IS NULL" in q for q, _ in calls)
    assert any("db.create.setNodeVectorProperty" in q for q, _ in calls)


@pytest.mark.asyncio
async def test_community_report_embedder_batches_guarded_failures_and_falls_back():
    queries = []

    class FakeDriver:
        pass

    store = Neo4jGraphStore(cast(neo4j.Driver, FakeDriver()))

    batch_calls = 0

    def fake_execute(query, parameters=None):
        nonlocal batch_calls
        queries.append((query, parameters))
        if "c.report_embedding_error = pair.error" in query:
            batch_calls += 1
            if batch_calls == 1:
                return [{"written": 2}]
            raise RuntimeError("batch write failed")
        if "c.report_embedding_error = $error" in query:
            return [{"written": 1}]
        return []

    store.execute_query = fake_execute  # type: ignore[method-assign]
    embedder = MagicMock()
    embedder.async_embed_query = AsyncMock(side_effect=RuntimeError("down"))

    worker = CommunityReportEmbedder(cast(GraphStore, store), embedder)
    from recon_graphrag.embeddings.community_reports import _FailedReport, _ReportSnapshot

    failed = [
        _FailedReport(
            _ReportSnapshot.from_row(
                {"id": f"c{i}", "level": 0, "title": f"T{i}", "report_text": f"B{i}"}
            ),
            RuntimeError("down"),
        )
        for i in (1, 2)
    ]

    # First call succeeds in 1 batched UNWIND statement.
    worker._store_failures("g", failed, guarded=True)
    assert len(queries) == 1
    assert "c.report_embedding_error = pair.error" in queries[0][0]

    # Second call simulates batch error and falls back per item.
    queries.clear()
    worker._store_failures("g", failed, guarded=True)
    assert len(queries) == 3
    assert "c.report_embedding_error = pair.error" in queries[0][0]
    assert "c.report_embedding_error = $error" in queries[1][0]
    assert "c.report_embedding_error = $error" in queries[2][0]
