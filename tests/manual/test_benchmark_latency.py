"""Deterministic tests for the manual latency harness helpers.

These tests run offline. They use no database, no provider, and no pipeline
execution. The only fakes model method attributes for instrumentation checks.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from recon_graphrag.models.artifacts import ClaimRecord, SourceReference
from recon_graphrag.models.graph import (
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    EvidenceLink,
    GraphDocument,
    RelationshipRecord,
)
from recon_graphrag.retrieval.drift_types import DriftSearchConfig
from tests.integration._latency_metrics import (
    format_stage_table,
    instrument_run,
    summarize_timings,
)
from tests.manual import benchmark_latency as harness
from tests.manual._latency_corpus import (
    build_latency_corpus,
    default_queries_for_corpus,
    rescope_graph_document,
)


class FakeExecutor:
    def __init__(self, store: "FakeStore") -> None:
        self._store = store

    def execute_query(self, query: str, parameters: dict | None = None) -> list[dict]:
        self._store.transaction_queries += 1
        return [{"query": query}]


class FakeStore:
    def __init__(self) -> None:
        self.execute_queries = 0
        self.transaction_queries = 0
        self.vector_searches = 0

    def execute_query(self, query: str, parameters: dict | None = None) -> list[dict]:
        self.execute_queries += 1
        return [{"query": query}]

    def vector_search(self, *args, **kwargs):
        self.vector_searches += 1
        return self.execute_query("vector", {})

    @contextmanager
    def _transaction(self):
        yield FakeExecutor(self)


class FakeLLM:
    async def ainvoke(self, prompt: str, **kwargs):
        return prompt

    def invoke(self, prompt: str, **kwargs):
        return prompt


class FakeEmbedder:
    _supports_batch_embed = True

    async def async_embed_query(self, text: str, **kwargs):
        return [0.1, 0.2]

    def embed_query(self, text: str, **kwargs):
        return [0.1, 0.2]

    async def _async_embed_batch(self, texts: list[str], **kwargs):
        return [[0.1, 0.2] for _ in texts]


def test_cli_defaults_and_dynamic_selection_tristate():
    defaults = harness.parse_cli_args([])
    assert defaults.backend == "neo4j"
    assert defaults.stages == ["ingest", "communities", "retrieval"]
    assert defaults.modes == ["local", "global", "drift"]
    assert defaults.runs == 3
    assert defaults.warmup == 1
    assert not hasattr(defaults, "scale")
    assert defaults.dynamic_selection is None

    enabled = harness.parse_cli_args(["--dynamic-selection"])
    assert enabled.dynamic_selection is True
    disabled = harness.parse_cli_args(["--no-dynamic-selection"])
    assert disabled.dynamic_selection is False


def test_cli_rejects_unknown_values_and_non_positive_numbers():
    bad_arguments = [
        ["--backend", "bogus"],
        ["--stages", "ingest,bogus"],
        ["--modes", "local,bogus"],
        ["--community-level", "middle"],
        ["--community-level", "-1"],
        ["--runs", "0"],
        ["--warmup", "-1"],
        ["--concurrency", "0"],
        ["--map-budget-tokens", "0"],
        ["--embedding-dim", "0"],
    ]
    for argv in bad_arguments:
        with pytest.raises(ValueError):
            harness.parse_cli_args(argv)
    with pytest.raises(SystemExit):
        harness.parse_cli_args(["--scale", "2"])


def test_main_returns_nonzero_when_live_run_fails_even_with_compare(monkeypatch):
    async def failing_run_harness(args):
        raise RuntimeError("missing env")

    monkeypatch.setattr(harness, "run_harness", failing_run_harness)
    assert harness.main(["--compare", "baseline.json"]) == 1


def test_build_resolved_config_preserves_global_and_drift_fields():
    args = harness.parse_cli_args([
        "--map-budget-tokens", "9000", "--dynamic-selection",
    ])
    config = harness.build_resolved_config(
        args,
        global_retriever=SimpleNamespace(
            map_budget_tokens=9000, max_map_tokens=4096,
        ),
        drift_config=DriftSearchConfig(primer_top_k=7, action_concurrency=4),
    )
    assert config == {
        "community_level": None,
        "dynamic_community_selection": True,
        "map_budget_tokens": 9000,
        "max_map_tokens": 4096,
        "primer_top_k": 7,
    }


def test_resolved_config_uses_cli_tri_state_and_community_level():
    defaults = harness.build_resolved_config(harness.parse_cli_args([]))
    assert defaults["community_level"] == "coarsest"
    assert defaults["dynamic_community_selection"] is False

    pinned = harness.build_resolved_config(
        harness.parse_cli_args(["--community-level", "finest", "--no-dynamic-selection"])
    )
    assert pinned["community_level"] == "finest"
    assert pinned["dynamic_community_selection"] is False

    dynamic = harness.build_resolved_config(
        harness.parse_cli_args(["--dynamic-selection"])
    )
    assert dynamic["community_level"] is None
    assert dynamic["dynamic_community_selection"] is True


def test_concurrency_override_plumbing_sets_all_six_when_requested():
    assert harness.concurrency_parameters(None) == {}
    overrides = harness.concurrency_parameters(7)
    assert overrides == {
        "document_concurrency": 7,
        "extraction_concurrency": 7,
        "summarization_concurrency": 7,
        "summarize_concurrency": 7,
        "map_concurrency": 7,
        "action_concurrency": 7,
    }
    resolved = harness.resolved_concurrency(7)
    assert resolved == {
        "documents": 7,
        "extraction": 7,
        "summarization": 7,
        "community_reports": 7,
        "global_map": 7,
        "drift_actions": 7,
    }
    defaults = harness.resolved_concurrency(None)
    assert set(defaults) == {
        "documents",
        "extraction",
        "summarization",
        "community_reports",
        "global_map",
        "drift_actions",
    }
    assert all(isinstance(value, int) and value >= 1 for value in defaults.values())


async def _current_global_search(
    query: str,
    community_level="coarsest",
    random_seed: int | None = 42,
    synthesize_response: bool = True,
    include_graph_evidence: bool = False,
    dynamic_community_selection: bool = False,
):
    return None


async def _legacy_global_search(
    query: str,
    community_level=None,
    random_seed: int | None = 42,
    synthesize_response: bool = True,
    include_graph_evidence: bool = False,
):
    return None


def test_signature_adaptive_global_dispatch_current_and_legacy():
    kwargs, resolved = harness.resolve_global_search_call(
        _current_global_search,
        community_level=None,
        dynamic_selection=None,
        include_graph_evidence=True,
    )
    assert kwargs["include_graph_evidence"] is True
    assert "dynamic_community_selection" not in kwargs
    assert resolved == {
        "community_level": "coarsest",
        "dynamic_community_selection": False,
    }

    kwargs, resolved = harness.resolve_global_search_call(
        _current_global_search,
        community_level="finest",
        dynamic_selection=False,
    )
    assert kwargs["dynamic_community_selection"] is False
    assert kwargs["community_level"] == "finest"
    assert resolved == {
        "community_level": "finest",
        "dynamic_community_selection": False,
    }

    kwargs, resolved = harness.resolve_global_search_call(
        _current_global_search,
        community_level="finest",
        dynamic_selection=True,
    )
    assert kwargs["dynamic_community_selection"] is True
    assert resolved == {
        "community_level": None,
        "dynamic_community_selection": True,
    }

    kwargs, resolved = harness.resolve_global_search_call(
        _legacy_global_search,
        community_level=None,
        dynamic_selection=None,
    )
    assert kwargs["community_level"] is None
    assert resolved == {
        "community_level": None,
        "dynamic_community_selection": True,
    }

    kwargs, resolved = harness.resolve_global_search_call(
        _legacy_global_search,
        community_level=None,
        dynamic_selection=True,
    )
    assert kwargs["community_level"] is None
    assert resolved["dynamic_community_selection"] is True

    kwargs, resolved = harness.resolve_global_search_call(
        _legacy_global_search,
        community_level=None,
        dynamic_selection=False,
    )
    assert kwargs["community_level"] == "coarsest"
    assert resolved == {
        "community_level": "coarsest",
        "dynamic_community_selection": False,
    }

    kwargs, resolved = harness.resolve_global_search_call(
        _legacy_global_search,
        community_level="finest",
        dynamic_selection=None,
    )
    assert kwargs["community_level"] == "finest"
    assert resolved == {
        "community_level": "finest",
        "dynamic_community_selection": False,
    }


async def _exercise_instrumentation(store, llm, embedder):
    with instrument_run(store, llm, embedder) as metrics:
        assert isinstance(embedder, FakeEmbedder)
        assert embedder._supports_batch_embed is True
        store.execute_query("direct")
        store.vector_search("vector")
        with store._transaction() as executor:
            executor.execute_query("tx-1")
            executor.execute_query("tx-2")
        await llm.ainvoke("prompt")
        llm.invoke("prompt")
        await embedder.async_embed_query("one")
        embedder.embed_query("one")
        await embedder._async_embed_batch(["a", "b", "c"])
        snapshot = metrics.snapshot()
        assert metrics.counts["db"] == 4
        assert metrics.counts["llm"] == 2
        assert metrics.counts["embed"] == 3
        assert metrics.counts["embed_texts"] == 5
        assert metrics.store_method_calls["vector_search"] == 1
        assert "vector_search" in metrics.store_method_ms
        assert snapshot["counts"]["db"] == 4
    return metrics


def test_instrument_run_leaf_counts_transactions_and_restoration():
    store = FakeStore()
    llm = FakeLLM()
    embedder = FakeEmbedder()
    metrics = asyncio.run(_exercise_instrumentation(store, llm, embedder))

    assert store.execute_queries == 2
    assert store.vector_searches == 1
    assert store.transaction_queries == 2
    assert "execute_query" not in store.__dict__
    assert "_transaction" not in store.__dict__
    assert "vector_search" not in store.__dict__
    assert "ainvoke" not in llm.__dict__
    assert "invoke" not in llm.__dict__
    assert "async_embed_query" not in embedder.__dict__
    assert "embed_query" not in embedder.__dict__
    assert "_async_embed_batch" not in embedder.__dict__
    assert len(metrics.timings_ms["db"]) == 4
    assert len(metrics.timings_ms["llm"]) == 2
    assert len(metrics.timings_ms["embed"]) == 3
    assert store.vector_search("again")
    assert store.execute_queries == 3


def test_instrument_run_restores_attributes_on_exception():
    store = FakeStore()
    llm = FakeLLM()
    embedder = FakeEmbedder()
    with pytest.raises(RuntimeError):
        with instrument_run(store, llm, embedder):
            with pytest.raises(ValueError):
                with store._transaction() as executor:
                    executor.execute_query("ok")
                    raise ValueError("abort")
            raise RuntimeError("stop")

    assert "execute_query" not in store.__dict__
    assert "_transaction" not in store.__dict__
    assert "vector_search" not in store.__dict__
    assert "ainvoke" not in llm.__dict__
    assert "async_embed_query" not in embedder.__dict__
    assert "_async_embed_batch" not in embedder.__dict__
    assert store.execute_query("after") == [{"query": "after"}]


def test_measure_stage_tracks_delta_counts():
    store = FakeStore()
    with instrument_run(store, None, None) as metrics:
        store.execute_query("before")
        with metrics.measure_stage("work") as sample:
            store.execute_query("inside")
            store.vector_search("inside")
    assert sample.counts["db"] == 2
    assert sample.elapsed_ms >= 0.0
    assert sample.total_ms == sample.elapsed_ms
    assert sample.store_method_calls == {"vector_search": 1}


def test_summarize_timings_and_stage_table():
    stats = summarize_timings([10.0, 20.0, 30.0, 40.0, 100.0])
    assert stats == {"median": 30.0, "min": 10.0, "max": 100.0, "p95": 100.0}
    assert summarize_timings([]) == {"median": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0}
    small = summarize_timings([1.0, 2.0, 3.0, 4.0])
    assert small["median"] == 2.5
    assert small["p95"] == 4.0
    table = format_stage_table([
        {"name": "ingest", "total_ms": 12345.0, "counts": {"db": 2, "llm": 1, "embed": 3, "embed_texts": 4}},
        {"name": "communities", "total_ms": {"median": 500.0}, "counts": {"db": 1}},
    ])
    assert "Stage" in table
    assert "Total s" in table
    assert "ingest" in table
    assert "12.35" in table
    assert "communities" in table
    assert "0.50" in table


def test_latency_corpus_curated_structure_duplicates_and_isolation():
    first = build_latency_corpus()
    second = build_latency_corpus()
    assert first == second
    assert len(first) == 4
    pages = [page for envelope in first for page in envelope["pages"]]
    assert len(pages) == 20
    record_ids = {page["metadata"]["record_id"] for page in pages}
    assert len(record_ids) == 20
    assert all(len(envelope["pages"]) == 5 for envelope in first)

    combined_text = "\n".join(page["text"] for page in pages)
    for org in (
        "Meridian Cloud",
        "Helios Financial",
        "Vanguard Logistics",
        "Cobalt Telecom",
    ):
        assert org in combined_text
        assert org.lower() in combined_text
    for person in ("Elena Vance", "David Park", "Hannah Lindqvist", "Claire Bennett"):
        assert person in combined_text
        assert person.lower() in combined_text
    assert "Atlas Clearing Engine" in combined_text
    assert "atlas clearing engine" in combined_text

    # Returned envelopes must be isolated deep copies.
    first[0]["pages"][0]["text"] = "mutated"
    assert build_latency_corpus()[0]["pages"][0]["text"] != "mutated"


def _sample_graph_document() -> GraphDocument:
    source = SourceReference(document_id="doc-old", chunk_id="chunk-old")
    return GraphDocument(
        document=DocumentRecord(id="doc-old", text_hash="hash", graph_name="old"),
        chunks=[ChunkRecord(id="chunk-old", document_id="doc-old", text="text", index=0, graph_name="old")],
        entities=[EntityRecord(id="entity-old", type="Person", graph_name="old")],
        relationships=[RelationshipRecord(
            id="rel-old", source_id="entity-old", target_id="entity-old", type="REL", graph_name="old",
        )],
        evidence_links=[EvidenceLink(chunk_id="chunk-old", entity_id="entity-old", graph_name="old")],
        claims=[ClaimRecord(
            id="claim-old", entity_id="entity-old", claim_type="fact", description="d",
            source=source, graph_name="old",
        )],
    )


def test_rescope_graph_document_is_non_mutating_and_rewrites_all_records():
    original = _sample_graph_document()
    scoped = rescope_graph_document(original, "new")

    assert scoped is not original
    assert scoped.document.graph_name == "new"
    assert scoped.chunks[0].graph_name == "new"
    assert scoped.entities[0].graph_name == "new"
    assert scoped.relationships[0].graph_name == "new"
    assert scoped.evidence_links[0].graph_name == "new"
    assert scoped.claims[0].graph_name == "new"
    assert scoped.chunks[0] is not original.chunks[0]
    assert scoped.claims[0] is not original.claims[0]

    assert original.document.graph_name == "old"
    assert original.chunks[0].graph_name == "old"
    assert original.entities[0].graph_name == "old"
    assert original.relationships[0].graph_name == "old"
    assert original.evidence_links[0].graph_name == "old"
    assert original.claims[0].graph_name == "old"


def test_default_queries_for_corpus_variants():
    curated = default_queries_for_corpus(artifact=None)
    assert set(curated) == {"local", "global", "drift"}
    combined_text = "\n".join(
        page["text"]
        for envelope in build_latency_corpus()
        for page in envelope["pages"]
    )
    assert "Meridian Latency Spike" in curated["local"]
    assert "Meridian Latency Spike" in combined_text
    assert "BGP Route Leak" in curated["local"]
    assert "BGP Route Leak" in combined_text
    assert "Atlas Clearing Engine" in curated["drift"]
    assert "Atlas Clearing Engine" in combined_text
    assert "Relay Backbone" in curated["drift"]
    assert "Relay Backbone" in combined_text

    movie = default_queries_for_corpus(artifact=harness.Path("movie_graph.json"))
    assert "actors" in movie["local"].lower()
    generic = default_queries_for_corpus(artifact=harness.Path("other.json"))
    assert set(generic) == {"local", "global", "drift"}


def test_schema_v2_report_json_round_trip(tmp_path):
    report = harness.build_report(
        environment={"python": "3.12", "sdk": "0.15.0", "git_sha": "abc1234",
                     "llm_provider": "openai", "llm_model": "llm",
                     "embedder_provider": "openai", "embedder_model": "embed"},
        config={"runs": 1, "warmup": 0, "embedding_dim": 8,
                "concurrency_override": None, "artifact": None,
                "stages": ["ingest"], "modes": ["local"],
                "include_graph_evidence": False, "synthesize_citation_metadata": False},
        backends={"neo4j": {
            "graph_name": "latency-neo4j",
            "resolved_concurrency": {"documents": 1},
            "resolved_config": {"community_level": "coarsest"},
            "corpus": {"documents": 1, "chunks": 1, "entities": 1,
                       "relationships": 0, "evidence_links": 1},
            "stages": {"ingest": {
                "total_ms": {"median": 1.0, "min": 1.0, "max": 1.0, "p95": 1.0},
                "counts": {"db": 1, "llm": 0, "embed": 0, "embed_texts": 0},
            }},
        }},
        created_utc="2026-12-15T00:00:00Z",
    )
    assert report["schema_version"] == 2
    target = tmp_path / "report.json"
    harness.write_report_json(report, target)
    loaded = harness.load_report(target)
    assert loaded == report == json.loads(json.dumps(report))


def _comparison_report(variant: str) -> dict:
    if variant == "baseline":
        environment = {
            "llm_provider": "openai", "llm_model": "model-a",
            "embedder_provider": "openai", "embedder_model": "embed-a",
            "python": "3.12", "sdk": "0.15.0", "git_sha": "old",
        }
        config = {"artifact": None, "embedding_dim": 8}
        stages = {
            "ingest": {
                "total_ms": {"median": 100.0, "min": 90.0, "max": 110.0, "p95": 110.0},
                "counts": {"db": 10, "llm": 2, "embed": 1, "embed_texts": 5},
            },
            "retrieval": {
                "local": {
                    "total_ms": {"median": 50.0, "min": 45.0, "max": 55.0, "p95": 55.0},
                    "counts": {"db": 4, "llm": 1, "embed": 1, "embed_texts": 1},
                },
            },
        }
        concurrency = {
            "documents": 1, "extraction": 5, "summarization": 5,
            "community_reports": 10, "global_map": 5, "drift_actions": 3,
        }
        resolved = {"community_level": "coarsest", "dynamic_community_selection": False,
                    "map_budget_tokens": 12000, "max_map_tokens": None, "primer_top_k": 3}
        backends = {"neo4j": {
            "graph_name": "latency-neo4j", "resolved_concurrency": concurrency,
            "resolved_config": resolved, "corpus": {}, "stages": stages,
        }, "memgraph": {
            "graph_name": "latency-memgraph", "resolved_concurrency": concurrency,
            "resolved_config": resolved, "corpus": {}, "stages": stages,
        }}
    else:
        environment = {
            "llm_provider": "openai", "llm_model": "model-b",
            "embedder_provider": "openai", "embedder_model": "embed-a",
            "python": "3.12", "sdk": "0.15.0", "git_sha": "new",
        }
        config = {"artifact": None, "embedding_dim": 1536}
        stages = {
            "ingest": {
                "total_ms": {"median": 150.0, "min": 140.0, "max": 160.0, "p95": 160.0},
                "counts": {"db": 12, "llm": 3, "embed": 2, "embed_texts": 10},
            },
            "retrieval": {
                "local": {
                    "total_ms": {"median": 25.0, "min": 20.0, "max": 30.0, "p95": 30.0},
                    "counts": {"db": 5, "llm": 1, "embed": 1, "embed_texts": 1},
                },
            },
        }
        concurrency = {
            "documents": 2, "extraction": 5, "summarization": 5,
            "community_reports": 10, "global_map": 16, "drift_actions": 16,
        }
        resolved = {"community_level": "coarsest", "dynamic_community_selection": False,
                    "map_budget_tokens": 12000, "max_map_tokens": None, "primer_top_k": 3}
        backends = {"neo4j": {
            "graph_name": "latency-neo4j", "resolved_concurrency": concurrency,
            "resolved_config": resolved, "corpus": {}, "stages": stages,
        }}
    return harness.build_report(
        environment=environment,
        config=config,
        backends=backends,
        created_utc="2026-12-15T00:00:00Z",
    )


def test_compare_reports_deltas_and_mismatch_flags():
    comparison = harness.compare_reports(
        _comparison_report("baseline"), _comparison_report("new")
    )
    rows = {(row["backend"], row["stage"]): row for row in comparison["rows"]}
    ingest = rows[("neo4j", "ingest")]
    assert ingest["baseline_ms"] == 100.0
    assert ingest["new_ms"] == 150.0
    assert ingest["delta_ms"] == 50.0
    assert ingest["delta_pct"] == 50.0
    assert ingest["count_deltas"] == {"db": 2, "llm": 1, "embed": 1, "embed_texts": 5}
    local = rows[("neo4j", "retrieval.local")]
    assert local["delta_ms"] == -25.0
    assert local["delta_pct"] == -50.0
    assert local["count_deltas"]["db"] == 1

    warnings = "\n".join(comparison["warnings"])
    assert "config mismatch for embedding_dim" in warnings
    assert "environment mismatch for llm_model" in warnings
    assert "neo4j resolved_concurrency mismatch" in warnings
    assert "backend missing in new: memgraph" in warnings

    table = harness.format_compare_table(comparison)
    assert "Base s" in table
    assert "Delta s" in table
    assert "retrieval.local" in table
    assert "+0.05" in table
    assert "+50.00%" in table
    assert "WARNING:" in table


def test_compare_reports_resolved_config_mismatch_and_table(tmp_path):
    baseline = _comparison_report("baseline")
    new = _comparison_report("new")
    new["backends"]["neo4j"]["resolved_config"] = {
        **new["backends"]["neo4j"]["resolved_config"],
        "dynamic_community_selection": True,
    }
    comparison = harness.compare_reports(baseline, new)
    assert any(
        "neo4j resolved_config mismatch" in warning
        for warning in comparison["warnings"]
    )
    assert "WARNING:" in harness.format_compare_table(comparison)
