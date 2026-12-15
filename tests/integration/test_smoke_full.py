"""Synthetic end-to-end smoke test.

Uses a compact security/incident corpus with structural-only assertions.
Controlled by ``RUN_E2E_INTEGRATION_TESTS=1``.

Marked ``@pytest.mark.integration`` + ``@pytest.mark.e2e``.
"""

from __future__ import annotations

import pytest

from tests.integration.conftest import scoped_store_context
from tests.integration.factories import get_embedder, get_llm
from recon_graphrag import CommunityPipeline, GraphBuilderPipeline
from recon_graphrag.retrieval.search_drift import DriftSearchRetriever
from recon_graphrag.retrieval.search_global import GlobalSearchRetriever
from recon_graphrag.retrieval.search_local import LocalSearchRetriever
from tests.integration._latency_metrics import format_stage_table, instrument_run
from tests.integration.support import (
    ensure_indexes,
    require_selected_provider_env,
    single_count,
)
from tests.integration.synthetic_e2e_support import (
    SYNTHETIC_COMMUNITY_RELATIONSHIP_TYPES,
    SYNTHETIC_DRIFT_ANSWER_PROMPT,
    SYNTHETIC_GLOBAL_MAP_PROMPT,
    SYNTHETIC_GLOBAL_REDUCE_PROMPT,
    SYNTHETIC_LOCAL_ANSWER_PROMPT,
    SYNTHETIC_PAGES,
    SYNTHETIC_SCHEMA,
    assert_build_validation_positive,
    assert_graph_persisted,
    assert_property_aware_summaries,
)


def _make_store_fixture(backend, graph_name):
    @pytest.fixture
    def fixture():
        with scoped_store_context(
            backend,
            "RUN_E2E_INTEGRATION_TESTS",
            graph_name,
            "Synthetic E2E test",
        ) as store:
            yield store, graph_name

    return fixture


neo4j_e2e = _make_store_fixture("neo4j", "synthetic-e2e-neo4j")

memgraph_e2e = _make_store_fixture("memgraph", "synthetic-e2e-memgraph")


async def _run_synthetic_e2e(store, graph_name: str):
    require_selected_provider_env("Synthetic E2E test")
    llm = get_llm()
    embedder = get_embedder()

    try:
        dimension_probe = await embedder.async_embed_query("probe")
        ensure_indexes(store, len(dimension_probe))

        with instrument_run(store, llm, embedder) as metrics:
            with metrics.measure_stage("ingest") as ingest_stage:
                builder = GraphBuilderPipeline(
                    graph_store=store,
                    llm=llm,
                    embedder=embedder,
                    graph_name=graph_name,
                    entity_resolution_strategy="hybrid",
                    allow_ai_auto_merge=False,
                    embed_chunks=True,
                )
                build_result = (await builder.build_from_documents(
                    [{
                        "pages": SYNTHETIC_PAGES,
                        "metadata": {
                            "source": f"{graph_name}-source",
                            "collection": "e2e-synthetic",
                            "external_id": f"{graph_name}-external",
                        },
                    }],
                    schema=SYNTHETIC_SCHEMA,
                    extract_claims=True,
                    window_size=2,
                    window_overlap=1,
                ))[0]

            validation = build_result.get("validation", {})
            assert_build_validation_positive(validation)

            assert_graph_persisted(store, graph_name)

            assert_property_aware_summaries(store, graph_name)

            chunk_count = single_count(
                store,
                "MATCH (c:Chunk {graph_name: $graph_name}) RETURN count(c) AS count",
                graph_name,
            )
            unembedded_chunks = single_count(
                store,
                "MATCH (c:Chunk {graph_name: $graph_name}) "
                "WHERE c.embedding IS NULL RETURN count(c) AS count",
                graph_name,
            )
            assert chunk_count > 0, "Expected stored chunks"
            assert unembedded_chunks == 0, (
                f"Expected all chunks to carry embeddings, {unembedded_chunks} did not"
            )

            writer_doc = build_result.get("graph_document")
            if writer_doc:
                for rel in writer_doc.relationships:
                    assert rel.observation_count >= 1

            write_stats = build_result.get("extraction", {}).get("write_stats", {})
            claims_written = write_stats.get("claims", 0)
            print(f"Claims written: {claims_written}")

            with metrics.measure_stage("communities") as community_stage:
                community = CommunityPipeline(
                    graph_store=store,
                    llm=llm,
                    embedder=embedder,
                    relationship_types=SYNTHETIC_COMMUNITY_RELATIONSHIP_TYPES,
                    graph_name=graph_name,
                    summarize_concurrency=5,
                )
                community_result = await community.build()
            assert community_result.get("communities", 0) > 0
            assert community_result.get("reports", 0) > 0
            assert community_result.get("embedded_reports", 0) > 0

            local_search = LocalSearchRetriever(
                store, llm, embedder, graph_name=graph_name
            )
            local_search.answer_prompt = SYNTHETIC_LOCAL_ANSWER_PROMPT

            global_search = GlobalSearchRetriever(store, llm, graph_name=graph_name)
            global_search.map_prompt = SYNTHETIC_GLOBAL_MAP_PROMPT
            global_search.reduce_prompt = SYNTHETIC_GLOBAL_REDUCE_PROMPT

            drift_search = DriftSearchRetriever(store, llm, embedder, graph_name=graph_name)
            drift_search.reduce_prompt = SYNTHETIC_DRIFT_ANSWER_PROMPT

            with metrics.measure_stage("retrieval") as retrieval_stage:
                results = [
                    await local_search.search(
                        "Who investigated the suspicious login incident?",
                        synthesize_citation_metadata=True,
                        synthesis_metadata_keys=["record_ids", "collections", "external_id"],
                        include_graph_evidence=True,
                    ),
                    await global_search.search(
                        "What systems and organizations are involved in incident response?",
                        community_level="coarsest",
                        include_graph_evidence=True,
                    ),
                    await drift_search.search(
                        "How does the Identity Gateway connect to the Payments API?",
                        community_level="finest",
                        synthesize_citation_metadata=True,
                        synthesis_metadata_keys=["record_ids", "collections", "external_id"],
                        include_graph_evidence=True,
                    ),
                ]
                dynamic_global_result = await global_search.search(
                    "What systems and organizations are involved in incident response?",
                    dynamic_community_selection=True,
                    include_graph_evidence=True,
                )

            stage_rows = [
                {
                    "name": "ingest",
                    "total_ms": ingest_stage.elapsed_ms,
                    "counts": ingest_stage.counts,
                },
                {
                    "name": "communities",
                    "total_ms": community_stage.elapsed_ms,
                    "counts": community_stage.counts,
                },
                {
                    "name": "retrieval",
                    "total_ms": retrieval_stage.elapsed_ms,
                    "counts": retrieval_stage.counts,
                },
            ]

        for result in results:
            assert result.answer.strip(), f"Empty answer for {result.mode} search"

        # Structured graph evidence must mirror the answered synthesis: entity
        # vertices only, directed edges with both endpoints present, no
        # cross-graph leakage, and provenance that names the searched graph.
        for result in results:
            graph = result.graph
            assert graph, f"Missing graph evidence for {result.mode} search"
            node_ids = {node["id"] for node in graph["nodes"]}
            assert node_ids, f"No nodes for {result.mode} search"
            assert graph["provenance"]["graph_name"] == graph_name
            assert graph["provenance"]["mode"] == result.mode
            for node in graph["nodes"]:
                assert "Community" not in node["labels"], node
            for edge in graph["edges"]:
                assert edge["source"] in node_ids and edge["target"] in node_ids, edge
                assert edge["type"] not in {"IN_COMMUNITY", "FROM_CHUNK", "SOURCED_FROM"}
            assert graph["truncation"]["applied"] in (True, False)

        drift_result = results[2]
        assert "drift_fallback_reason" not in drift_result.metadata
        drift_trace = drift_result.metadata["drift_trace"]
        assert drift_trace["primer_report_ids"]
        # Bounded-round traversal: default 3 rounds x 3 selected questions.
        assert drift_trace["stopping_reason"] in {
            "all_actions_completed",
            "max_llm_calls_reached",
            "max_rounds_reached",
        }
        follow_up_actions = [a for a in drift_trace["actions"] if a["depth"] >= 1]
        assert 0 <= len(follow_up_actions) <= 9, len(follow_up_actions)

        for result in (results[0], results[2]):
            assert result.citations, f"Expected citations for {result.mode} search"
            citation = result.citations[0]
            assert citation.chunk_id
            assert citation.document_id

        global_result = results[1]
        assert global_result.metadata.get("reports_available", 0) > 0
        assert global_result.metadata.get("map_batches", 0) > 0
        assert global_result.metadata.get("elapsed_ms", 0) > 0

        assert dynamic_global_result.answer.strip(), "Empty dynamic global answer"
        dynamic_meta = dynamic_global_result.metadata
        assert dynamic_meta.get("selection_mode") == "dynamic", dynamic_meta
        assert dynamic_meta.get("levels_visited"), dynamic_meta
        assert dynamic_meta.get("reports_rated", 0) > 0, dynamic_meta
        stored_report_rows = store.execute_query(
            "MATCH (c:Community {graph_name: $graph_name}) "
            "WHERE coalesce(c.report_text, '') <> '' "
            "RETURN c.id AS id, c.level AS level",
            {"graph_name": graph_name},
        )
        stored_reports = {
            (str(row["id"]), int(row["level"])) for row in stored_report_rows
        }
        for key in dynamic_meta.get("selected_report_keys", []):
            assert (str(key["community_id"]), int(key["level"])) in stored_reports, (
                f"selected report {key} is not a stored report"
            )

        import json

        def safe(text: str, limit: int = 0) -> str:
            text = text.encode("ascii", "replace").decode("ascii")
            if limit and len(text) > limit:
                text = text[:limit] + f"... ({len(text) - limit} chars truncated)"
            return text

        separator = "=" * 70
        section = "-" * 70

        report: dict = {
            "backend": graph_name,
            "build": validation,
            "communities": community_result,
            "stage_latency": [
                {
                    "stage": row["name"],
                    "total_ms": round(float(row["total_ms"]), 2),
                    "counts": row["counts"],
                }
                for row in stage_rows
            ],
            "dynamic_global": {
                "selection_mode": dynamic_meta.get("selection_mode"),
                "levels_visited": dynamic_meta.get("levels_visited"),
                "reports_rated": dynamic_meta.get("reports_rated"),
                "selected_report_keys": dynamic_meta.get("selected_report_keys"),
            },
            "searches": [],
        }

        for r in results:
            entry: dict = {
                "mode": r.mode,
                "answer": r.answer,
                "context_chars": len(r.context) if r.context else 0,
                "citations_count": len(r.citations),
                "citations": [
                    {
                        "document_id": c.document_id,
                        "chunk_id": c.chunk_id,
                        "document_name": c.document_name,
                        "excerpt": c.excerpt,
                        "metadata": c.metadata,
                    }
                    for c in r.citations
                ],
                "metadata": r.metadata,
            }
            report["searches"].append(entry)

        print(f"\n{separator}")
        print(f"  E2E SEARCH REPORT: {graph_name}")
        print(separator)

        print(f"\n{section}")
        print("  STAGE LATENCY & CALL COUNTS")
        print(section)
        print(format_stage_table(stage_rows))

        print(f"\n{section}")
        print("  BUILD")
        print(section)
        print(json.dumps(report["build"], indent=2, default=str))

        print(f"\n{section}")
        print("  COMMUNITIES")
        print(section)
        print(json.dumps(report["communities"], indent=2, default=str))

        for entry in report["searches"]:
            mode = entry["mode"].upper()
            print(f"\n{separator}")
            print(f"  SEARCH MODE: {mode}")
            print(separator)

            print(f"\n  ANSWER:")
            print(f"  {safe(entry['answer'])}")

            print(f"\n  CITATIONS: {entry['citations_count']}")
            for i, c in enumerate(entry["citations"]):
                print(f"    [{i}] {c['document_id']}  |  {c['chunk_id']}")
                if c["document_name"]:
                    print(f"        name:     {c['document_name']}")
                if c["excerpt"]:
                    print(f"        excerpt:  {safe(c['excerpt'], 200)}")
                if c["metadata"]:
                    filtered = {
                        k: v for k, v in c["metadata"].items()
                        if k in ("record_ids", "collections", "external_id",
                                 "source", "page_start", "page_end")
                    }
                    if filtered:
                        print(f"        metadata: {json.dumps(filtered, default=str)}")

            print(f"\n  METADATA:")
            md = entry["metadata"]
            for k, v in md.items():
                if k == "drift_trace":
                    print(f"    drift_trace:")
                    if isinstance(v, dict):
                        for tk, tv in v.items():
                            if tk == "actions" and isinstance(tv, list):
                                print(f"      actions: {len(tv)}")
                                for a in tv:
                                    if isinstance(a, dict):
                                        print(f"        - id={a.get('id')}  depth={a.get('depth')}  "
                                              f"score={a.get('score')}  status={a.get('status')}")
                                        print(f"          query:  {safe(a.get('query', ''), 120)}")
                                        print(f"          answer: {safe(a.get('answer', ''), 120)}")
                            else:
                                val = safe(str(tv), 200) if isinstance(tv, str) else tv
                                print(f"      {tk}: {val}")
                    else:
                        print(f"      {safe(str(v), 200)}")
                elif k in ("context", "answer_synthesis_context"):
                    val_str = safe(str(v), 500)
                    print(f"    {k}: ({len(str(v))} chars) {val_str}")
                else:
                    print(f"    {k}: {v}")

            if entry["context_chars"]:
                print(f"\n  CONTEXT: {entry['context_chars']} chars")

    finally:
        for resource in (llm, embedder):
            close = getattr(resource, "aclose", None)
            if callable(close):
                await close()


@pytest.mark.integration
@pytest.mark.e2e
async def test_synthetic_e2e_neo4j(neo4j_e2e):
    store, graph_name = neo4j_e2e
    await _run_synthetic_e2e(store, graph_name)


@pytest.mark.integration
@pytest.mark.e2e
async def test_synthetic_e2e_memgraph(memgraph_e2e):
    store, graph_name = memgraph_e2e
    await _run_synthetic_e2e(store, graph_name)
