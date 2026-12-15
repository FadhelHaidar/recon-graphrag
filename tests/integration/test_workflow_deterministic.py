"""Deterministic workflow tests against real graph databases.

Uses fake LLM and embedder with controlled output to exercise the full
pipeline (extraction -> aggregation -> community -> search) against real
Neo4j and Memgraph without provider cost.

Marked with ``@pytest.mark.workflow`` and ``@pytest.mark.database``.
Requires ``RUN_WORKFLOW_INTEGRATION_TESTS=1`` and database env vars.
"""

from __future__ import annotations

import json
import os
import re

import pytest

from recon_graphrag import CommunityPipeline, GraphBuilderPipeline
from recon_graphrag.extraction.schema import (
    GraphSchema,
    NodeType,
    PropertyType,
    RelationshipType,
)
from recon_graphrag.llm.base import LLMResponse, LLMUsage
from recon_graphrag.retrieval.search_drift import DriftSearchRetriever
from recon_graphrag.retrieval.search_global import GlobalSearchRetriever
from recon_graphrag.retrieval.search_local import LocalSearchRetriever
from tests.integration.conftest import scoped_store_context
from tests.integration.support import ensure_indexes, single_count

# Schema
WORKFLOW_SCHEMA = GraphSchema(
    node_types=[
        NodeType(
            label="Person",
            properties=[PropertyType(name="name", type="STRING")],
        ),
        NodeType(
            label="Organization",
            properties=[PropertyType(name="name", type="STRING")],
        ),
        NodeType(
            label="System",
            properties=[PropertyType(name="name", type="STRING")],
        ),
    ],
    relationship_types=[
        RelationshipType(label="WORKS_AT"),
        RelationshipType(label="OPERATES"),
    ],
    patterns=[
        ("Person", "WORKS_AT", "Organization"),
        ("Organization", "OPERATES", "System"),
    ],
)

_WORKFLOW_ANSWER = (
    "Alice Rivera works at Acme Security, and Acme Security operates the "
    "Sentinel monitoring system."
)

_EXTRACTION_RESPONSE = json.dumps({
    "nodes": [
        {
            "id": "person:alice",
            "label": "Person",
            "properties": {
                "name": "Alice Rivera",
                "description": "Alice Rivera works at Acme Security.",
            },
        },
        {
            "id": "org:acme",
            "label": "Organization",
            "properties": {
                "name": "Acme Security",
                "description": "Acme Security operates the Sentinel monitoring system.",
            },
        },
        {
            "id": "system:sentinel",
            "label": "System",
            "properties": {
                "name": "Sentinel",
                "description": "Sentinel is operated by Acme Security.",
            },
        },
    ],
    "relationships": [
        {
            "source_id": "person:alice",
            "target_id": "org:acme",
            "type": "WORKS_AT",
            "properties": {
                "description": "Alice Rivera works at Acme Security.",
                "weight": 1.0,
            },
        },
        {
            "source_id": "org:acme",
            "target_id": "system:sentinel",
            "type": "OPERATES",
            "properties": {
                "description": "Acme Security operates the Sentinel monitoring system.",
                "weight": 1.0,
            },
        },
    ],
})


def _section_after(prompt: str, heading: str) -> str:
    if heading not in prompt:
        return ""
    tail = prompt.split(heading, 1)[1]
    return tail.split("\n## ", 1)[0]


def _reference_ids(prompt: str) -> list[str]:
    section = _section_after(prompt, "## Reference ID allowlist")
    if not section:
        section = _section_after(
            prompt, "## Valid reference IDs (use ONLY these)"
        )
    return [
        match.group(1).strip()
        for match in re.finditer(r"^\s*-\s+(.+?)\s*$", section, re.MULTILINE)
    ]


def _global_map_report_ids(prompt: str) -> list[str]:
    section = _section_after(prompt, "## Community Reports")
    return [
        match.group(1).strip()
        for match in re.finditer(r"^Report (.+):$", section, re.MULTILINE)
    ]


def _primer_report_ids(prompt: str) -> list[str]:
    section = _section_after(prompt, "## Community Reports")
    return [
        match.group(1).strip()
        for match in re.finditer(
            r"^Report (.+?) \(level [^)]+\):$", section, re.MULTILINE
        )
    ]


def _community_report_content(prompt: str) -> str:
    ids = _reference_ids(prompt)
    target_id = ids[0] if ids else ""
    target_type = "relationship" if target_id.count(":") >= 2 else "entity"
    findings = []
    if target_id:
        findings.append({
            "description": (
                "Alice Rivera works at Acme Security and Acme Security "
                "operates Sentinel."
            ),
            "references": [{
                "target_id": target_id,
                "target_type": target_type,
            }],
        })
    return json.dumps({
        "title": "Acme Security workflow community",
        "summary": _WORKFLOW_ANSWER,
        "rating": 7.5,
        "rating_explanation": "The community links the person, organization, and system.",
        "findings": findings or [{
            "description": _WORKFLOW_ANSWER,
            "references": [],
        }],
    })


def _workflow_llm_content(prompt: str) -> str:
    if "Did you miss any entities or relationships?" in prompt:
        return "no"
    if "Extract ONLY the missing entities" in prompt:
        return json.dumps({"nodes": [], "relationships": []})
    if "You are writing a hypothetical community report" in prompt:
        return _WORKFLOW_ANSWER
    if (
        "You are generating a structured community report" in prompt
        or "Your previous report had validation errors" in prompt
    ):
        return _community_report_content(prompt)
    if "Rate the relevance of this community report" in prompt:
        return json.dumps({"reason": "The report covers the workflow entities.", "rating": 5})
    if "You are extracting scored evidence points from community reports." in prompt:
        report_ids = _global_map_report_ids(prompt)
        return json.dumps({
            "points": [{
                "description": _WORKFLOW_ANSWER,
                "score": 90,
                "report_ids": report_ids[:1],
            }],
        })
    if "You are answering a question using community reports from a knowledge graph." in prompt:
        report_ids = _primer_report_ids(prompt)
        return json.dumps({
            "answer": _WORKFLOW_ANSWER,
            "score": 85,
            "follow_ups": ["What system does Acme Security operate?"],
            "report_ids": report_ids[:1],
            "references": [],
        })
    if "You are answering a follow-up question using local graph context." in prompt:
        return json.dumps({
            "answer": _WORKFLOW_ANSWER,
            "score": 75,
            "follow_ups": [],
            "references": [],
        })
    if "Based on the findings below, answer the query." in prompt:
        return _WORKFLOW_ANSWER
    if "You are synthesizing partial answers into a comprehensive final answer." in prompt:
        return _WORKFLOW_ANSWER
    if "You are synthesizing multiple partial answers into a comprehensive final answer." in prompt:
        return _WORKFLOW_ANSWER
    if "Answer the query using the local graph findings." in prompt:
        return _WORKFLOW_ANSWER
    if "Summarize the following observations about a single entity" in prompt:
        return "Alice Rivera works at Acme Security."
    if "Summarize the following observations about a single relationship" in prompt:
        return "Acme Security operates the Sentinel monitoring system."
    if "You are extracting a knowledge graph from text." in prompt:
        return _EXTRACTION_RESPONSE
    return _WORKFLOW_ANSWER


class DeterministicWorkflowLLM:
    """Return prompt-specific deterministic responses for the full workflow."""

    model_name = "deterministic-workflow-fake"
    supports_structured_output = True

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str, **kwargs):
        self.prompts.append(prompt)
        return self._response(prompt)

    async def ainvoke(self, prompt: str, **kwargs):
        self.prompts.append(prompt)
        return self._response(prompt)

    async def aclose(self) -> None:
        return None

    @staticmethod
    def _response(prompt: str) -> LLMResponse:
        return LLMResponse(
            content=_workflow_llm_content(prompt),
            usage=LLMUsage(request_tokens=50, response_tokens=50, total_tokens=100),
            finish_reason="stop",
        )


class DeterministicWorkflowEmbedder:
    """Return fixed-width deterministic vectors without provider calls."""

    model = "deterministic-workflow-embedding"
    _supports_batch_embed = False

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.calls = 0

    def embed_query(self, text: str, **kwargs) -> list[float]:
        self.calls += 1
        return [0.1] * self.dimension

    async def async_embed_query(self, text: str, **kwargs) -> list[float]:
        self.calls += 1
        return [0.1] * self.dimension

    async def aclose(self) -> None:
        return None


def _embedding_dim() -> int:
    return int(os.getenv("EMBEDDING_DIM", "1536"))


def _make_workflow_fixture(backend, graph_name):
    @pytest.fixture
    def fixture():
        with scoped_store_context(
            backend,
            "RUN_WORKFLOW_INTEGRATION_TESTS",
            graph_name,
            "Workflow integration test",
        ) as store:
            yield store, graph_name

    return fixture


neo4j_workflow = _make_workflow_fixture("neo4j", "workflow-deterministic-neo4j")

memgraph_workflow = _make_workflow_fixture("memgraph", "workflow-deterministic-memgraph")


# Pipeline runner
async def _run_deterministic_workflow(store, graph_name: str):
    embedding_dim = _embedding_dim()
    llm = DeterministicWorkflowLLM()
    embedder = DeterministicWorkflowEmbedder(embedding_dim)

    try:
        ensure_indexes(store, embedding_dim)

        builder = GraphBuilderPipeline(
            graph_store=store,
            llm=llm,
            embedder=embedder,
            graph_name=graph_name,
            perform_entity_resolution=False,
        )
        build_result = await builder.build_from_text(
            "Alice Rivera works at Acme Security. Acme Security operates the Sentinel monitoring system.",
            metadata={"source": f"{graph_name}-source", "collection": "workflow-test"},
            schema=WORKFLOW_SCHEMA,
            chunk_size=500,
            chunk_overlap=50,
            max_gleanings=0,
        )

        validation = build_result.get("validation", {})
        for key in ("chunk_count", "entity_count", "evidence_link_count", "entity_relationship_count"):
            assert validation.get(key, 0) > 0, f"Expected {key} > 0, got {validation.get(key)}"

        assert single_count(
            store,
            "MATCH (d:Document {graph_name: $graph_name}) RETURN count(d) AS count",
            graph_name,
        ) == 1
        assert single_count(
            store,
            "MATCH (e:__Entity__ {graph_name: $graph_name}) RETURN count(e) AS count",
            graph_name,
        ) == 3
        assert single_count(
            store,
            "MATCH (c:Chunk {graph_name: $graph_name}) RETURN count(c) AS count",
            graph_name,
        ) >= 1

        entity_types = set()
        result = store.execute_query(
            "MATCH (e:__Entity__ {graph_name: $graph_name}) RETURN DISTINCT labels(e) AS labels",
            {"graph_name": graph_name},
        )
        for row in result:
            for label in row["labels"]:
                if label not in ("__Entity__",):
                    entity_types.add(label)
        assert entity_types == {"Person", "Organization", "System"}, (
            f"Unexpected entity types: {entity_types}"
        )

        rel_types_result = store.execute_query(
            """
            MATCH (a:__Entity__ {graph_name: $graph_name})-[r]->(b:__Entity__ {graph_name: $graph_name})
            WHERE r.graph_name = $graph_name
            RETURN DISTINCT type(r) AS rel_type
            """,
            {"graph_name": graph_name},
        )
        rel_types = {row["rel_type"] for row in rel_types_result}
        assert rel_types == {"WORKS_AT", "OPERATES"}, f"Unexpected relationship types: {rel_types}"

        community = CommunityPipeline(
            graph_store=store,
            llm=llm,
            embedder=embedder,
            relationship_types=["WORKS_AT", "OPERATES"],
            graph_name=graph_name,
        )
        community_result = await community.build()
        assert community_result.get("communities", 0) > 0
        assert community_result.get("reports", 0) > 0
        assert community_result.get("embedded_reports", 0) > 0

        local_search = LocalSearchRetriever(store, llm, embedder, graph_name=graph_name)
        global_search = GlobalSearchRetriever(store, llm, graph_name=graph_name)
        drift_search = DriftSearchRetriever(store, llm, embedder, graph_name=graph_name)

        local_result = await local_search.search("Who works at Acme Security?")
        global_result = await global_search.search(
            "What system does Acme Security operate?",
            community_level="coarsest",
        )
        drift_result = await drift_search.search(
            "Who works at Acme Security and what system does Acme Security operate?"
        )

        for search_result in (local_result, global_result, drift_result):
            assert search_result.answer.strip(), (
                f"Empty answer for {search_result.mode} search"
            )

        print(f"\n  Deterministic workflow PASSED ({graph_name})")
        print(f"  Build: {validation}")
        print(f"  Entity types: {entity_types}")
        print(f"  Relationship types: {rel_types}")
        print(f"  Communities: {community_result.get('communities')}")
        print(f"  Reports: {community_result.get('reports')}")
        print(f"  Embedded reports: {community_result.get('embedded_reports')}")
        for search_result in (local_result, global_result, drift_result):
            print(f"  {search_result.mode} answer: {search_result.answer}")

    finally:
        await llm.aclose()
        await embedder.aclose()


@pytest.mark.integration
@pytest.mark.workflow
@pytest.mark.database
async def test_deterministic_workflow_neo4j(neo4j_workflow):
    store, graph_name = neo4j_workflow
    await _run_deterministic_workflow(store, graph_name)


@pytest.mark.integration
@pytest.mark.workflow
@pytest.mark.database
async def test_deterministic_workflow_memgraph(memgraph_workflow):
    store, graph_name = memgraph_workflow
    await _run_deterministic_workflow(store, graph_name)
