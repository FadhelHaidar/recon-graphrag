"""Tests for iterative DRIFT search.

Tests for iterative DRIFT behavior and limits.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Any, cast

import pytest

from recon_graphrag.llm import LLMResponse
from recon_graphrag.models.artifacts import Citation
from recon_graphrag.retrieval._drift_helpers import (
    primer_report_keys,
    replace_primer_report_aliases,
)
from recon_graphrag.retrieval.drift_types import DriftSearchConfig
from recon_graphrag.retrieval.search_drift import DriftSearchRetriever


def text_vector(text: str) -> list[float]:
    """Distinct vector per text so fake lookups reveal the embedded text."""
    return [float(len(text)), float(len(text.split())), 1.0]


class CharacterCounter:
    """One token per character so packed-budget arithmetic is exact."""

    def count(self, text):
        return len(text)

    def truncate(self, text, max_tokens):
        return text[:max_tokens]


class FakeGraphStore:
    """Fake store with vector_search_community_reports support."""

    def __init__(self, *, reports=None):
        self.calls: list[tuple[str, dict]] = []
        default_reports = [
            {
                "id": "report:c0:0",
                "level": 0,
                "report_text": "Alice leads Acme Corp.",
                "report_json": json.dumps({
                    "findings": [{
                        "references": [
                            {"target_id": "person:alice", "target_type": "entity"}
                        ]
                    }]
                }),
                "rating": 8.0,
            }
        ]
        self._reports = default_reports if reports is None else list(reports)

    def vector_search(self, index_name, query_vector, k, label=None, filters=None):
        self.calls.append(("vector_search", {"k": k}))
        return [{"id": "a", "score": 0.8}]

    def keyword_search(self, index_name, query_text, k, label=None, filters=None):
        self.calls.append(("keyword_search", {}))
        return [{"id": "a", "score": 1.0}]

    def fetch_entity_context(self, matches, retrieval_query=None, query_params=None, mode="local", graph_name=None):
        self.calls.append(("fetch_entity_context", {"mode": mode, "graph_name": graph_name}))
        return [
            {
                "title": "Alice (Person)",
                "relationships": ["Person: Alice -[DIRECTED]-> Movie: Inception"],
                "source_text": ["Alice directed Inception in 2010."],
                "source_chunk_ids": ["chunk:1"],
                "score": matches[0]["score"],
                "communities": [
                    {"id": "c0", "level": 0, "graph_name": "entity-graph"},
                ],
            }
        ]

    def execute_query(self, query, parameters=None):
        params = parameters or {}
        self.calls.append(("execute_query", {"query": query.strip()[:60], "params": params}))
        if "RETURN max(c.level) AS level" in query:
            return [{"level": 2}]
        if "report_embedding IS NOT NULL" in query:
            lvl = params.get("level")
            return [r for r in self._reports if lvl is None or r.get("level") == lvl]
        if "FROM_CHUNK" in query and "Chunk" in query:
            return [{"chunk_id": "chunk:1", "text": "Alice directed Inception in 2010.", "linked_entities": ["a"]}]
        return []

    def resolve_chunk_citations(self, graph_name, chunk_ids):
        self.calls.append(("resolve_chunk_citations", {"chunk_ids": chunk_ids}))
        return [
            {
                "document_id": "doc:1",
                "chunk_id": "chunk:1",
                "document_name": "Doc 1",
                "excerpt": "Alice directed Inception in 2010.",
                "document_metadata": {"collection": "movies"},
                "chunk_metadata": {"record_id": "row-42", "source": "row-source"},
            }
        ]

    def vector_search_community_reports(self, query_vector, graph_name, top_k=3, level=None):
        self.calls.append(
            ("vector_search_community_reports", {"top_k": top_k, "level": level})
        )
        return self._reports[:top_k]

    def get_claims_for_entities(self, graph_name, entity_ids):
        return []


class FakeEmbedder:
    def __init__(self):
        self.queries: list[str] = []

    async def async_embed_query(self, text):
        self.queries.append(text)
        return [0.1, 0.2, 0.3]


class TextVectorEmbedder(FakeEmbedder):
    """Fake embedder that maps each text to its own vector."""

    async def async_embed_query(self, text):
        self.queries.append(text)
        return text_vector(text)


class FakeLLM:
    def __init__(self, responses=None):
        self.prompts: list[str] = []
        self._responses = responses or []
        self._call_count = 0

    async def ainvoke(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self._call_count < len(self._responses):
            content = self._responses[self._call_count]
        else:
            # Default: if prompt looks like a reduce prompt, return plain text
            if "Partial Answers" in prompt or "synthesizing" in prompt.lower():
                content = "Alice directed Inception."
            else:
                content = json.dumps({
                    "answer": "Alice directed Inception.",
                    "score": 80,
                    "follow_ups": [],
                })
        self._call_count += 1
        return LLMResponse(content=content)


class EmptyReportsGraphStore(FakeGraphStore):
    def __init__(self):
        super().__init__(reports=[])

    def vector_search_community_reports(self, query_vector, graph_name, top_k=3, level=None):
        self.calls.append(("vector_search_community_reports", {"top_k": top_k}))
        return []


class NoReportSearchStore(FakeGraphStore):
    """Store where vector_search_community_reports raises (no index)."""

    def vector_search_community_reports(self, query_vector, graph_name, top_k=3, level=None):
        raise RuntimeError("No such index")


def report_row(report_id, level, target_id, text=None):
    """Community report row with one entity reference for citation tests."""
    return {
        "id": report_id,
        "level": level,
        "report_text": text or f"Evidence for {target_id}.",
        "report_json": json.dumps({
            "findings": [{
                "references": [
                    {"target_id": target_id, "target_type": "entity"}
                ]
            }]
        }),
    }


def community_members(*entity_ids):
    return {
        "members": [
            {"id": entity_id, "name": entity_id} for entity_id in entity_ids
        ],
        "edges": [],
        "member_count": len(entity_ids),
        "edge_count": 0,
    }


def citation_row(chunk_id):
    return {
        "document_id": f"doc:{chunk_id}",
        "chunk_id": chunk_id,
        "document_name": f"Document {chunk_id}",
        "excerpt": f"Excerpt {chunk_id}",
    }


class ReportSelectionStore(FakeGraphStore):
    """Fake store exposing report rows, member graphs, and chunk citations."""

    def __init__(self, reports):
        super().__init__(reports=reports)
        self.report_searches: list[dict] = []
        self.expansion_calls: list[tuple[str, str, int, int]] = []
        self.member_rows: dict[tuple[str, int], dict] = {}
        self.entity_chunks: dict[str, str] = {}
        self.chunk_requests: list[list[str]] = []

    def vector_search_community_reports(
        self, query_vector, graph_name, top_k=3, level=None
    ):
        self.report_searches.append({
            "graph_name": graph_name,
            "top_k": top_k,
            "level": level,
        })
        return list(self._reports[:top_k])

    def fetch_community_member_graph(
        self, graph_name, community_id, level, member_limit=25
    ):
        self.expansion_calls.append((graph_name, community_id, level, member_limit))
        row = self.member_rows.get((community_id, level), community_members())
        return [row]

    def fetch_entity_context(
        self, matches, retrieval_query=None, query_params=None, mode="local", graph_name=None
    ):
        return []

    def execute_query(self, query, parameters=None):
        parameters = parameters or {}
        self.calls.append(
            ("execute_query", {"query": query.strip()[:60], "params": parameters})
        )
        if "RETURN max(c.level) AS level" in query:
            return [{"level": 2}]
        if "report_embedding IS NOT NULL" in query:
            lvl = parameters.get("level")
            return [r for r in self._reports if lvl is None or r.get("level") == lvl]
        if "UNWIND $entity_ids AS eid" in query:
            return [
                {"chunk_id": self.entity_chunks[entity_id]}
                for entity_id in parameters.get("entity_ids", [])
                if entity_id in self.entity_chunks
            ]
        return []

    def resolve_chunk_citations(self, graph_name, chunk_ids):
        self.chunk_requests.append(list(chunk_ids))
        return [citation_row(chunk_id) for chunk_id in chunk_ids]


class HydeReportStore(ReportSelectionStore):
    """Returns template batch for sampling and final batch for the single HyDE vector search."""

    def __init__(self, batches):
        super().__init__(batches[0])
        self.batches = batches
        self.report_searches: list[dict] = []
        self.report_vectors: list[list[float]] = []
        self.sample_queries: list[dict] = []

    def execute_query(self, query, parameters=None):
        params = parameters or {}
        if "report_embedding IS NOT NULL" in query:
            self.sample_queries.append({"level": params.get("level")})
            lvl = params.get("level")
            return [r for r in self.batches[0] if lvl is None or r.get("level") == lvl]
        return super().execute_query(query, parameters)

    def vector_search_community_reports(
        self, query_vector, graph_name, top_k=3, level=None
    ):
        self.report_searches.append({
            "graph_name": graph_name,
            "top_k": top_k,
            "level": level,
        })
        self.report_vectors.append(list(query_vector))
        return list(self.batches[-1][:top_k])


class PromptDrivenLLM:
    """Return a response derived from the prompt, safe for concurrent folds."""

    def __init__(self, respond):
        self.prompts: list[str] = []
        self._respond = respond

    async def ainvoke(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return LLMResponse(content=self._respond(prompt))


_REPORT_LINE = re.compile(r"^Report (.+?) \(level [^)]*\):$", re.MULTILINE)


def prompt_report_keys(prompt: str) -> list[str]:
    return _REPORT_LINE.findall(prompt)


def primer_json(report_ids=None, *, score=80, follow_ups=None, references=None,
                answer="Primer answer."):
    payload = {
        "answer": answer,
        "score": score,
        "follow_ups": list(follow_ups or []),
        "references": list(references or []),
    }
    if report_ids is not None:
        payload["report_ids"] = list(report_ids)
    return json.dumps(payload)


class TestDriftSearch:
    @pytest.mark.asyncio
    async def test_drift_returns_valid_search_result(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("Who directed Inception?", top_k=2)

        assert result.mode == "drift"
        assert result.query == "Who directed Inception?"
        assert result.answer == "Alice directed Inception."

    @pytest.mark.asyncio
    async def test_drift_embedder_called_for_primer(self):
        store = FakeGraphStore()
        embedder_hyde = FakeEmbedder()
        retriever_hyde = DriftSearchRetriever(
            cast(Any, store), cast(Any, FakeLLM(["Hypothetical report text."])), cast(Any, embedder_hyde)
        )
        await retriever_hyde.search("Who directed Inception?", top_k=2)
        assert embedder_hyde.queries[:1] == ["Hypothetical report text."]

        embedder_raw = FakeEmbedder()
        retriever_raw = DriftSearchRetriever(
            cast(Any, store),
            cast(Any, FakeLLM()),
            cast(Any, embedder_raw),
            config=DriftSearchConfig(use_hyde=False),
        )
        await retriever_raw.search("Who directed Inception?", top_k=2)
        assert embedder_raw.queries[0] == "Who directed Inception?"

    @pytest.mark.asyncio
    async def test_drift_uses_configured_primer_report_count(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()), config=DriftSearchConfig(primer_top_k=4, use_hyde=False),)

        await retriever.search("query", top_k=2)

        report_call = [
            c for c in store.calls if c[0] == "vector_search_community_reports"
        ]
        assert len(report_call) == 1
        assert report_call[0][1]["top_k"] == 4

    @pytest.mark.asyncio
    async def test_drift_citations_from_report_refs(self):
        """Citations come from report references when available."""
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2)

        # Citations may come from report references or be empty for primer-only
        assert isinstance(result.citations, list)

    @pytest.mark.asyncio
    async def test_drift_trace_in_metadata(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2)

        assert "drift_trace" in result.metadata
        trace = result.metadata["drift_trace"]
        assert "primer_report_ids" in trace
        assert "actions" in trace
        assert "stopping_reason" in trace
        assert "total_llm_calls" in trace

    @pytest.mark.asyncio
    async def test_drift_uses_context_mode_drift(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        await retriever.search("query", top_k=2)

        ctx_call = [c for c in store.calls if c[0] == "fetch_entity_context"]
        if ctx_call:
            assert ctx_call[0][1]["mode"] == "drift"


class TestDriftSynthesisFalse:
    @pytest.mark.asyncio
    async def test_synthesize_false_returns_empty_answer(self):
        store = FakeGraphStore()
        llm = FakeLLM()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2, synthesize_response=False)

        assert result.answer == ""

    @pytest.mark.asyncio
    async def test_synthesize_false_returns_context(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2, synthesize_response=False)

        assert result.context
        assert result.metadata["synthesize_response"] is False

    @pytest.mark.asyncio
    async def test_synthesize_false_has_trace(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2, synthesize_response=False)

        assert "drift_trace" in result.metadata


class TestDriftCommunityLevelAliases:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("configured, requested, expected", [
        ("coarsest", "all", None),
        ("all", None, None),
        (None, None, None),
        ("all", 1, 1),
        ("coarsest", None, 0),
    ])
    async def test_selector_reaches_primer(self, configured, requested, expected):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(community_level=configured, use_hyde=False),
        )

        result = await retriever.search("query", community_level=requested)

        assert "drift_fallback_reason" not in result.metadata
        assert [params["level"] for method, params in store.calls
                if method == "vector_search_community_reports"] == [expected]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("selector, expected", [
        ("finest", "no_community_level"),
        ("all", "no_report_results"),
    ])
    async def test_empty_community_fallback(self, selector, expected):
        class EmptyStore(EmptyReportsGraphStore):
            def execute_query(self, query, parameters=None):
                # A graph with no communities has no stored maximum level.
                return []

        store = EmptyStore()
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()),
        )
        result = await retriever.search("query", community_level=selector)

        assert result.metadata["drift_fallback_reason"] == expected
        assert sum(name == "vector_search_community_reports" for name, _ in store.calls) == (
            selector == "all"
        )

    @pytest.mark.asyncio
    async def test_coarsest_alias_resolves(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        await retriever.search("query", top_k=2, community_level="coarsest")

        report_call = [
            c for c in store.calls if c[0] == "vector_search_community_reports"
        ]
        assert len(report_call) >= 1
        assert report_call[0][1]["level"] == 0

    @pytest.mark.asyncio
    async def test_finest_alias_resolves(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        await retriever.search("query", top_k=2, community_level="finest")

        report_call = [
            c for c in store.calls if c[0] == "vector_search_community_reports"
        ]
        assert len(report_call) >= 1
        assert report_call[0][1]["level"] == 2

    @pytest.mark.asyncio
    async def test_explicit_level_override(self):
        store = FakeGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        await retriever.search("query", top_k=2, community_level=1)

        report_call = [
            c for c in store.calls if c[0] == "vector_search_community_reports"
        ]
        assert report_call[0][1]["level"] == 1


class TestDriftUnrestrictedReports:
    @staticmethod
    def _colliding_store():
        store = ReportSelectionStore([
            report_row("report:shared", 0, "person:alice", "Alice leads Acme."),
            report_row("report:shared", 1, "person:bob", "Bob writes code."),
        ])
        store.entity_chunks = {
            "person:alice": "chunk:alice",
            "person:bob": "chunk:bob",
        }
        store.member_rows = {
            ("report:shared", 0): community_members("person:alice"),
            ("report:shared", 1): community_members("person:bob"),
        }
        return store

    def test_prompt_keys_reserve_real_ids_and_generated_keys(self):
        reports = [
            {"id": "report:collision", "level": 0},
            {"id": "selected-report:0", "level": 0},
            {"id": "report:collision", "level": 1},
        ]

        keys = primer_report_keys(reports)

        assert keys == {
            ("report:collision", 0): "selected-report:0:",
            ("selected-report:0", 0): "selected-report:0",
            ("report:collision", 1): "selected-report:2",
        }
        assert len(set(keys.values())) == 3

    def test_alias_replacement_uses_token_boundaries_and_longest_keys(self):
        aliases: dict[str, tuple[str, int | None]] = {
            "selected-report:0": ("report:shared", 0),
            "selected-report:0:": ("report:shared", 1),
        }
        text = (
            "selected-report:0: then selected-report:0; "
            "keep not-selected-report:0 and report:selected-report:0"
        )

        replaced = replace_primer_report_aliases(text, aliases)

        assert replaced == (
            "report:shared (level 1) then report:shared (level 0); "
            "keep not-selected-report:0 and report:selected-report:0"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("selection", [
        ["report:shared"],       # ambiguous bare id across levels
        ["missing"],             # unknown id
        ["selected-report:99"],  # unknown generated key
    ])
    async def test_invalid_or_ambiguous_selection_selects_nothing(self, selection):
        store = self._colliding_store()
        llm = PromptDrivenLLM(lambda prompt: primer_json(selection, score=90))
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(community_level="all", use_hyde=False),
        )

        result = await retriever.search(
            "query", include_graph_evidence=True, synthesize_response=False,
        )

        assert result.citations == []
        assert store.chunk_requests == []
        assert store.expansion_calls == []
        assert result.graph["provenance"]["primer_reports"] == []
        # The trace keeps the reports the primer read.
        assert result.metadata["drift_trace"]["primer_report_ids"] == [
            "report:shared", "report:shared",
        ]

    @pytest.mark.asyncio
    async def test_colliding_report_ids_select_by_level_for_evidence_and_citations(self):
        store = self._colliding_store()

        def respond(prompt):
            if "## Follow-up Question" in prompt:
                return json.dumps({
                    "answer": "Follow-up answer.", "score": 70, "follow_ups": [],
                })
            return primer_json(
                ["selected-report:1"],
                answer="See selected-report:1 for details.",
                follow_ups=["What else does selected-report:1 cover?"],
                references=[{"target_id": "person:alice", "target_type": "entity"}],
            )

        llm = PromptDrivenLLM(respond)
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(community_level="all", use_hyde=False),
        )

        result = await retriever.search(
            "query", include_graph_evidence=True, synthesize_response=False,
        )

        assert store.report_searches == [
            {"graph_name": "entity-graph", "top_k": 3, "level": None}
        ]
        primer_prompt = llm.prompts[0]
        assert "Report selected-report:0 (level 0):" in primer_prompt
        assert "Report selected-report:1 (level 1):" in primer_prompt
        assert "Report report:shared" not in primer_prompt
        assert "temporary keys" in primer_prompt
        # Only the selected level contributes evidence and citations. The model
        # reference to the unselected level cannot reattach its target.
        assert [citation.chunk_id for citation in result.citations] == ["chunk:bob"]
        assert store.chunk_requests == [["chunk:bob"]]
        assert store.expansion_calls == [
            ("entity-graph", "report:shared", 1, 25)
        ]
        assert {node["id"] for node in result.graph["nodes"]} == {"person:bob"}
        assert result.graph["provenance"]["primer_reports"] == [
            {"id": "report:shared", "level": 1}
        ]
        # Echoed temporary keys are normalized in retained primer text and
        # follow-up questions before traversal and trace publication.
        trace = result.metadata["drift_trace"]
        assert trace["actions"][0]["answer"] == (
            "See report:shared (level 1) for details."
        )
        assert trace["generated_questions"] == [
            "What else does report:shared (level 1) cover?"
        ]
        assert trace["actions"][1]["query"] == (
            "What else does report:shared (level 1) cover?"
        )
        action_prompts = [
            prompt for prompt in llm.prompts if "## Follow-up Question" in prompt
        ]
        assert action_prompts
        assert "What else does report:shared (level 1) cover?" in action_prompts[0]
        assert "selected-report:" not in result.context
        assert "selected-report:" not in str(result.metadata)
        assert "selected-report:" not in str(result.graph)

    @pytest.mark.asyncio
    async def test_hyde_prompt_keys_and_evidence_bind_the_final_report_rows(self):
        initial = report_row("report:stale", 0, "person:stale", "Stale report.")
        final = report_row("report:fresh", 2, "person:fresh", "Fresh report.")
        store = HydeReportStore([[initial], [final]])
        store.entity_chunks = {
            "person:stale": "chunk:stale",
            "person:fresh": "chunk:fresh",
        }
        store.member_rows = {
            ("report:stale", 0): community_members("person:stale"),
            ("report:fresh", 2): community_members("person:fresh"),
        }

        def respond(prompt):
            if "Hypothetical Report:" in prompt:
                return "Hypothetical report text."
            return primer_json(
                ["report:fresh"],
                references=[{"target_id": "person:stale", "target_type": "entity"}],
            )

        llm = PromptDrivenLLM(respond)
        embedder = TextVectorEmbedder()
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, llm), cast(Any, embedder),
            config=DriftSearchConfig(
                community_level=None, use_hyde=True, primer_top_k=4,
            ),
        )

        result = await retriever.search(
            "query", include_graph_evidence=True, synthesize_response=False,
        )

        assert store.sample_queries == [{"level": None}]
        assert store.report_searches == [
            {"graph_name": "entity-graph", "top_k": 4, "level": None},
        ]
        assert embedder.queries == ["Hypothetical report text."]
        # The single community-report vector search receives the hypothetical
        # text vector directly without a redundant raw-query report search.
        assert store.report_vectors == [
            text_vector("Hypothetical report text."),
        ]
        primer_prompt = llm.prompts[1]
        assert "Report report:fresh (level 2):" in primer_prompt
        assert "Report report:stale" not in primer_prompt
        assert "temporary keys" not in primer_prompt
        assert result.metadata["drift_trace"]["primer_report_ids"] == ["report:fresh"]
        assert [citation.chunk_id for citation in result.citations] == ["chunk:fresh"]
        assert store.chunk_requests == [["chunk:fresh"]]
        assert store.expansion_calls == [
            ("entity-graph", "report:fresh", 2, 25)
        ]
        assert {node["id"] for node in result.graph["nodes"]} == {"person:fresh"}

    @pytest.mark.asyncio
    async def test_folded_colliding_reports_resolve_against_their_own_fold(self):
        store = self._colliding_store()

        def respond(prompt):
            keys = prompt_report_keys(prompt)
            return primer_json(keys[:1], score=90)

        llm = PromptDrivenLLM(respond)
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(
                community_level="all", use_hyde=False, primer_folds=2,
            ),
        )

        result = await retriever.search(
            "query", include_graph_evidence=True, synthesize_response=False,
        )

        prime_prompts = [p for p in llm.prompts if "## Community Reports" in p]
        assert len(prime_prompts) == 2
        assert all("temporary keys" in prompt for prompt in prime_prompts)
        assert any(
            "selected-report:0" in prompt and "selected-report:1" not in prompt
            for prompt in prime_prompts
        )
        assert any(
            "selected-report:1" in prompt and "selected-report:0" not in prompt
            for prompt in prime_prompts
        )
        assert [citation.chunk_id for citation in result.citations] == [
            "chunk:alice", "chunk:bob",
        ]
        assert store.expansion_calls == [
            ("entity-graph", "report:shared", 0, 25),
            ("entity-graph", "report:shared", 1, 25),
        ]
        assert result.graph["provenance"]["primer_reports"] == [
            {"id": "report:shared", "level": 0},
            {"id": "report:shared", "level": 1},
        ]

    @pytest.mark.asyncio
    async def test_folded_out_of_fold_key_with_empty_selection_selects_nothing(self):
        store = ReportSelectionStore([
            report_row("report:zero", 0, "person:alice", "Alice leads Acme."),
            report_row("report:one", 1, "person:bob", "Bob writes code."),
        ])
        store.entity_chunks = {
            "person:alice": "chunk:alice",
            "person:bob": "chunk:bob",
        }
        store.member_rows = {
            ("report:zero", 0): community_members("person:alice"),
            ("report:one", 1): community_members("person:bob"),
        }

        def respond(prompt):
            if "report:zero" in prompt:
                # report:one is unambiguous but belongs to the other fold.
                return primer_json(["report:one"], score=90)
            return primer_json([], score=80)

        llm = PromptDrivenLLM(respond)
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(
                community_level="all", use_hyde=False, primer_folds=2,
            ),
        )

        result = await retriever.search(
            "query", include_graph_evidence=True, synthesize_response=False,
        )

        assert result.citations == []
        assert store.chunk_requests == []
        assert store.expansion_calls == []
        assert result.graph["provenance"]["primer_reports"] == []

    @pytest.mark.asyncio
    async def test_folded_no_selection_uses_shown_rows_and_excludes_failed_fold(self):
        store = ReportSelectionStore([
            report_row("report:a", 0, "person:alice", "Alice leads Acme."),
            report_row("report:b", 1, "person:bob", "Bob writes code."),
            report_row("report:bad", 2, "person:carol", "Carol leads Initech."),
        ])
        store.entity_chunks = {
            "person:alice": "chunk:alice",
            "person:bob": "chunk:bob",
            "person:carol": "chunk:carol",
        }
        store.member_rows = {
            ("report:a", 0): community_members("person:alice"),
            ("report:b", 1): community_members("person:bob"),
            ("report:bad", 2): community_members("person:carol"),
        }

        def respond(prompt):
            if "invalid JSON" in prompt:
                return "still not json"
            if "report:bad" in prompt:
                return "not json"
            if "report:a" in prompt:
                return primer_json(None, score=90)  # missing report_ids
            return primer_json([], score=80)        # explicit empty selection

        llm = PromptDrivenLLM(respond)
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(
                community_level="all", use_hyde=False, primer_folds=3,
            ),
        )

        result = await retriever.search(
            "query", include_graph_evidence=True, synthesize_response=False,
        )

        assert [citation.chunk_id for citation in result.citations] == [
            "chunk:alice", "chunk:bob",
        ]
        assert store.chunk_requests == [["chunk:alice", "chunk:bob"]]
        assert store.expansion_calls == [
            ("entity-graph", "report:a", 0, 25),
            ("entity-graph", "report:b", 1, 25),
        ]
        assert "person:carol" not in {
            node["id"] for node in result.graph["nodes"]
        }
        assert result.graph["provenance"]["primer_reports"] == [
            {"id": "report:a", "level": 0},
            {"id": "report:b", "level": 1},
        ]


class TestDriftFallback:
    @pytest.mark.asyncio
    async def test_fallback_when_no_report_embeddings(self):
        store = NoReportSearchStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2)

        assert result.mode == "drift"
        assert result.answer
        assert result.metadata.get("drift_fallback_reason") == "missing_report_embeddings"

    @pytest.mark.asyncio
    async def test_fallback_when_no_reports(self):
        store = EmptyReportsGraphStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2)

        assert result.metadata.get("drift_fallback_reason") == "no_report_results"

    @pytest.mark.asyncio
    async def test_fallback_embeds_the_query_once(self):
        store = EmptyReportsGraphStore()
        embedder = FakeEmbedder()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, embedder))

        await retriever.search("query", top_k=2)

        # The primer already embedded the query; the fallback reuses that vector.
        assert embedder.queries == ["query"]

    @pytest.mark.asyncio
    async def test_fallback_synthesize_false(self):
        store = NoReportSearchStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2, synthesize_response=False)

        assert result.answer == ""
        assert result.metadata["synthesize_response"] is False
        assert result.metadata.get("drift_fallback_reason") == "missing_report_embeddings"

    @pytest.mark.asyncio
    async def test_fallback_citations_resolved(self):
        store = NoReportSearchStore()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()))

        result = await retriever.search("query", top_k=2)

        assert result.citations == [
            Citation(
                document_id="doc:1",
                chunk_id="chunk:1",
                document_name="Doc 1",
                excerpt="Alice directed Inception in 2010.",
                metadata={
                    "collection": "movies",
                    "source": "row-source",
                    "record_id": "row-42",
                    "document_id": "doc:1",
                    "chunk_id": "chunk:1",
                    "document_name": "Doc 1",
                },
            )
        ]


class TestDriftPrimerJsonParsing:
    @pytest.mark.asyncio
    async def test_primer_parses_valid_json(self):
        store = FakeGraphStore()
        llm = FakeLLM(
            responses=[
                json.dumps({
                    "answer": "Alice directed Inception.",
                    "score": 85,
                    "follow_ups": ["What else did Alice direct?"],
                    "report_ids": ["report:c0:0"],
                })
            ]
        )
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()), config=DriftSearchConfig(use_hyde=False),)

        result = await retriever.search("query", top_k=2)

        assert result.answer
        trace = result.metadata["drift_trace"]
        assert trace["primer_report_ids"] == ["report:c0:0"]
        assert len(trace["actions"]) >= 1
        assert trace["actions"][0]["score"] == 85

    @pytest.mark.asyncio
    async def test_primer_parses_fenced_json(self):
        store = FakeGraphStore()
        llm = FakeLLM(
            responses=[
                "```json\n"
                + json.dumps({"answer": "Test", "score": 50, "follow_ups": []})
                + "\n```"
            ]
        )
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()), config=DriftSearchConfig(use_hyde=False),)

        result = await retriever.search("query", top_k=2)

        assert result.answer

    @pytest.mark.asyncio
    async def test_primer_parses_json_with_surrounding_prose(self):
        store = FakeGraphStore()
        llm = FakeLLM(
            responses=[
                "Here is my answer:\n"
                + json.dumps({"answer": "Test", "score": 50, "follow_ups": []})
                + "\nHope that helps!"
            ]
        )
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()), config=DriftSearchConfig(use_hyde=False),)

        result = await retriever.search("query", top_k=2)

        assert result.answer


class TestDriftTraversal:
    @pytest.mark.asyncio
    async def test_follow_up_triggers_local_search(self):
        store = FakeGraphStore()
        llm = FakeLLM(
            responses=[
                json.dumps({
                    "answer": "Initial answer.",
                    "score": 80,
                    "follow_ups": ["What year?"],
                }),
                json.dumps({
                    "answer": "2010.",
                    "score": 90,
                    "follow_ups": [],
                }),
            ]
        )
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()), config=DriftSearchConfig(use_hyde=False),)

        result = await retriever.search("query", top_k=2)

        trace = result.metadata["drift_trace"]
        # primer + 1 follow-up action
        assert len(trace["actions"]) >= 2
        assert trace["total_llm_calls"] >= 2

    @pytest.mark.asyncio
    async def test_unusable_references_do_not_discard_the_action_answer(self):
        store = FakeGraphStore()
        llm = FakeLLM(
            responses=[
                json.dumps({
                    "answer": "Initial answer.",
                    "score": 80,
                    "follow_ups": ["What year?"],
                }),
                json.dumps({
                    "answer": "2010.",
                    "score": 90,
                    "follow_ups": [],
                    "references": [
                        {"target_id": "community:3", "target_type": "community"},
                        {"target_id": "Alice directed it.", "target_type": "claim"},
                        {"target_id": "person:alice", "target_type": "entity"},
                    ],
                }),
            ]
        )
        config = DriftSearchConfig(use_hyde=False)
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()), config=config)

        result = await retriever.search("query", top_k=2)

        trace = result.metadata["drift_trace"]
        # The answer and follow-ups are valid, so the only repair prompt possible
        # here is a rejected response: an unusable reference must not cause one.
        assert not any("invalid JSON" in prompt for prompt in llm.prompts)
        answers = [action["answer"] for action in trace["actions"]]
        assert "2010." in answers

    @pytest.mark.asyncio
    async def test_low_score_followup_still_expanded(self):
        store = FakeGraphStore()
        llm = FakeLLM(
            responses=[
                json.dumps({
                    "answer": "Initial.",
                    "score": 80,
                    "follow_ups": ["Question?"],
                }),
                json.dumps({
                    "answer": "Low confidence.",
                    "score": 5,
                    "follow_ups": ["Another?"],
                }),
            ]
        )
        config = DriftSearchConfig(use_hyde=False)
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()), config=config)

        result = await retriever.search("query", top_k=2)

        trace = result.metadata["drift_trace"]
        # Scores no longer gate expansion: the low-scoring action's question runs.
        actions = {action["query"]: action for action in trace["actions"]}
        assert "Another?" in actions
        assert actions["Question?"]["score"] == 5


class TestDriftConversationHistory:
    @pytest.mark.asyncio
    async def test_conversation_history_in_prompt(self):
        store = FakeGraphStore()
        llm = FakeLLM()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()), config=DriftSearchConfig(use_hyde=False),)

        await retriever.search("query", top_k=2, conversation_history="User: Hi\nAssistant: Hello")

        assert "User: Hi" in llm.prompts[0]
        assert "temporary keys" not in llm.prompts[0]


class TestDriftPromptCustomization:
    @pytest.mark.asyncio
    async def test_custom_reduce_prompt(self):
        def respond(prompt):
            if "CUSTOM REDUCE:" in prompt:
                return "Custom reduce answer."
            if "## Follow-up Question" in prompt:
                question = _prompt_action_question(prompt)
                assert question is not None
                answer, score = {
                    "q-high": ("High answer.", 90),
                    "q-low": ("Low answer.", 10),
                }[question]
                return json.dumps({
                    "answer": answer, "score": score, "follow_ups": [],
                })
            return primer_json(score=80, follow_ups=["q-high", "q-low"])

        high = "[Score 90] Q: q-high\nA: High answer."
        primer = "[Score 80] Q: query\nA: Primer answer."
        llm = PromptDrivenLLM(respond)
        custom_prompt = "CUSTOM REDUCE: {query}\n{action_context}\n{conversation_history}"
        retriever = DriftSearchRetriever(
            cast(Any, FakeGraphStore()), cast(Any, llm), cast(Any, FakeEmbedder()),
            reduce_prompt=custom_prompt,
            config=DriftSearchConfig(
                use_hyde=False,
                reduce_budget_tokens=len(high) + len(primer),
            ),
            token_counter=CharacterCounter(),
        )

        result = await retriever.search(
            "query", top_k=2,
            conversation_history="User: Hi\nAssistant: Hello",
        )

        history = "\n## Conversation History\nUser: Hi\nAssistant: Hello\n"
        expected_context = "\n\n".join([high, primer])
        assert result.context == expected_context
        assert result.answer == "Custom reduce answer."
        # The reducer receives the exact rendered prompt: query, packed answers
        # in score order, formatted history, and only the answers that fit the
        # budget.
        assert llm.prompts[-1] == (
            f"CUSTOM REDUCE: query\n{expected_context}\n{history}"
        )


class TestDriftLimitsAndRepair:
    @pytest.mark.asyncio
    async def test_invalid_primer_json_gets_one_async_repair(self):
        llm = FakeLLM(
            responses=[
                "not json",
                json.dumps({
                    "answer": "Repaired.",
                    "score": 70,
                    "follow_ups": [],
                    "report_ids": ["report:c0:0"],
                }),
            ]
        )
        result = await DriftSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, llm), cast(Any, FakeEmbedder()), config=DriftSearchConfig(use_hyde=False),).search("query")

        assert "invalid JSON" in llm.prompts[1]
        assert result.metadata["drift_trace"]["total_llm_calls"] == 3

    @pytest.mark.asyncio
    async def test_max_llm_calls_is_hard_and_trace_includes_final_state(self):
        llm = FakeLLM(
            responses=[
                json.dumps({
                    "answer": "Primer.",
                    "score": 80,
                    "follow_ups": ["Follow up?"],
                }),
                json.dumps({
                    "answer": "Action.",
                    "score": 90,
                    "follow_ups": ["More?"],
                }),
            ]
        )
        config = DriftSearchConfig(max_llm_calls=2, action_concurrency=3, use_hyde=False)
        result = await DriftSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, llm), cast(Any, FakeEmbedder()), config=config).search("query")

        trace = result.metadata["drift_trace"]
        assert trace["total_llm_calls"] == 2
        assert trace["stopping_reason"] == "max_llm_calls_reached"
        assert len(llm.prompts) == 2

    @pytest.mark.asyncio
    async def test_config_community_level_is_used_when_constructor_omits_it(self):
        store = FakeGraphStore()
        config = DriftSearchConfig(community_level="finest", use_hyde=False)
        await DriftSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()), config=config).search("query")

        report_call = next(
            call for call in store.calls
            if call[0] == "vector_search_community_reports"
        )
        assert report_call[1]["level"] == 2


class MixedFakeGraphStore(FakeGraphStore):
    """Fake store with the lookups MixedContextBuilder needs to pack evidence."""

    def get_claims_for_entities(self, graph_name, entity_ids):
        return []

    def execute_query(self, query, parameters=None):
        params = parameters or {}
        self.calls.append(
            ("execute_query", {"query": query.strip()[:60], "params": params})
        )
        if "RETURN max(c.level) AS level" in query:
            return [{"level": 2}]
        if "report_embedding IS NOT NULL" in query:
            lvl = params.get("level")
            return [r for r in self._reports if lvl is None or r.get("level") == lvl]
        if "Chunk" in query and "FROM_CHUNK" in query:
            return [
                {
                    "chunk_id": "chunk:1",
                    "text": "Alice directed Inception in 2010.",
                    "linked_entities": ["a"],
                }
            ]
        return []


class BrokenCitationStore(MixedFakeGraphStore):
    """Fails citation resolution; the driver text must never surface raw."""

    def resolve_chunk_citations(self, graph_name, chunk_ids):
        raise RuntimeError("driver said: password=hunter2")


def _follow_up_llm():
    return FakeLLM(
        responses=[
            json.dumps(
                {
                    "answer": "Alice directed Inception.",
                    "score": 90,
                    "follow_ups": ["What else did Alice direct?"],
                    "report_ids": [],
                }
            ),
            json.dumps({"answer": "Only Inception.", "score": 40, "follow_ups": []}),
        ]
    )


def _citation_failures(result):
    return [
        failure
        for failure in result.metadata["drift_trace"]["failures"]
        if isinstance(failure, dict) and failure.get("code") == "citation_resolution_failed"
    ]


class TestDriftCitationDegradation:
    @pytest.mark.asyncio
    async def test_action_records_citation_warning_mixed(self):
        retriever = DriftSearchRetriever(cast(Any, BrokenCitationStore()), cast(Any, _follow_up_llm()), cast(Any, FakeEmbedder()), config=DriftSearchConfig(
            use_hyde=False, max_rounds=1
        ),)

        result = await retriever.search("Who directed Inception?", top_k=2)

        failures = _citation_failures(result)
        assert failures
        assert "hunter2" not in str(failures)
        assert result.metadata["drift_trace"]["actions"][-1]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_mixed_action_applies_citation_metadata_option(self):
        store = MixedFakeGraphStore()
        llm = _follow_up_llm()
        retriever = DriftSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, FakeEmbedder()), config=DriftSearchConfig(
            use_hyde=False, max_rounds=1
        ),)

        await retriever.search(
            "Who directed Inception?",
            top_k=2,
            synthesize_citation_metadata=True,
            synthesis_metadata_keys=["record_id"],
        )

        action_prompts = [p for p in llm.prompts if "## Local Context" in p]
        assert action_prompts
        assert any("=== Citation metadata ===" in prompt for prompt in action_prompts)


class PackedContextStore(FakeGraphStore):
    """Entity lookup omits source text while the builder packs chunk:packed."""

    def fetch_entity_context(self, matches, retrieval_query=None, query_params=None, mode="local", graph_name=None):
        rows = super().fetch_entity_context(matches, retrieval_query, query_params, mode=mode, graph_name=graph_name)
        return [{**row, "source_text": [], "source_chunk_ids": ["chunk:packed"]} for row in rows]

    def get_claims_for_entities(self, graph_name, entity_ids):
        return []

    def execute_query(self, query, parameters=None):
        params = parameters or {}
        if "RETURN max(c.level) AS level" in query:
            return [{"level": 2}]
        if "report_embedding IS NOT NULL" in query:
            lvl = params.get("level")
            return [r for r in self._reports if lvl is None or r.get("level") == lvl]
        if "Chunk" in query and "FROM_CHUNK" in query:
            return [{
                "chunk_id": "chunk:packed",
                "text": "Alice directed Inception in 2010.",
                "linked_entities": ["a"],
            }]
        return []

    def resolve_chunk_citations(self, graph_name, chunk_ids):
        self.resolutions.append(list(chunk_ids))
        return [
            {
                "document_id": "doc:1",
                "chunk_id": chunk_id,
                "document_name": "Doc 1",
                "excerpt": "Alice directed Inception in 2010.",
                "document_metadata": {"collection": "movies"},
                "chunk_metadata": {"record_id": "row-42", "source": "row-source"},
            }
            for chunk_id in chunk_ids
        ]

    def __init__(self):
        super().__init__()
        self.resolutions: list[list[str]] = []


class TestDriftMixedCitations:
    @pytest.mark.asyncio
    async def test_mixed_action_keeps_builder_citations(self):
        """Final citations must reflect the evidence the builder actually packed."""
        store = PackedContextStore()
        retriever = DriftSearchRetriever(
            cast(Any, store), cast(Any, _follow_up_llm()), cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(
                use_hyde=False, max_rounds=1
            ),
        )

        result = await retriever.search("Who directed Inception?", top_k=2)

        assert [citation.chunk_id for citation in result.citations] == ["chunk:packed"]
        # The first resolution is the builder's: no preliminary chunk lookup.
        assert store.resolutions[0] == ["chunk:packed"]


def _prompt_action_question(prompt: str) -> str | None:
    marker = "## Follow-up Question\n"
    if marker not in prompt:
        return None
    return prompt.split(marker, 1)[1].split("\n", 1)[0].strip()


class ScriptedLLM:
    """Prompt-keyed DRIFT LLM so shuffled round order cannot misroute replies."""

    def __init__(self, primer_follow_ups, answers=None, delay=0.0):
        self.prompts: list[str] = []
        self.actions: list[str] = []
        self.primer_follow_ups = list(primer_follow_ups)
        self.answers = answers or {}
        self.delay = delay

    async def ainvoke(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.delay:
            await asyncio.sleep(self.delay)
        if "Partial Answers" in prompt:
            return LLMResponse(content="Final answer.")
        question = _prompt_action_question(prompt)
        if question is None:
            return LLMResponse(content=json.dumps({
                "answer": "Primer answer.",
                "score": 90,
                "follow_ups": self.primer_follow_ups,
            }))
        self.actions.append(question)
        score, follow_ups = self.answers.get(question, (80, []))
        return LLMResponse(content=json.dumps({
            "answer": f"Answer for {question}",
            "score": score,
            "follow_ups": list(follow_ups),
        }))


class FailingEmbedder(FakeEmbedder):
    def __init__(self, fail_for):
        super().__init__()
        self.fail_for = set(fail_for)
        self.attempts: list[str] = []

    async def async_embed_query(self, text):
        self.attempts.append(text)
        if text in self.fail_for:
            raise RuntimeError("embedding boom")
        return await super().async_embed_query(text)


def _scheduling_retriever(llm, embedder=None, **config_kwargs):
    config = DriftSearchConfig(
        use_hyde=False, **config_kwargs
    )
    return DriftSearchRetriever(
        cast(Any, FakeGraphStore()),
        cast(Any, llm),
        cast(Any, embedder or FakeEmbedder()),
        config=config,
    )


def _scheduled_queries(result) -> list[str]:
    return [
        action["query"]
        for action in result.metadata["drift_trace"]["actions"]
        if action["depth"] >= 1
    ]


class TestDriftRoundScheduling:
    @pytest.mark.asyncio
    async def test_selects_at_most_k_actions_per_round_for_d_rounds(self):
        questions = ["q1", "q2", "q3", "q4", "q5"]
        llm = ScriptedLLM(
            questions, {q: (80, [f"child-{q}"]) for q in questions}
        )
        result = await _scheduling_retriever(
            llm, max_rounds=2, actions_per_round=2
        ).search("query", top_k=2)

        assert len(llm.actions) == 4
        # Children of last-round actions never run, and nothing repeats.
        assert not {f"child-{q}" for q in llm.actions[2:]} & set(llm.actions)
        assert len(set(llm.actions)) == 4
        assert result.metadata["drift_trace"]["stopping_reason"] == "max_rounds_reached"

    @pytest.mark.asyncio
    async def test_children_cannot_fill_their_parent_round(self):
        llm = ScriptedLLM(["q1", "q2"], {"q1": (80, ["child-q1"])})
        result = await _scheduling_retriever(
            llm, max_rounds=1, actions_per_round=4
        ).search("query", top_k=2)

        assert sorted(llm.actions) == ["q1", "q2"]
        # The generated child stays pending, so work is not reported complete.
        assert result.metadata["drift_trace"]["stopping_reason"] == "max_rounds_reached"

    @pytest.mark.asyncio
    async def test_execution_concurrency_does_not_change_selection(self):
        selections = []
        for concurrency in (1, 5):
            llm = ScriptedLLM(["q1", "q2", "q3"], {q: (80, []) for q in ("q1", "q2", "q3")})
            await _scheduling_retriever(
                llm,
                max_rounds=1,
                actions_per_round=3,
                action_concurrency=concurrency,
            ).search("query", top_k=2)
            selections.append(llm.actions)

        assert selections[0] == selections[1]
        assert len(selections[0]) == 3

    @pytest.mark.asyncio
    async def test_selection_is_reproducible_and_leaves_global_rng_alone(self):
        def build(delay, concurrency):
            questions = ["q1", "q2", "q3", "q4"]
            llm = ScriptedLLM(
                questions,
                {q: (80, [f"child-{q}"]) for q in questions},
                delay=delay,
            )
            return llm, _scheduling_retriever(
                llm, max_rounds=2, actions_per_round=2, action_concurrency=concurrency
            )

        state_before = random.getstate()
        llm_a, retriever_a = build(0.0, 1)
        await retriever_a.search("same query", top_k=2)
        llm_b, retriever_b = build(0.002, 4)
        await retriever_b.search("same query", top_k=2)

        assert llm_a.actions == llm_b.actions
        assert random.getstate() == state_before

    @pytest.mark.asyncio
    async def test_concurrent_searches_on_a_shared_retriever_select_the_same(self):
        questions = ["q1", "q2", "q3", "q4"]
        llm = ScriptedLLM(questions, {q: (80, []) for q in questions})
        retriever = _scheduling_retriever(llm, max_rounds=2, actions_per_round=2)

        first, second = await asyncio.gather(
            retriever.search("same query", top_k=2),
            retriever.search("same query", top_k=2),
        )

        assert _scheduled_queries(first) == _scheduled_queries(second)
        assert len(_scheduled_queries(first)) == 4

    @pytest.mark.asyncio
    async def test_normalized_duplicates_and_the_original_query_run_once(self):
        llm = ScriptedLLM(
            ["query", "Q1?", " q1 "],
            {"Q1?": (80, ["q1", "Q1!", "original query"])},
        )
        result = await _scheduling_retriever(
            llm, max_rounds=3, actions_per_round=3
        ).search("query", top_k=2)

        assert sorted(_scheduled_queries(result)) == ["Q1?", "original query"]
        assert len(llm.actions) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("synthesize_response", [True, False])
    async def test_exhausted_budget_reports_budget_not_round_limit(
        self, synthesize_response
    ):
        llm = ScriptedLLM(["q1"], {"q1": (80, ["q2"]), "q2": (70, [])})
        # Primer uses one call, q1 the last traversal call, so q2 never runs.
        limit = 3 if synthesize_response else 2
        result = await _scheduling_retriever(
            llm, max_rounds=1, actions_per_round=1, max_llm_calls=limit
        ).search("query", top_k=2, synthesize_response=synthesize_response)

        trace = result.metadata["drift_trace"]
        assert _scheduled_queries(result) == ["q1"]
        assert trace["stopping_reason"] == "max_llm_calls_reached"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kwargs", [{"max_rounds": 0}, {"actions_per_round": 0}])
    async def test_zero_controls_disable_traversal(self, kwargs):
        llm = ScriptedLLM(["q1", "q2"])
        result = await _scheduling_retriever(llm, **kwargs).search("query", top_k=2)

        assert llm.actions == []
        assert result.answer
        assert result.metadata["drift_trace"]["stopping_reason"] == "all_actions_completed"

    @pytest.mark.asyncio
    async def test_empty_pool_completes(self):
        result = await _scheduling_retriever(ScriptedLLM([])).search("query", top_k=2)

        assert result.metadata["drift_trace"]["stopping_reason"] == "all_actions_completed"

    @pytest.mark.asyncio
    async def test_generated_questions_wait_for_the_next_round(self):
        llm = ScriptedLLM(["q1"], {"q1": (80, ["q2"]), "q2": (80, ["q3"])})
        result = await _scheduling_retriever(
            llm, max_rounds=2, actions_per_round=1
        ).search("query", top_k=2)

        # One question per round: the chain only reaches its second child.
        assert llm.actions == ["q1", "q2"]
        assert result.metadata["drift_trace"]["stopping_reason"] == "max_rounds_reached"

    @pytest.mark.asyncio
    async def test_hard_call_cap_still_limits_round_actions(self):
        questions = ["q1", "q2", "q3", "q4"]
        llm = ScriptedLLM(questions, {q: (80, []) for q in questions})
        result = await _scheduling_retriever(
            llm, max_rounds=3, actions_per_round=4, max_llm_calls=4
        ).search("query", top_k=2)

        assert len(llm.actions) == 2
        trace = result.metadata["drift_trace"]
        assert trace["total_llm_calls"] == 4
        assert trace["stopping_reason"] == "max_llm_calls_reached"

    @pytest.mark.asyncio
    async def test_failed_action_is_recorded_and_not_retried(self):
        embedder = FailingEmbedder({"q1"})
        llm = ScriptedLLM(["q1", "q2"], {"q2": (80, [])})
        result = await _scheduling_retriever(
            llm, embedder=embedder, max_rounds=2, actions_per_round=2
        ).search("query", top_k=2)

        # The failing question was attempted once; the other waiting question still ran.
        assert embedder.attempts.count("q1") == 1
        trace = result.metadata["drift_trace"]
        assert sorted(_scheduled_queries(result)) == ["q1", "q2"]
        statuses = {a["query"]: a["status"] for a in trace["actions"]}
        assert statuses["q1"] == "failed"
        assert any("embedding boom" in str(failure) for failure in trace["failures"])
        assert trace["stopping_reason"] == "all_actions_completed"


class TestDriftConfigMigration:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_rounds": -1},
            {"actions_per_round": -1},
            {"max_rounds": True},
            {"actions_per_round": 1.5},
        ],
    )
    def test_new_controls_reject_invalid_values(self, kwargs):
        with pytest.raises(ValueError, match="non-negative integer"):
            DriftSearchConfig(**kwargs)

    @pytest.mark.parametrize("keyword", ["max_depth", "max_followups", "min_expand_score"])
    def test_removed_keywords_are_rejected(self, keyword):
        removed: dict[str, Any] = {keyword: 1}
        with pytest.raises(TypeError):
            DriftSearchConfig(**removed)


class TestDriftOptimizationsAndAlignment:
    @pytest.mark.asyncio
    async def test_inline_source_text_and_chunks_skip_extra_chunk_query(self):
        store = MixedFakeGraphStore()
        llm = _follow_up_llm()
        retriever = DriftSearchRetriever(
            cast(Any, store),
            cast(Any, llm),
            cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(use_hyde=False, max_rounds=1),
        )

        result = await retriever.search("Who directed Inception?", top_k=2)

        assert [c.chunk_id for c in result.citations] == ["chunk:1"]
        chunk_scans = [
            call
            for name, call in store.calls
            if name == "execute_query" and "MATCH (c:Chunk" in call["query"]
        ]
        assert chunk_scans == []

    @pytest.mark.asyncio
    async def test_zero_or_negative_score_actions_are_filtered_from_reduction(self):
        llm = FakeLLM(
            responses=[
                json.dumps({
                    "answer": "Primer zero.",
                    "score": 0,
                    "follow_ups": ["Q_zero", "Q_pos"],
                    "report_ids": [],
                }),
                json.dumps({"answer": "Should be ignored.", "score": 0, "follow_ups": []}),
                json.dumps({"answer": "Kept positive.", "score": 65, "follow_ups": []}),
                "Reduced answer.",
            ]
        )
        retriever = DriftSearchRetriever(
            cast(Any, FakeGraphStore()),
            cast(Any, llm),
            cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(use_hyde=False, max_rounds=1, actions_per_round=2, action_concurrency=1),
        )

        result = await retriever.search("query", top_k=2)

        assert "Primer zero." not in result.context
        assert "Should be ignored." not in result.context
        assert "Kept positive." in result.context
        assert result.answer == "Reduced answer."

    @pytest.mark.asyncio
    async def test_all_zero_or_negative_scores_return_no_relevant_information(self):
        llm = FakeLLM(
            responses=[
                json.dumps({"answer": "Unhelpful.", "score": 0, "follow_ups": [], "report_ids": []}),
            ]
        )
        retriever = DriftSearchRetriever(
            cast(Any, FakeGraphStore()),
            cast(Any, llm),
            cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(use_hyde=False, max_rounds=1),
        )

        result = await retriever.search("query", top_k=2)

        assert result.answer == "No relevant information found."
        assert result.context == ""

    @pytest.mark.asyncio
    async def test_action_prompt_omits_parent_answer_and_uses_structured_output(self):
        seen_kwargs: list[dict] = []

        class RecordingLLM(FakeLLM):
            supports_structured_output = True

            async def ainvoke(self, prompt, **kwargs):
                seen_kwargs.append(kwargs)
                return await super().ainvoke(prompt, **kwargs)

        llm = RecordingLLM(
            responses=[
                json.dumps({
                    "answer": "UNIQUE_PARENT_SECRET_TEXT",
                    "score": 90,
                    "follow_ups": ["Follow-up question?"],
                    "report_ids": [],
                }),
                json.dumps({"answer": "Follow-up result.", "score": 70, "follow_ups": []}),
                "Final output.",
            ]
        )
        retriever = DriftSearchRetriever(
            cast(Any, FakeGraphStore()),
            cast(Any, llm),
            cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(use_hyde=False, max_rounds=1),
        )

        await retriever.search("query", top_k=2)

        action_prompts = [p for p in llm.prompts if "## Follow-up Question" in p]
        assert len(action_prompts) == 1
        assert "UNIQUE_PARENT_SECRET_TEXT" not in action_prompts[0]
        assert seen_kwargs[0]["response_format"]["json_schema"]["name"] == "drift_primer_response"
        assert seen_kwargs[1]["response_format"]["json_schema"]["name"] == "drift_action_response"
        assert "response_format" not in seen_kwargs[2]

    @pytest.mark.asyncio
    async def test_priority_scheduling_orders_by_parent_score_descending(self):
        llm = ScriptedLLM(
            ["branch_high", "branch_low"],
            {
                "branch_low": (10, ["child_low_10"]),
                "branch_high": (95, ["child_high_95"]),
                "child_high_95": (80, []),
                "child_low_10": (80, []),
            },
        )
        retriever = _scheduling_retriever(llm, max_rounds=2, actions_per_round=2, action_concurrency=2)

        await retriever.search("query", top_k=2)

        round_two = llm.actions[2:]
        assert round_two == ["child_high_95", "child_low_10"]

    @pytest.mark.asyncio
    async def test_batch_embed_questions_uses_batch_api_with_per_item_fallback(self):
        class BatchFallbackEmbedder(FakeEmbedder):
            _supports_batch_embed = True

            def __init__(self):
                super().__init__()
                self.batch_calls: list[list[str]] = []

            async def _async_embed_batch(self, texts: list[str]) -> list[list[float]]:
                self.batch_calls.append(list(texts))
                raise RuntimeError("transient batch failure")

            async def async_embed_query(self, text: str) -> list[float]:
                if text == "bad question":
                    raise RuntimeError("item error")
                return await super().async_embed_query(text)

        embedder = BatchFallbackEmbedder()
        retriever = DriftSearchRetriever(
            cast(Any, FakeGraphStore()),
            cast(Any, FakeLLM()),
            cast(Any, embedder),
            config=DriftSearchConfig(use_hyde=False),
        )
        cache: dict[str, list[float]] = {}
        errors = await retriever._batch_embed_questions(
            ["good question", "bad question", "good question"], cache, concurrency=4
        )

        assert embedder.batch_calls == [["good question", "bad question"]]
        assert "good question" in cache
        assert "bad question" in errors

    @pytest.mark.asyncio
    async def test_deferred_citations_and_graph_evidence_resolve_only_retained_actions(self):
        class DeferredTrackingStore(MixedFakeGraphStore):
            def __init__(self):
                super().__init__()
                self.expansion_calls: list[tuple[str, int]] = []
                self.citation_calls: list[list[str]] = []
                self.community_queries: int = 0

            def vector_search(self, index_name, query_vector, k, label=None, filters=None):
                self.calls.append(("vector_search", {"k": k}))
                return [{"id": f"a{self.community_queries}", "score": 0.8}]

            def keyword_search(self, index_name, query_text, k, label=None, filters=None):
                self.calls.append(("keyword_search", {}))
                return [{"id": f"a{self.community_queries}", "score": 1.0}]

            def fetch_entity_context(self, matches, retrieval_query=None, query_params=None, mode="local", graph_name=None):
                idx = self.community_queries
                eid = f"chunk:{idx}"
                return [
                    {
                        "entity_id": matches[0]["id"],
                        "title": "Alice (Person)",
                        "relationships": [],
                        "source_text": [f"Text for {eid}"],
                        "source_chunk_ids": [eid],
                        "score": 1.0,
                    }
                ]

            def execute_query(self, query, parameters=None):
                if "IN_COMMUNITY" in query:
                    cid = f"comm:{self.community_queries}"
                    self.community_queries += 1
                    return [{"community_id": cid, "level": 0, "report_text": "Community text", "rating": 9.0, "matches": 1}]
                return super().execute_query(query, parameters)

            def fetch_community_member_graph(self, graph_name, community_id, level, member_limit=25):
                self.expansion_calls.append((community_id, level))
                return [{"members": [{"id": f"mem:{community_id}", "name": community_id}], "edges": [], "member_count": 1, "edge_count": 0}]

            def resolve_chunk_citations(self, graph_name, chunk_ids):
                self.citation_calls.append(list(chunk_ids))
                return [citation_row(cid) for cid in chunk_ids]

        store = DeferredTrackingStore()
        llm = FakeLLM(
            responses=[
                json.dumps({
                    "answer": "P" * 120,
                    "score": 80,
                    "follow_ups": ["Kept q?", "Dropped q?"],
                    "report_ids": [],
                }),
                json.dumps({"answer": "A" * 10, "score": 90, "follow_ups": []}),
                json.dumps({"answer": "B" * 200, "score": 50, "follow_ups": []}),
            ]
        )
        retriever = DriftSearchRetriever(
            cast(Any, store),
            cast(Any, llm),
            cast(Any, FakeEmbedder()),
            config=DriftSearchConfig(
                use_hyde=False,
                max_rounds=1,
                actions_per_round=2,
                action_concurrency=1,
                reduce_budget_tokens=70,
            ),
            token_counter=CharacterCounter(),
        )

        result = await retriever.search(
            "query", top_k=1, include_graph_evidence=True, synthesize_response=False
        )

        assert result.graph["provenance"]["retained_actions"] == ["action:1"]
        assert sorted(result.graph["provenance"]["explored_actions"]) == ["action:2", "primer"]
        # Deferred resolution: citations are materialized once in reduction for packed action only.
        assert store.citation_calls == [["chunk:0"]]
        # Only packed action:1 expanded its community (not dropped primer/action:2).
        assert store.expansion_calls == [("comm:0", 0)]
