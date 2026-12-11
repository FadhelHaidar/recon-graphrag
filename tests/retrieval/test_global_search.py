"""Tests for paper-style global search."""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from recon_graphrag.retrieval._common import (
    extract_report_json_refs,
    extract_report_text_refs,
)
from recon_graphrag.retrieval._global_helpers import (
    GENERAL_KNOWLEDGE_INSTRUCTION,
    GLOBAL_POINT_RESPONSE_FORMAT,
    POINT_OMITTED_NOTICE,
    GlobalSearchDiagnostics,
    MapBatch,
    PartialAnswer,
    pack_point_context,
)
from recon_graphrag.retrieval.search_global import GlobalSearchRetriever
from recon_graphrag.utils import ApproximateTokenCounter


def _tokens(text: str) -> int:
    return ApproximateTokenCounter().count(text)


def _make_reports(n: int = 5) -> list[dict]:
    return [
        {"id": f"report:{i}:0", "level": 0, "report_text": f"Summary for community {i}."}
        for i in range(n)
    ]


def _make_map_response(
    helpfulness: int = 75,
    answer: str = "Test answer.",
    report_ids: tuple[str, ...] = ("report:0:0",),
) -> str:
    if helpfulness == 0:
        return json.dumps({"points": []})
    return json.dumps({
        "points": [
            {
                "description": answer,
                "score": helpfulness,
                "report_ids": list(report_ids),
            }
        ]
    })


def _make_report_with_json_ref(
    rid: str, target_id: str, target_type: str = "entity"
) -> dict:
    return {
        "id": rid,
        "level": 0,
        "report_text": f"Summary for {rid}.",
        "report_json": json.dumps({
            "id": rid,
            "community_id": rid.replace("report:", "c").replace(":0", ""),
            "level": 0,
            "findings": [
                {
                    "id": "f1",
                    "description": "A finding",
                    "rank": 1.0,
                    "references": [
                        {"target_id": target_id, "target_type": target_type}
                    ],
                }
            ],
        }),
    }


def _make_report_with_text_ref(
    rid: str, target_id: str, target_type: str = "entity"
) -> dict:
    return {
        "id": rid,
        "level": 0,
        "report_text": f"Summary with [refs: {target_type}:{target_id}]",
    }


class FakeGraphStore:
    def __init__(self, reports: list[dict] | None = None):
        self._reports = _make_reports() if reports is None else reports
        self.resolve_calls: list[tuple[str, list[str]]] = []

    def execute_query(self, query, params=None):
        params = params or {}
        if "FROM_CHUNK" in query:
            assert params["graph_name"] == "entity-graph"
            return [{"chunk_id": "chunk:1"}]
        if "MATCH (c:Claim" in query:
            return [{"chunk_id": "chunk:claim:1"}]
        if "source_chunk_ids" in query or "relationship_key" in query:
            return [{"chunk_id": "chunk:rel:1"}]
        level = params.get("level") if params else None
        if level is not None:
            rows = []
            for r in self._reports:
                if r.get("level") != level:
                    continue
                rows.append(dict(r))
            return rows
        return self._reports

    def resolve_chunk_citations(self, graph_name, chunk_ids):
        self.resolve_calls.append((graph_name, chunk_ids))
        seen = set()
        rows = []
        for cid in chunk_ids:
            if cid in seen:
                continue
            seen.add(cid)
            rows.append({
                "chunk_id": cid,
                "document_id": f"doc:{cid.split(':')[1]}" if ":" in cid else "doc:1",
                "document_name": f"Doc {cid}",
                "page_start": 1,
                "page_end": 1,
                "excerpt": f"Evidence text for {cid}.",
            })
        return rows


class _ReportFilteringStore(FakeGraphStore):
    """Honor ``report_ids`` reads and map entity IDs to distinct chunks."""

    def __init__(self, reports: list[dict], members_by_report: dict[str, str] | None = None):
        super().__init__(reports)
        self.members_by_report = members_by_report or {}

    def execute_query(self, query, params=None):
        params = params or {}
        if "keys" in params:
            wanted_keys = {(item["level"], str(item["id"])) for item in params["keys"]}
            return [
                dict(r)
                for r in self._reports
                if (r.get("level"), str(r.get("id"))) in wanted_keys
            ]
        if "report_ids" in params:
            wanted = set(params["report_ids"])
            return [dict(r) for r in self._reports if r.get("id") in wanted]
        if "FROM_CHUNK" in query and "entity_ids" in params:
            return [{"chunk_id": f"chunk:{eid}"} for eid in params["entity_ids"]]
        return super().execute_query(query, params)

    def fetch_community_member_graph(self, graph_name, community_id, level, member_limit=25):
        entity_id = self.members_by_report.get(community_id)
        members = [{"id": entity_id, "name": entity_id}] if entity_id else []
        return [{"members": members, "edges": [], "member_count": len(members), "edge_count": 0}]


class FakeLLM:
    def __init__(self, map_responses: list[str] | None = None, reduce_response: str = "Final answer."):
        self._map_responses = map_responses or [_make_map_response()]
        self._reduce_response = reduce_response
        self._map_call_count = 0
        self.prompts: list[str] = []

    async def ainvoke(self, prompt, **kwargs):
        self.prompts.append(prompt)
        # Distinguish map vs reduce by prompt content
        if "Synthesize" in prompt or "Partial Answers" in prompt:
            return MagicMock(content=self._reduce_response)
        idx = min(self._map_call_count, len(self._map_responses) - 1)
        content = self._map_responses[idx]
        self._map_call_count += 1
        return MagicMock(content=content)


class TestShuffle:
    def test_deterministic_with_seed(self):
        reports = _make_reports(10)
        s1 = GlobalSearchRetriever._shuffle(reports, seed=42)
        s2 = GlobalSearchRetriever._shuffle(reports, seed=42)
        assert [r["id"] for r in s1] == [r["id"] for r in s2]
    def test_different_seeds_differ(self):
        reports = _make_reports(10)
        s1 = GlobalSearchRetriever._shuffle(reports, seed=1)
        s2 = GlobalSearchRetriever._shuffle(reports, seed=2)
        # Very unlikely to be the same with 10 items
        assert [r["id"] for r in s1] != [r["id"] for r in s2]

    def test_preserves_all_items(self):
        reports = _make_reports(5)
        shuffled = GlobalSearchRetriever._shuffle(reports, seed=42)
        assert len(shuffled) == 5
        assert {r["id"] for r in shuffled} == {r["id"] for r in reports}


class TestCreateBatches:
    def test_oversized_report_is_truncated_to_map_budget(self):
        retriever = GlobalSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, FakeLLM()), map_budget_tokens=1000)
        reports = [{"id": "huge", "report_text": "x" * 20000}]

        batches = retriever._create_batches("question", reports)
        overhead = retriever.token_counter.count(
            retriever.map_prompt.format(query="question", batch_text="")
        )

        assert len(batches) == 1
        assert batches[0].token_count <= 1000 - overhead

    def test_single_batch_fits_all(self):
        store = FakeGraphStore()
        llm = FakeLLM()
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm), map_budget_tokens=10000)
        reports = _make_reports(3)
        batches = search._create_batches("test query", reports)
        assert len(batches) == 1
        assert len(batches[0].report_ids) == 3

    def test_multiple_batches_when_budget_small(self):
        store = FakeGraphStore()
        llm = FakeLLM()
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        overhead = search.token_counter.count(search.map_prompt.format(query="test query", batch_text=""))
        block = search.token_counter.count("Report report:0:0:\nSummary for community 0.")
        search.map_budget_tokens = overhead + 2 * block
        reports = _make_reports(5)
        batches = search._create_batches("test query", reports)
        assert len(batches) > 1


class TestMapPhase:
    @pytest.mark.asyncio
    async def test_map_parses_response(self):
        store = FakeGraphStore()
        llm = FakeLLM(
            map_responses=[
                _make_map_response(
                    helpfulness=80, answer="Nolan directed.", report_ids=("r1",)
                )
            ]
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        batches = [MapBatch(batch_id="0", report_ids=["r1"], text="content", token_count=100)]

        partials = await search._map_phase("Who directed?", batches)
        assert len(partials) == 1
        assert partials[0].helpfulness == 80
        assert partials[0].points == [
            {"description": "Nolan directed.", "score": 80, "report_ids": ["r1"]}
        ]

    @pytest.mark.asyncio
    async def test_map_handles_error(self):
        store = FakeGraphStore()

        async def fail(prompt, **kwargs):
            raise RuntimeError("LLM failed")

        llm = MagicMock()
        llm.ainvoke = fail
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        batches = [MapBatch(batch_id="0", report_ids=["r1"], text="content", token_count=100)]

        partials = await search._map_phase("query", batches)
        assert len(partials) == 1
        assert partials[0].error is not None
        assert partials[0].helpfulness == 0


class TestReducePacking:
    def test_packs_every_fitting_partial(self):
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, FakeLLM()))
        partials = [
            PartialAnswer(
                batch_id="0", answer="", helpfulness=80, report_ids=["r1"],
                points=[{"description": "Part 1.", "score": 80, "report_ids": ["r1"]}],
            ),
            PartialAnswer(
                batch_id="1", answer="", helpfulness=60, report_ids=["r2"],
                points=[{"description": "Part 2.", "score": 60, "report_ids": ["r2"]}],
            ),
        ]

        text, meta, _ = pack_point_context(
            "query", partials, GlobalSearchDiagnostics(),
            counter=search.token_counter, budget=12000,
        )

        assert meta["context_parts_kept"] == 2
        assert "[Score 80] Part 1." in text
        assert "[Score 60] Part 2." in text

    @pytest.mark.asyncio
    async def test_synthesis_sends_packed_text_to_llm(self):
        llm = FakeLLM(reduce_response="Combined final answer.")
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, llm))

        answer = await search._synthesize("query", "[Score 80] Part 1.")

        assert answer == "Combined final answer."
        assert "[Score 80] Part 1." in llm.prompts[-1]

    @pytest.mark.asyncio
    async def test_general_knowledge_suffix_excluded_from_text_budget(self):
        llm = FakeLLM(reduce_response="Combined final answer.")
        packed = "[Score 90] AAAA\n\n[Score 80] BBBB"
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore()),
            cast(Any, llm),
        )
        search.reduce_budget_tokens = _envelope_tokens(search, "query", packed)
        partials = [
            PartialAnswer(
                batch_id="0", answer="", helpfulness=90, report_ids=["r1"],
                points=[{"description": "AAAA", "score": 90, "report_ids": []}],
            ),
            PartialAnswer(
                batch_id="1", answer="", helpfulness=80, report_ids=["r2"],
                points=[{"description": "BBBB", "score": 80, "report_ids": []}],
            ),
        ]

        text, meta, _ = pack_point_context(
            "query", partials, GlobalSearchDiagnostics(),
            counter=search.token_counter, budget=search.reduce_budget_tokens,
        )
        await search._synthesize("query", text, use_general_knowledge=True)

        assert meta["context_parts_kept"] == 2
        assert GENERAL_KNOWLEDGE_INSTRUCTION in llm.prompts[-1]

    @pytest.mark.asyncio
    async def test_synthesized_context_and_citations_match_retained_partials(self):
        reports = [
            _make_report_with_json_ref("report:0:0", "person:alice"),
            _make_report_with_json_ref("report:1:0", "person:bob"),
        ]
        llm = FakeLLM(
            map_responses=[
                _point_payload(_point("Alice leads Acme.", 90, ("report:0:0",))),
                _point_payload(_point("Bob writes code " + ("detail " * 20), 10, ("report:1:0",))),
            ],
            reduce_response="Final answer.",
        )
        search = GlobalSearchRetriever(
            cast(Any, _ReportFilteringStore(reports)),
            cast(Any, llm),
        )
        overhead = search.token_counter.count(search.map_prompt.format(query="test query", batch_text=""))
        block = search.token_counter.count("Report report:0:0:\nSummary for report:0:0.")
        search.map_budget_tokens = overhead + block
        expected_context = (
            f"{POINT_OMITTED_NOTICE}\n\n[Score 90] Alice leads Acme.\nReports: report:0:0"
        )
        search.reduce_budget_tokens = _envelope_tokens(search, "test query", expected_context)

        result = await search.search("test query", community_level=0, random_seed=0)

        assert result.metadata["map_batches"] == 2
        assert "Alice leads Acme." in result.context
        assert "Bob writes code." not in result.context
        assert [c.chunk_id for c in result.citations] == ["chunk:person:alice"]
        assert result.metadata["source_report_ids_used"] == 1
        assert result.metadata["reduce_partials_used"] == 1


class TestFullSearch:
    @pytest.mark.asyncio
    async def test_search_returns_result(self):
        reports = _make_reports(3)
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _make_map_response(helpfulness=80, answer="Part 1."),
                _make_map_response(helpfulness=60, answer="Part 2."),
                _make_map_response(helpfulness=0, answer="No info."),
            ],
            reduce_response="Final synthesized answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("test query", community_level=0, random_seed=42)

        assert result.mode == "global"
        assert "Final synthesized" in result.answer
        assert result.citations == []

    @pytest.mark.asyncio
    async def test_search_resolves_only_retained_point_report_references(self):
        reports = [
            _make_report_with_json_ref("report:0:0", "person:alice"),
            _make_report_with_json_ref("report:1:0", "person:bob"),
        ]
        store = _ReportFilteringStore(reports)
        llm = FakeLLM(
            map_responses=[
                _point_payload(_point("Alice is relevant.", 80, ("report:0:0",)))
            ],
            reduce_response="Final synthesized answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))

        result = await search.search("test query", community_level=0, random_seed=42)

        assert [c.chunk_id for c in result.citations] == ["chunk:person:alice"]

    @pytest.mark.asyncio
    async def test_search_requires_level(self):
        store = FakeGraphStore()
        llm = FakeLLM()
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("query", community_level="all")
        assert "requires" in result.answer.lower()
        # No LLM call happened before this early return, so nothing was
        # recorded -- the key must be omitted, not present with value None.
        assert "token_usage" not in result.metadata

    @pytest.mark.asyncio
    async def test_search_empty_reports(self):
        store = FakeGraphStore(reports=[])
        llm = FakeLLM()
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("query", community_level=0)
        assert "No community reports" in result.answer
        assert "token_usage" not in result.metadata

    @pytest.mark.asyncio
    async def test_search_all_score_zero(self):
        reports = _make_reports(2)
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _make_map_response(helpfulness=0),
                _make_map_response(helpfulness=0),
            ]
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("query", community_level=0)
        assert "No relevant" in result.answer


class TestResolveUsedReportIds:
    def test_keeps_valid_returned_ids(self):
        partials = [
            PartialAnswer(
                batch_id="0",
                answer="a",
                helpfulness=80,
                report_ids=["report:0:0"],
                batch_report_ids=["report:0:0", "report:1:0"],
            ),
        ]
        used = GlobalSearchRetriever._resolve_used_report_ids(partials)
        assert used == ["report:0:0"]

    def test_ignores_invalid_returned_ids(self):
        partials = [
            PartialAnswer(
                batch_id="0",
                answer="a",
                helpfulness=80,
                report_ids=["report:2:0"],
                batch_report_ids=["report:0:0", "report:1:0"],
            ),
        ]
        used = GlobalSearchRetriever._resolve_used_report_ids(partials)
        assert used == ["report:0:0", "report:1:0"]

    def test_falls_back_to_batch_ids_when_empty(self):
        partials = [
            PartialAnswer(
                batch_id="0",
                answer="a",
                helpfulness=80,
                report_ids=[],
                batch_report_ids=["report:0:0"],
            ),
        ]
        used = GlobalSearchRetriever._resolve_used_report_ids(partials)
        assert used == ["report:0:0"]

    def test_falls_back_to_batch_ids_when_missing(self):
        partials = [
            PartialAnswer(
                batch_id="0",
                answer="a",
                helpfulness=80,
                report_ids=cast(Any, None),
                batch_report_ids=["report:0:0"],
            ),
        ]
        used = GlobalSearchRetriever._resolve_used_report_ids(partials)
        assert used == ["report:0:0"]

    def test_preserves_deterministic_order(self):
        partials = [
            PartialAnswer(
                batch_id="1",
                answer="b",
                helpfulness=60,
                report_ids=["report:1:0"],
                batch_report_ids=["report:1:0"],
            ),
            PartialAnswer(
                batch_id="0",
                answer="a",
                helpfulness=80,
                report_ids=["report:0:0", "report:1:0"],
                batch_report_ids=["report:0:0", "report:1:0"],
            ),
        ]
        used = GlobalSearchRetriever._resolve_used_report_ids(partials)
        assert used == ["report:1:0", "report:0:0"]


class TestExtractReportJsonRefs:
    def test_extracts_entity_refs(self):
        report_json = json.dumps({
            "findings": [
                {
                    "references": [
                        {"target_id": "person:alice", "target_type": "entity"}
                    ]
                }
            ]
        })
        refs = extract_report_json_refs(report_json)
        assert refs == [{"target_id": "person:alice", "target_type": "entity"}]

    def test_ignores_unsupported_types(self):
        report_json = json.dumps({
            "findings": [
                {
                    "references": [
                        {"target_id": "person:alice", "target_type": "entity"},
                        {"target_id": "bad", "target_type": "unsupported"},
                    ]
                }
            ]
        })
        refs = extract_report_json_refs(report_json)
        assert refs == [{"target_id": "person:alice", "target_type": "entity"}]

    def test_raises_on_invalid_json(self):
        with pytest.raises(ValueError):
            extract_report_json_refs("not json")


class TestExtractReportTextRefs:
    def test_extracts_refs_with_colon_in_target_id(self):
        text = "Summary [refs: entity:product:a, claim:claim:123]"
        refs = extract_report_text_refs(text)
        assert refs == [
            {"target_id": "product:a", "target_type": "entity"},
            {"target_id": "claim:123", "target_type": "claim"},
        ]

    def test_ignores_arbitrary_prose(self):
        text = "This mentions entity:foo but has no [refs: ...] block."
        refs = extract_report_text_refs(text)
        assert refs == []

    def test_ignores_unsupported_types(self):
        text = "Summary [refs: entity:alice, unsupported:bad]"
        refs = extract_report_text_refs(text)
        assert refs == [{"target_id": "alice", "target_type": "entity"}]


class TestSourceResolution:
    @pytest.mark.asyncio
    async def test_search_resolves_citations_from_report_json_refs(self):
        reports = [_make_report_with_json_ref("report:0:0", "person:alice")]
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _point_payload(_point("Alice is relevant.", 80, ("report:0:0",)))
            ],
            reduce_response="Final answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("test query", community_level=0, random_seed=42)

        assert len(result.citations) == 1
        assert result.citations[0].chunk_id == "chunk:1"
        assert result.metadata["source_report_ids_used"] == 1
        assert result.metadata["source_references_extracted"] == 1
        assert result.metadata["source_citations_resolved"] == 1

    @pytest.mark.asyncio
    async def test_search_falls_back_to_rendered_refs(self):
        reports = [_make_report_with_text_ref("report:0:0", "person:bob")]
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _point_payload(_point("Bob is relevant.", 80, ("report:0:0",)))
            ],
            reduce_response="Final answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("test query", community_level=0, random_seed=42)

        assert len(result.citations) == 1
        assert result.citations[0].chunk_id == "chunk:1"
        assert result.metadata["source_references_extracted"] == 1

    @pytest.mark.asyncio
    async def test_search_combines_and_dedupes_report_refs(self):
        reports = [_make_report_with_json_ref("report:0:0", "person:alice")]
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _point_payload(_point("Alice is relevant.", 80, ("report:0:0",)))
            ],
            reduce_response="Final answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("test query", community_level=0, random_seed=42)

        assert len(result.citations) == 1
        assert result.metadata["source_references_extracted"] == 1

    @pytest.mark.asyncio
    async def test_search_is_nonfatal_on_malformed_report_json(self):
        reports = [
            {
                "id": "report:0:0",
                "level": 0,
                "report_text": "Summary",
                "report_json": "not valid json",
            }
        ]
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _point_payload(_point("Alice is relevant.", 80, ("report:0:0",)))
            ],
            reduce_response="Final answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("test query", community_level=0, random_seed=42)

        assert result.citations == []
        assert any(
            "reference extraction failed" in e
            for e in result.metadata["source_resolution_errors"]
        )

    @pytest.mark.asyncio
    async def test_search_is_nonfatal_on_citation_lookup_error(self):
        class RaisingGraphStore(FakeGraphStore):
            def resolve_chunk_citations(self, graph_name, chunk_ids):
                raise RuntimeError("lookup failed")

        reports = [_make_report_with_json_ref("report:0:0", "person:alice")]
        store = RaisingGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _point_payload(_point("Alice is relevant.", 80, ("report:0:0",)))
            ],
            reduce_response="Final answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search("test query", community_level=0, random_seed=42)

        assert result.citations == []
        assert any(
            "citation resolution failed" in e
            for e in result.metadata["source_resolution_errors"]
        )


class TestSynthesizeResponse:
    @pytest.mark.asyncio
    async def test_synthesize_false_skips_reduce_returns_context(self):
        reports = _make_reports(3)
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _make_map_response(helpfulness=80, answer="Part 1."),
                _make_map_response(helpfulness=60, answer="Part 2."),
                _make_map_response(helpfulness=0, answer="No info."),
            ],
            reduce_response="Final synthesized answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search(
            "test query", community_level=0, random_seed=42, synthesize_response=False
        )

        assert result.mode == "global"
        assert result.answer == ""
        assert "Part 1." in result.context
        assert "Final synthesized" not in result.context
        assert result.metadata["synthesize_response"] is False
        assert result.metadata["response_synthesis_skipped"] is True
        assert result.metadata["reduce_partials_used"] == 0
        # Map calls still ran
        assert result.metadata["map_succeeded"] >= 1
        # Reduce LLM was never called
        assert llm._map_call_count >= 1

    @pytest.mark.asyncio
    async def test_synthesize_false_preserves_citations(self):
        reports = [_make_report_with_json_ref("report:0:0", "person:alice")]
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _point_payload(_point("Alice is relevant.", 80, ("report:0:0",)))
            ],
            reduce_response="Final answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search(
            "test query", community_level=0, random_seed=42, synthesize_response=False
        )

        assert result.answer == ""
        assert len(result.citations) == 1
        assert result.citations[0].chunk_id == "chunk:1"
        assert result.metadata["synthesize_response"] is False

    @pytest.mark.asyncio
    async def test_synthesize_false_all_score_zero(self):
        reports = _make_reports(2)
        store = FakeGraphStore(reports)
        llm = FakeLLM(
            map_responses=[
                _make_map_response(helpfulness=0),
                _make_map_response(helpfulness=0),
            ]
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))
        result = await search.search(
            "query", community_level=0, synthesize_response=False
        )
        # All zero still returns early with "No relevant" message
        assert "No relevant" in result.answer


class RecordingGraphStore(FakeGraphStore):
    """Store that records report-read params and honors the report LIMIT."""

    def __init__(self, reports: list[dict] | None = None):
        super().__init__(reports)
        self.report_params: list[dict] = []

    def execute_query(self, query, params=None):
        params = params or {}
        if "report_limit" in params:
            self.report_params.append(dict(params))
            rows = super().execute_query(query, params)
            return rows[: params["report_limit"]]
        return super().execute_query(query, params)


class CapturingLLM(FakeLLM):
    """Fake LLM that records map prompts and peak concurrency/tasks."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.map_prompts: list[str] = []
        self.active = 0
        self.max_active = 0
        self.max_tasks = 0

    async def ainvoke(self, prompt, **kwargs):
        if "Synthesize" in prompt or "Partial Answers" in prompt:
            return await super().ainvoke(prompt, **kwargs)
        self.map_prompts.append(prompt)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.max_tasks = max(self.max_tasks, len(asyncio.all_tasks()))
        try:
            await asyncio.sleep(0)
            return await super().ainvoke(prompt, **kwargs)
        finally:
            self.active -= 1


class TestWholeQueryLimits:
    """max_reports / max_map_tokens / max_map_calls bound total work."""

    def test_default_report_read_is_unbounded(self):
        store = RecordingGraphStore(_make_reports(3))
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, FakeLLM()))

        search._read_reports(0)

        assert store.report_params[-1]["report_limit"] == 2**31 - 1

    def test_max_reports_limits_rows_read(self):
        store = RecordingGraphStore(_make_reports(6))
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, FakeLLM()), max_reports=2)

        rows = search._read_reports(0, search.max_reports)

        assert store.report_params[-1]["report_limit"] == 2
        assert [r["id"] for r in rows] == ["report:0:0", "report:1:0"]

    def test_max_map_calls_stops_batch_construction(self):
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, FakeLLM()))
        overhead = search.token_counter.count(search.map_prompt.format(query="q", batch_text=""))
        block = search.token_counter.count("Report report:0:0:\nSummary for community 0.")
        search.map_budget_tokens = overhead + 3 * block
        reports = _make_reports(20)

        unbounded = search._create_batches("q", reports)
        bounded = search._create_batches("q", reports, max_batches=2)

        assert len(unbounded) > 2
        assert len(bounded) == 2
        # Truncation keeps a deterministic prefix.
        assert bounded == unbounded[:2]

    def test_max_map_tokens_stops_batch_construction(self):
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, FakeLLM()))
        overhead = search.token_counter.count(search.map_prompt.format(query="q", batch_text=""))
        block = search.token_counter.count("Report report:0:0:\nSummary for community 0.")
        search.map_budget_tokens = overhead + 3 * block
        reports = _make_reports(20)

        unbounded = search._create_batches("q", reports)
        budget = sum(
            search.token_counter.count(search.map_prompt.format(query="q", batch_text=b.text))
            for b in unbounded[:2]
        )
        bounded = search._create_batches("q", reports, max_tokens=budget)

        assert bounded == unbounded[:2]
        assert sum(
            search.token_counter.count(search.map_prompt.format(query="q", batch_text=b.text))
            for b in bounded
        ) <= budget
        assert search._create_batches("q", reports, max_tokens=budget - 1) == unbounded[:1]

    @pytest.mark.parametrize("budget", [0, 1, 10])
    def test_token_budget_below_first_prompt_sends_no_batch(self, budget):
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, FakeLLM()))
        reports = [{"id": "oversized", "report_text": "x" * 5000}]

        assert search._create_batches("q", reports, max_tokens=budget) == []

    @pytest.mark.asyncio
    async def test_search_counts_actual_map_prompts_with_repeated_overhead(self):
        llm = CapturingLLM()
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore(_make_reports(20))), cast(Any, llm))
        overhead = search.token_counter.count(search.map_prompt.format(query="q", batch_text=""))
        block = search.token_counter.count("Report report:0:0:\nSummary for community 0.")
        search.map_budget_tokens = overhead + 3 * block
        batches = search._create_batches("q", _make_reports(20))
        search.max_map_tokens = sum(
            search.token_counter.count(search.map_prompt.format(query="q", batch_text=b.text))
            for b in batches[:2]
        )

        await search.search("q", community_level=0, random_seed=42, synthesize_response=False)

        assert llm.map_prompts
        assert sum(search.token_counter.count(p) for p in llm.map_prompts) <= search.max_map_tokens

    def test_unlimited_defaults_batch_every_report(self):
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore()), cast(Any, FakeLLM()))
        reports = _make_reports(20)

        batches = search._create_batches("q", reports)

        packed = [rid for batch in batches for rid in batch.report_ids]
        assert packed == [r["id"] for r in reports]

    @pytest.mark.asyncio
    async def test_search_honors_max_reports(self):
        store = RecordingGraphStore(_make_reports(6))
        llm = CapturingLLM()
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm), max_reports=2)

        result = await search.search("q", community_level=0, random_seed=42)

        assert store.report_params[-1]["report_limit"] == 2
        assert result.metadata["reports_used"] == 2
        assert result.metadata["map_batches"] == 1

    @pytest.mark.asyncio
    async def test_search_truncation_is_repeatable(self):
        reports = _make_reports(12)

        async def run() -> list[str]:
            llm = CapturingLLM()
            search = GlobalSearchRetriever(cast(Any, FakeGraphStore(reports)), cast(Any, llm), max_map_calls=2)
            overhead = search.token_counter.count(search.map_prompt.format(query="q", batch_text=""))
            block = search.token_counter.count("Report report:0:0:\nSummary for community 0.")
            search.map_budget_tokens = overhead + 3 * block
            await search.search("q", community_level=0, random_seed=42)
            return llm.map_prompts

        assert await run() == await run()

    @pytest.mark.asyncio
    async def test_map_workers_bound_pending_tasks(self):
        llm = CapturingLLM()
        reports = [
            {"id": f"report:{i}:0", "level": 0, "report_text": "x" * 600}
            for i in range(40)
        ]
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore(reports)), cast(Any, llm), map_budget_tokens=400,
        map_concurrency=2,)

        await search.search("q", community_level=0, random_seed=42)

        assert len(llm.map_prompts) > 10
        assert llm.max_active <= 2
        # One task per batch would push live tasks past the batch count.
        assert llm.max_tasks <= 10


# Scored-point map strategy
def _point(description: str = "A point.", score: int = 80, report_ids: tuple[str, ...] = ()) -> dict:
    return {
        "description": description,
        "score": score,
        "report_ids": list(report_ids),
    }


def _point_payload(*points: dict) -> str:
    return json.dumps({"points": list(points)})


def _envelope_tokens(search: GlobalSearchRetriever, query: str, context: str) -> int:
    """Documented SDK context envelope: query/mode/answer/context/citations."""
    envelope = {
        "query": query,
        "mode": "global",
        "answer": "",
        "context": context,
        "citations": [],
    }
    return search.token_counter.count(json.dumps(envelope, ensure_ascii=False))


class PointLLM:
    """Strict-schema map LLM that records prompts and request kwargs."""

    supports_structured_output = True

    def __init__(self, responses: Any, finish_reason: str | None = None):
        self._responses = responses if isinstance(responses, list) else [responses]
        self._finish_reason = finish_reason
        self.calls: list[dict] = []

    async def ainvoke(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        item = self._responses[min(len(self.calls) - 1, len(self._responses) - 1)]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, MagicMock):
            return item
        return MagicMock(content=item, finish_reason=self._finish_reason, usage=None)


class NoIoStore:
    """Fails the test if validation happens after database work."""

    def execute_query(self, *args, **kwargs):
        raise AssertionError("database access before argument validation")


def _two_batch_search(
    llm: PointLLM, reports: list[dict] | None = None, **kwargs
) -> GlobalSearchRetriever:
    """Retriever whose map budget admits exactly one report per batch."""
    reports = _make_reports(2) if reports is None else reports
    retriever = GlobalSearchRetriever(
        cast(Any, FakeGraphStore(reports)),
        cast(Any, llm),
        **kwargs,
    )
    overhead = retriever.token_counter.count(
        retriever.map_prompt.format(query="q", batch_text="")
    )
    block = retriever.token_counter.count("Report report:0:0:\nSummary for community 0.")
    retriever.map_budget_tokens = overhead + block
    return retriever


class TestScoredPointStrategy:
    @pytest.mark.asyncio
    async def test_synthesized_search_supported_with_scored_points(self):
        llm = PointLLM([_point_payload(_point("Alice leads Acme.", 90, ("report:0:0",))), "Synthesized answer."])
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
        )

        result = await search.search("q", community_level=0)

        assert result.answer == "Synthesized answer."
        assert "[Score 90] Alice leads Acme." in result.context
        assert result.metadata["reduce_partials_used"] == 1
        assert len(llm.calls) == 2

    @pytest.mark.asyncio
    async def test_adapter_without_structured_output_uses_plain_json_fallback(self):
        class Unstructured(PointLLM):
            supports_structured_output = False

        fenced = f"```json\n{_point_payload(_point('Fallback point', 75, ('report:0:0',)))}\n```"
        llm = Unstructured(fenced)
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
        )

        result = await search.search("q", community_level=0, synthesize_response=False)

        assert llm.calls[0]["kwargs"] == {}
        assert "Fallback point" in result.context
        assert result.metadata["map_succeeded"] == 1

    @pytest.mark.asyncio
    async def test_allow_general_knowledge_runs_reduce_when_all_points_empty(self):
        llm = PointLLM([_point_payload(), "General knowledge synthesis."])
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
            allow_general_knowledge=True,
        )

        result = await search.search("q", community_level=0)

        assert result.answer == "General knowledge synthesis."
        assert GENERAL_KNOWLEDGE_INSTRUCTION in llm.calls[-1]["prompt"]
        assert result.metadata["reduce_partials_used"] == 0

    @pytest.mark.asyncio
    async def test_adapter_with_unknown_capability_is_allowed(self):
        class Unknown(PointLLM):
            supports_structured_output = None
        llm = Unknown(_point_payload(_point()))
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
        )

        result = await search.search(
            "q", community_level=0, synthesize_response=False
        )

        assert len(llm.calls) == 1
        assert result.metadata["map_succeeded"] == 1

    @pytest.mark.asyncio
    async def test_strict_schema_request_kwargs_in_point_mode(self):
        point_llm = PointLLM(_point_payload(_point()))
        point_search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, point_llm),
        )
        await point_search.search("q", community_level=0, synthesize_response=False)

        assert point_llm.calls[0]["kwargs"] == {
            "response_format": GLOBAL_POINT_RESPONSE_FORMAT
        }

    @pytest.mark.asyncio
    async def test_point_prompt_used_by_default_and_custom_prompt_respected(self):
        llm = PointLLM(_point_payload(_point()))
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
        )
        await search.search("q", community_level=0, synthesize_response=False)

        assert '"points"' in llm.calls[0]["prompt"]
        assert "Community Reports" in llm.calls[0]["prompt"]
        assert "q" in llm.calls[0]["prompt"]

        custom = PointLLM(_point_payload(_point()))
        custom_search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, custom),
            map_prompt="CUSTOM {query}\n{batch_text}",
        )
        await custom_search.search("q", community_level=0, synthesize_response=False)

        assert custom.calls[0]["prompt"].startswith("CUSTOM q\nReport report:0:0:")

    @pytest.mark.asyncio
    async def test_point_prompt_copies_exact_opaque_report_ids(self):
        reports = [
            {"id": "0", "level": 0, "report_text": "Numeric zero."},
            {"id": "12", "level": 0, "report_text": "Numeric twelve."},
            {"id": "report:1:0", "level": 0, "report_text": "Opaque."},
        ]
        llm = PointLLM(_point_payload(_point("a point", 80, ("12",))))
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(reports)),
            cast(Any, llm),
        )

        await search.search(
            "q", community_level=0, random_seed=42, synthesize_response=False
        )

        prompt = " ".join(llm.calls[0]["prompt"].split())
        # Headers keep the stored ID verbatim, including internal colons.
        assert "Report 0:" in prompt
        assert "Report 12:" in prompt
        assert "Report report:1:0:" in prompt
        assert (
            'omit the literal "Report " prefix and the final header colon'
            in prompt
        )
        assert '"Report 12:" means the ID "12", NOT "Report 12"' in prompt
        assert '"report_ids": ["12", "report:1:0"]' in prompt

    @pytest.mark.asyncio
    async def test_labeled_and_out_of_batch_ids_rejected_and_counted(self):
        reports = [{"id": "12", "level": 0, "report_text": "Summary 12."}]
        llm = PointLLM(
            _point_payload(
                _point("supported point", 90, ("12", "Report 12", "12:", "13"))
            )
        )
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(reports)),
            cast(Any, llm),
        )

        result = await search.search(
            "q", community_level=0, synthesize_response=False
        )

        assert "supported point" in result.context
        assert "Reports: 12" in result.context
        assert "Report 12" not in result.context
        assert result.metadata["context_parts_kept"] == 1
        assert any(
            "Dropped 3 report references" in w
            for w in result.metadata["context_warnings"]
        )

    @pytest.mark.asyncio
    async def test_points_sorted_and_rendered_with_scores(self):
        llm = PointLLM(
            [
                _point_payload(_point("low point", 10), _point("high point", 90)),
                _point_payload(_point("mid point", 50)),
            ]
        )
        search = _two_batch_search(llm)

        result = await search.search(
            "q", community_level=0, random_seed=42, synthesize_response=False
        )

        assert result.answer == ""
        assert "[Score 90] high point" in result.context
        assert (
            result.context.index("high point")
            < result.context.index("mid point")
            < result.context.index("low point")
        )
        meta = result.metadata
        assert meta["map_succeeded"] == 2
        assert meta["context_parts_available"] == 3
        assert meta["context_parts_kept"] == 3
        assert meta["context_parts_dropped"] == 0
        assert meta["context_failed"] is False
        assert meta["context_warnings"] == []
        assert "synthesize_response" in meta and meta["synthesize_response"] is False
        assert len(llm.calls) == 2

    @pytest.mark.asyncio
    async def test_zero_score_points_are_filtered_from_context(self):
        llm = PointLLM(
            [
                _point_payload(_point("kept point", 40)),
                _point_payload(_point("irrelevant point", 0)),
            ]
        )
        search = _two_batch_search(llm)

        result = await search.search(
            "q", community_level=0, random_seed=42, synthesize_response=False
        )

        assert "kept point" in result.context
        assert "irrelevant point" not in result.context
        assert result.metadata["context_parts_available"] == 1
        assert result.metadata["map_filtered_zero"] == 1

    @pytest.mark.asyncio
    async def test_empty_points_still_reports_no_relevant_information(self):
        llm = PointLLM(_point_payload())
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
        )

        result = await search.search(
            "q", community_level=0, synthesize_response=False
        )

        assert "No relevant information" in result.answer
        assert result.context == ""
        assert result.metadata["context_failed"] is False

    @pytest.mark.asyncio
    async def test_omitted_points_keep_notice_and_fit_envelope(self):
        long_point = "x " * 100
        llm = PointLLM(
            _point_payload(
                _point("first " + long_point, 90),
                _point("second " + long_point, 80),
                _point("third " + long_point, 70),
            )
        )
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
            reduce_budget_tokens=150,
        )

        result = await search.search(
            "q", community_level=0, synthesize_response=False
        )

        meta = result.metadata
        assert meta["context_parts_dropped"] >= 1
        assert meta["context_parts_available"] == 3
        assert meta["context_parts_kept"] + meta["context_parts_dropped"] == 3
        assert POINT_OMITTED_NOTICE in result.context
        assert _envelope_tokens(search, "q", result.context) <= 150
        assert any("Omitted" in w for w in meta["context_warnings"])

    @pytest.mark.parametrize("keep_small", [True, False], ids=["retained-point", "notice-only"])
    @pytest.mark.asyncio
    async def test_oversized_point_contributes_no_context_or_evidence(self, keep_small):
        members = {"report:0:0": "person:alice", "report:1:0": "person:bob"}
        store = _ReportFilteringStore(
            [_make_report_with_json_ref(rid, entity) for rid, entity in members.items()],
            members_by_report=members,
        )
        llm = PointLLM(_point_payload(
            _point("oversized point " + "z " * 400, 90, ("report:1:0",)),
            _point("Alice leads Acme.", 80, ("report:0:0",)),
        ))
        search = GlobalSearchRetriever(
            cast(Any, store), cast(Any, llm)
        )
        context = POINT_OMITTED_NOTICE
        if keep_small:
            context += "\n\n[Score 80] Alice leads Acme.\nReports: report:0:0"
        search.reduce_budget_tokens = _envelope_tokens(search, "q", context)

        result = await search.search(
            "q", community_level=0, synthesize_response=False, include_graph_evidence=True
        )

        assert result.metadata["map_batches"] == 1
        assert result.context == context
        assert result.metadata["context_parts_kept"] == int(keep_small)
        assert result.metadata["context_parts_dropped"] == 2 - int(keep_small)
        assert [c.chunk_id for c in result.citations] == (["chunk:person:alice"] if keep_small else [])
        assert [node["id"] for node in result.graph["nodes"]] == (["person:alice"] if keep_small else [])
        provenance = result.graph["provenance"]
        assert provenance["contributing_reports"] == (["report:0:0"] if keep_small else [])
        assert provenance["report_selection"] == "retained_point_reports"

    @pytest.mark.asyncio
    async def test_impossible_budget_raises(self):
        llm = PointLLM(_point_payload(_point("point", 90)))
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
            reduce_budget_tokens=1,
        )

        with pytest.raises(ValueError, match="context envelope"):
            await search.search("q", community_level=0, synthesize_response=False)

    @pytest.mark.asyncio
    async def test_long_query_dropped_from_envelope_before_points(self):
        llm = PointLLM(_point_payload(_point("kept point", 90)))
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
            reduce_budget_tokens=80,
        )

        result = await search.search(
            "question " * 100, community_level=0, synthesize_response=False
        )

        assert "kept point" in result.context
        assert result.metadata["context_parts_kept"] == 1

    @pytest.mark.asyncio
    async def test_invalid_schema_fails_batch_instead_of_no_relevant(self, caplog):
        llm = PointLLM(json.dumps({"answer": "secret report text"}))
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
        )

        with caplog.at_level("WARNING"):
            result = await search.search(
                "q", community_level=0, synthesize_response=False
            )

        meta = result.metadata
        assert result.answer == ""
        assert result.context == ""
        assert meta["context_failed"] is True
        assert meta["map_failed"] == meta["map_batches"] == 1
        assert any("All 1 map batches failed" in w for w in meta["context_warnings"])
        assert "secret report text" not in json.dumps(meta)
        assert "secret report text" not in caplog.text
        assert "invalid_schema" in caplog.text

    @pytest.mark.asyncio
    async def test_provider_error_reason_is_sanitized(self, caplog):
        llm = PointLLM(RuntimeError("HTTP 500 for prompt: secret report text"))
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
        )

        with caplog.at_level("WARNING"):
            result = await search.search(
                "q", community_level=0, synthesize_response=False
            )

        assert result.metadata["context_failed"] is True
        assert "secret report text" not in json.dumps(result.metadata)
        assert "secret report text" not in caplog.text
        assert "provider_error" in caplog.text

    @pytest.mark.asyncio
    async def test_truncated_and_refused_responses_are_categorized(self, caplog):
        for finish_reason in ("length", "refusal"):
            llm = PointLLM(_point_payload(_point()), finish_reason=finish_reason)
            search = GlobalSearchRetriever(
                cast(Any, FakeGraphStore(_make_reports(1))),
                cast(Any, llm),
            )
            with caplog.at_level("WARNING"):
                result = await search.search(
                    "q", community_level=0, synthesize_response=False
                )
            assert result.metadata["context_failed"] is True
        assert "truncated" in caplog.text
        assert "refused" in caplog.text

    @pytest.mark.asyncio
    async def test_partial_failure_keeps_evidence_and_warns(self):
        llm = PointLLM(
            [
                _point_payload(_point("surviving point", 88)),
                json.dumps({"points": "not-a-list"}),
            ]
        )
        search = _two_batch_search(llm)

        result = await search.search(
            "q", community_level=0, random_seed=42, synthesize_response=False
        )

        meta = result.metadata
        assert "surviving point" in result.context
        assert meta["map_failed"] == 1
        assert meta["map_succeeded"] == 1
        assert meta["context_failed"] is False
        assert any("1 of 2 map batches failed" in w for w in meta["context_warnings"])

    @pytest.mark.asyncio
    async def test_whole_batch_rejected_when_any_point_invalid(self):
        llm = PointLLM(
            _point_payload(
                _point("valid point", 90),
                {"description": "missing score", "report_ids": []},
            )
        )
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(_make_reports(1))),
            cast(Any, llm),
        )

        result = await search.search(
            "q", community_level=0, synthesize_response=False
        )

        assert "valid point" not in result.context
        assert result.metadata["context_failed"] is True

    @pytest.mark.parametrize(
        ("report_ids", "expected_chunks", "warns"),
        [
            (("report:0:0", "report:9:0"), ["chunk:person:alice"], True),
            (("report:9:0",), [], True),
            ((), [], False),
        ],
        ids=["valid-and-invalid", "invalid-only", "missing"],
    )
    @pytest.mark.asyncio
    async def test_retained_point_attributes_only_valid_report_ids(
        self, report_ids, expected_chunks, warns
    ):
        reports = [_make_report_with_json_ref("report:0:0", "person:alice")]
        llm = PointLLM(_point_payload(_point("point from batch", 90, report_ids)))
        search = GlobalSearchRetriever(
            cast(Any, _ReportFilteringStore(reports)), cast(Any, llm)
        )

        result = await search.search("q", community_level=0, synthesize_response=False)

        assert "point from batch" in result.context
        warnings = result.metadata["context_warnings"]
        assert any("Dropped 1 report references" in w for w in warnings) is warns
        assert [c.chunk_id for c in result.citations] == expected_chunks

    @pytest.mark.asyncio
    async def test_two_batches_never_share_points_from_shuffled_reports(self):
        llm = PointLLM(
            _point_payload(_point("point a", 90), _point("point b", 60))
        )
        search = _two_batch_search(llm)

        result = await search.search(
            "q", community_level=0, random_seed=7, synthesize_response=False
        )

        meta = result.metadata
        assert meta["map_batches"] == 2
        assert meta["context_parts_available"] == 4
        assert meta["context_parts_kept"] == 4
        assert meta["context_warnings"] == []


class TestAlignmentAndFormattingOptimizations:
    @pytest.mark.asyncio
    async def test_default_search_uses_static_coarsest_level(self):
        reports = [
            {"id": "r0", "level": 0, "report_text": "Coarsest summary."},
            {"id": "r1", "level": 1, "report_text": "Finer summary."},
        ]
        llm = FakeLLM(
            map_responses=[_point_payload(_point("Coarse point.", 80, ("r0",)))],
            reduce_response="Static coarsest answer.",
        )
        search = GlobalSearchRetriever(cast(Any, FakeGraphStore(reports)), cast(Any, llm))

        result = await search.search("What are the main themes?")

        map_prompts = [p for p in llm.prompts if "## Community Reports" in p]
        assert result.metadata["selection_mode"] == "static"
        assert result.metadata["selected_level"] == 0
        assert len(map_prompts) == 1
        assert "Report r0:" in map_prompts[0]
        assert "Report r1:" not in map_prompts[0]

    @pytest.mark.asyncio
    async def test_map_prompt_strips_inline_refs_while_preserving_citations(self):
        reports = [
            {
                "id": "report:0:0",
                "level": 0,
                "report_text": (
                    "Alice leads Acme [refs: entity:person:alice]. "
                    "Extra detail [refs: claim:c1]."
                ),
            }
        ]
        store = _ReportFilteringStore(reports)
        llm = FakeLLM(
            map_responses=[_point_payload(_point("Alice leads Acme.", 85, ("report:0:0",)))],
            reduce_response="Final answer.",
        )
        search = GlobalSearchRetriever(cast(Any, store), cast(Any, llm))

        result = await search.search("Who leads Acme?", community_level=0)

        map_prompts = [p for p in llm.prompts if "## Community Reports" in p]
        assert "[refs:" not in map_prompts[0]
        assert "Alice leads Acme. Extra detail." in map_prompts[0]
        assert [c.chunk_id for c in result.citations] == ["chunk:person:alice", "chunk:claim:1"]

    @pytest.mark.asyncio
    async def test_map_prompt_formats_rating_below_header_and_supports_summary_fallback(self):
        reports = [
            {
                "id": "r0",
                "level": 0,
                "summary": "Short summary [refs: entity:e1].",
                "report_text": "Long report body.",
                "rating": 8.5,
            },
            {
                "id": "r1",
                "level": 0,
                "summary": "",
                "report_text": "Fallback report body [refs: entity:e2].",
                "rating": 4.0,
            },
        ]
        llm = FakeLLM(
            map_responses=[_point_payload(_point("Summary point.", 75, ("r0",)))],
            reduce_response="Done.",
        )
        search = GlobalSearchRetriever(
            cast(Any, FakeGraphStore(reports)),
            cast(Any, llm),
            use_community_summary=True,
        )

        await search.search("Summarize themes", community_level=0, random_seed=0)

        import re

        prompt = next(p for p in llm.prompts if "## Community Reports" in p)
        headers = re.findall(r"^Report (.*):$", prompt, re.M)
        assert set(headers) == {"r0", "r1"}
        assert "Report r0:\n[rating=8.5] Short summary." in prompt
        assert "Report r1:\n[rating=4.0] Fallback report body." in prompt

    def test_pack_point_context_skips_oversized_and_fits_exact_boundary(self):
        from recon_graphrag.retrieval._global_helpers import pack_point_context
        from recon_graphrag.retrieval.search_global import (
            GlobalSearchDiagnostics,
            PartialAnswer,
        )

        counter = ApproximateTokenCounter()
        partials = [
            PartialAnswer(
                batch_id="batch:0",
                answer="",
                helpfulness=90,
                report_ids=["r0", "r1", "r2"],
                points=[
                    {"description": "Huge " + ("word " * 80), "score": 90, "report_ids": ["r1"]},
                    {"description": "First small.", "score": 70, "report_ids": ["r0"]},
                    {"description": "Second small.", "score": 60, "report_ids": ["r2"]},
                ],
                batch_report_ids=["r0", "r1", "r2"],
            )
        ]
        exact_text = (
            f"{POINT_OMITTED_NOTICE}\n\n"
            "[Score 70] First small.\nReports: r0"
        )
        exact_budget = counter.count(
            json.dumps(
                {"query": "q", "mode": "global", "answer": "", "context": exact_text, "citations": []},
                ensure_ascii=False,
            )
        )
        diag = GlobalSearchDiagnostics()

        context, meta, evidence = pack_point_context(
            "q", partials, diag, counter=counter, budget=exact_budget
        )

        assert meta["context_failed"] is False
        assert meta["context_parts_kept"] == 1
        assert meta["context_parts_dropped"] == 2
        assert context == exact_text
        assert evidence[0].report_ids == ["r0"]
