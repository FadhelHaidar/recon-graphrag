"""Tests for internal hybrid entity retrieval."""

from typing import Any, cast

import pytest

from recon_graphrag.llm import LLMResponse
from recon_graphrag.models.artifacts import Citation
from recon_graphrag.retrieval.hybrid import HybridEntityRetriever, merge_hybrid_scores
from recon_graphrag.retrieval.search_local import LocalSearchRetriever


class FakeGraphStore:
    def __init__(self):
        self.calls = []

    def vector_search(self, index_name, query_vector, k, label=None, filters=None):
        self.calls.append(("vector_search", {
            "index_name": index_name, "query_vector": query_vector,
            "k": k, "label": label, "filters": filters,
        }))
        return [
            {"id": "a", "score": 0.7},
            {"id": "b", "score": 0.5},
        ]

    def keyword_search(self, index_name, query_text, k, label=None, filters=None):
        self.calls.append(("keyword_search", {
            "index_name": index_name, "query_text": query_text,
            "k": k, "label": label, "filters": filters,
        }))
        return [
            {"id": "a", "score": 1.0},
            {"id": "c", "score": 0.4},
        ]

    def execute_query(self, query, parameters=None):
        params = parameters or {}
        self.calls.append(("execute_query", {"query": query.strip(), "params": params}))
        if "FROM_CHUNK" in query and "Chunk" in query:
            return [{"chunk_id": "chunk:1", "text": "Alice directed Inception.", "linked_entities": ["a"]}]
        return []

    def fetch_entity_context(
        self,
        matches,
        retrieval_query=None,
        query_params=None,
        mode="local",
        graph_name=None,
    ):
        params = query_params or {}
        self.calls.append(
            (
                "fetch_entity_context",
                {
                    "matches": matches,
                    "retrieval_query": retrieval_query,
                    "query_params": params,
                    "mode": mode,
                    "graph_name": graph_name,
                },
            )
        )
        return [
            {
                "title": "Alice (Person)",
                "relationships": ["Person: Alice -[DIRECTED]-> Movie: Inception"],
                "source_text": ["Alice directed Inception."],
                "source_chunk_ids": ["chunk:1"],
                "score": matches[0]["score"],
                "custom": params.get("custom"),
            }
        ]

    def resolve_chunk_citations(self, graph_name, chunk_ids):
        self.calls.append(
            (
                "resolve_chunk_citations",
                {"graph_name": graph_name, "chunk_ids": chunk_ids},
            )
        )
        return [
            {
                "document_id": "doc:1",
                "chunk_id": "chunk:1",
                "document_name": "Doc 1",
                "page_start": None,
                "page_end": None,
                "document_metadata": {"collection": "movies", "source": "dataset-a"},
                "chunk_metadata": {
                    "record_id": "row-42",
                    "source": "row-source",
                    "embedding": [0.0],
                    "graph_name": graph_name,
                },
                "excerpt": "Alice directed Inception.",
            }
        ]

    def get_claims_for_entities(self, graph_name, entity_ids):
        return []


class FakeEmbedder:
    def __init__(self):
        self.queries = []

    async def async_embed_query(self, text):
        self.queries.append(text)
        return [0.1, 0.2, 0.3]


class FakeLLM:
    def __init__(self):
        self.prompts = []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        return LLMResponse(content="Alice directed Inception.")


def test_merge_hybrid_scores_naive_matches_neo4j_graphrag_ranker():
    merged = merge_hybrid_scores(
        vector_rows=[{"id": "a", "score": 0.7}, {"id": "b", "score": 0.5}],
        keyword_rows=[{"id": "a", "score": 1.0}, {"id": "c", "score": 0.4}],
        top_k=10,
    )

    assert merged == [
        {"id": "a", "score": 1.0},
        {"id": "b", "score": 0.7142857142857143},
        {"id": "c", "score": 0.4},
    ]


def test_merge_hybrid_scores_linear_matches_neo4j_graphrag_ranker():
    merged = merge_hybrid_scores(
        vector_rows=[{"id": "a", "score": 0.7}, {"id": "b", "score": 0.5}],
        keyword_rows=[{"id": "a", "score": 1.0}, {"id": "c", "score": 0.4}],
        top_k=10,
        ranker="linear",
        alpha=0.25,
    )

    assert merged == [
        {"id": "a", "score": 1.0},
        {"id": "c", "score": 0.30000000000000004},
        {"id": "b", "score": 0.17857142857142858},
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"ranker": "bogus"}, "Invalid ranker value"),
        ({"ranker": "linear"}, "alpha must be provided"),
        ({"ranker": "linear", "alpha": 1.5}, "alpha must be between 0 and 1"),
        ({"top_k": 0}, "top_k must be a positive integer"),
    ],
)
def test_merge_hybrid_scores_validates_ranker_inputs(kwargs, message):
    params = {"top_k": 1, **kwargs}
    with pytest.raises(ValueError, match=message):
        merge_hybrid_scores(
            vector_rows=[{"id": "a", "score": 1.0}],
            keyword_rows=[],
            **params,
        )


@pytest.mark.asyncio
async def test_hybrid_entity_retriever_embeds_queries_and_fetches_context():
    store = FakeGraphStore()
    embedder = FakeEmbedder()
    retriever = HybridEntityRetriever(
        graph_store=cast(Any, store),
        embedder=cast(Any, embedder),
        retrieval_query="RETURN node.name AS title, score",
        vector_index_name="entity-embeddings",
        fulltext_index_name="entity-names",
    )

    result = await retriever.search(
        "Who directed Inception?",
        top_k=2,
        effective_search_ratio=3,
        query_params={"custom": "value"},
    )

    assert embedder.queries == ["Who directed Inception?"]
    assert result.items[0].content["title"] == "Alice (Person)"
    assert result.items[0].content["custom"] == "value"
    scope = {"k": 6, "label": "__Entity__", "filters": {"graph_name": "entity-graph"}}
    searches = [call for call in store.calls if call[0] in {"vector_search", "keyword_search"}]
    assert len(searches) == 2
    assert dict(searches) == {
        "vector_search": {
            **scope, "index_name": "entity-embeddings", "query_vector": [0.1, 0.2, 0.3],
        },
        "keyword_search": {
            **scope, "index_name": "entity-names", "query_text": "Who directed Inception?",
        },
    }
    context_call = [c for c in store.calls if c[0] == "fetch_entity_context"][0]
    assert context_call[1]["matches"] == [
        {"id": "a", "score": 1.0},
        {"id": "b", "score": 0.7142857142857143},
    ]
    assert context_call[1]["retrieval_query"] == "RETURN node.name AS title, score"
    assert context_call[1]["query_params"] == {"custom": "value"}
    assert context_call[1]["mode"] == "local"
    assert context_call[1]["graph_name"] == "entity-graph"
    assert result.metadata == {"query_vector": [0.1, 0.2, 0.3]}


@pytest.mark.asyncio
async def test_hybrid_entity_retriever_accepts_precomputed_query_vector():
    store = FakeGraphStore()
    embedder = FakeEmbedder()
    retriever = HybridEntityRetriever(
        graph_store=cast(Any, store),
        embedder=cast(Any, embedder),
        retrieval_query="RETURN node.name AS title, score",
        vector_index_name="entity-embeddings",
        fulltext_index_name="entity-names",
    )

    result = await retriever.search(
        "Who directed Inception?",
        query_vector=[9.0, 8.0, 7.0],
        top_k=1,
    )

    assert embedder.queries == []
    assert [call["query_vector"] for name, call in store.calls if name == "vector_search"] == [
        [9.0, 8.0, 7.0]
    ]
    assert result.metadata == {"query_vector": [9.0, 8.0, 7.0]}


@pytest.mark.asyncio
async def test_local_search_uses_internal_retriever_and_llm():
    store = FakeGraphStore()
    embedder = FakeEmbedder()
    llm = FakeLLM()
    retriever = LocalSearchRetriever(cast(Any, store), cast(Any, llm), cast(Any, embedder))

    result = await retriever.search("Who directed Inception?", top_k=2)

    assert result.mode == "local"
    assert result.answer == "Alice directed Inception."
    assert "Alice (Person)" in result.context
    assert "Who directed Inception?" in llm.prompts[0]
    assert result.metadata.get("mixed_context") is True


@pytest.mark.asyncio
async def test_local_search_can_include_citation_metadata_in_prompt():
    store = FakeGraphStore()
    embedder = FakeEmbedder()
    llm = FakeLLM()
    retriever = LocalSearchRetriever(
        cast(Any, store), cast(Any, llm), cast(Any, embedder)
    )

    result = await retriever.search(
        "Who directed Inception?",
        top_k=2,
        synthesize_citation_metadata=True,
        synthesis_metadata_keys=["record_id", "collection"],
    )

    assert "=== Citation metadata ===" in result.context
    assert '"record_id": "row-42"' in result.context
    assert '"collection": "movies"' in result.context
    assert "row-source" not in result.context
    assert "=== Citation metadata ===" in llm.prompts[0]
    assert '"record_id": "row-42"' in llm.prompts[0]


@pytest.mark.asyncio
async def test_local_search_with_synthesize_false_skips_llm():
    store = FakeGraphStore()
    embedder = FakeEmbedder()
    llm = FakeLLM()
    retriever = LocalSearchRetriever(
        cast(Any, store), cast(Any, llm), cast(Any, embedder)
    )

    result = await retriever.search(
        "Who directed Inception?",
        top_k=2,
        synthesize_response=False,
    )

    assert result.mode == "local"
    assert result.answer == ""
    assert "Alice (Person)" in result.context
    assert llm.prompts == []
    assert result.citations == [
        Citation(
            document_id="doc:1",
            chunk_id="chunk:1",
            document_name="Doc 1",
            excerpt="Alice directed Inception.",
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
    assert result.metadata["synthesize_response"] is False
    assert result.metadata["response_synthesis_skipped"] is True


class EmptyResultGraphStore:
    def __init__(self):
        self.calls = []

    def vector_search(self, index_name, query_vector, k, label=None, filters=None):
        self.calls.append(("vector_search", {}))
        return []

    def keyword_search(self, index_name, query_text, k, label=None, filters=None):
        self.calls.append(("keyword_search", {}))
        return []

    def execute_query(self, query, parameters=None):
        return []

    def fetch_entity_context(self, matches, **kwargs):
        return []


class EmptyEmbedder:
    async def async_embed_query(self, text):
        return [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_hybrid_search_with_empty_vector_and_keyword_results():
    store = EmptyResultGraphStore()
    embedder = EmptyEmbedder()
    retriever = HybridEntityRetriever(
        cast(Any, store),
        cast(Any, embedder),
        retrieval_query=None,
        vector_index_name="entity-vector",
        fulltext_index_name="entity-names",
    )

    result = await retriever.search("test query", top_k=5)

    assert result.items == []




class BrokenCitationStore(FakeGraphStore):
    """Fails citation resolution with a message that must never leak."""

    def resolve_chunk_citations(self, graph_name, chunk_ids):
        raise RuntimeError("driver said: password=hunter2")


@pytest.mark.asyncio
async def test_local_search_reports_citation_failure_without_leaking_payloads():
    store = BrokenCitationStore()
    retriever = LocalSearchRetriever(
        cast(Any, store), cast(Any, FakeLLM()), cast(Any, FakeEmbedder()),
    )

    result = await retriever.search("Who directed Inception?", top_k=2)

    assert result.citations == []
    assert {"code": "citation_resolution_failed", "stage": "chunk"} in result.metadata["citation_warnings"]
    assert "hunter2" not in str(result.metadata)
    # A degraded citation list must not cost the caller the answer.
    assert result.context
    assert result.answer
