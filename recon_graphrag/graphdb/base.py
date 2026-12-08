"""Composed GraphStore capability protocols and GraphWriter interface."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from recon_graphrag.models.artifacts import CommunityReport
from recon_graphrag.models.graph import GraphDocument
from recon_graphrag.models.types import IndexConfig


@runtime_checkable
class QueryStore(Protocol):
    """Minimal query execution capability shared by graph backends."""

    backend_name: str

    def execute_query(self, query: str, parameters: dict | None = None) -> list[dict]:
        """Run a backend query and return materialized row dictionaries."""
        ...


@runtime_checkable
class IndexStore(Protocol):
    """Vector, fulltext, and schema constraint management."""

    def create_indexes(self, config: IndexConfig | None = None, embedding_dim: int = 1536) -> None:
        """Create required vector, fulltext, and uniqueness indexes."""
        ...

    def drop_indexes(self, config: IndexConfig | None = None) -> None:
        """Drop existing vector and fulltext indexes."""
        ...

    def create_vector_index(
        self, name: str, label: str, embedding_property: str, dimensions: int, similarity_fn: str = "cosine",
    ) -> None:
        """Create a backend vector index."""
        ...

    def create_fulltext_index(self, name: str, label: str, node_properties: list[str]) -> None:
        """Create a backend fulltext or text index."""
        ...


@runtime_checkable
class VectorStore(Protocol):
    """Vector upsert and semantic/keyword search operations."""

    def upsert_vectors(
        self, node_ids: list[str], embedding_property: str, vectors: list[list[float]],
        *, content_fingerprints: list[str] | None = None, model_fingerprint: str | None = None,
    ) -> None:
        """Batch upsert node embeddings matched by backend node ID."""
        ...

    def vector_search(
        self, index_name: str, query_vector: list[float], k: int,
        label: str | None = None, filters: dict | None = None,
    ) -> list[dict]:
        """Return matching rows containing id and score keys."""
        ...

    def keyword_search(
        self, index_name: str, query_text: str, k: int,
        label: str | None = None, filters: dict | None = None,
    ) -> list[dict]:
        """Return fulltext matching rows containing id and score keys."""
        ...

    def get_unembedded_entities(
        self, graph_name: str, limit: int = 500, model_fingerprint: str | None = None,
        *, exclude_ids: list[str | int] | None = None,
    ) -> list[dict]:
        """Return pending entities with missing or stale vectors."""
        ...

    def get_unembedded_chunks(
        self, graph_name: str, limit: int = 500, model_fingerprint: str | None = None,
        *, exclude_ids: list[str | int] | None = None,
    ) -> list[dict]:
        """Return pending chunks with missing or stale vectors."""
        ...

    def get_unembedded_community_reports(
        self, graph_name: str, limit: int = 500,
        *, model_fingerprint: str | None = None, exclude_keys: list[dict] | None = None,
        expected_generation: str | None = None,
    ) -> list[dict]:
        """Return pending community reports for the selected generation."""
        ...

    def upsert_community_report_vectors(
        self, graph_name: str, pairs: list[dict], *, model_fingerprint: str | None = None,
    ) -> int:
        """Certify and write community report embeddings for matching snapshots."""
        ...

    def mark_community_report_embeddings_failed(self, graph_name: str, pairs: list[dict]) -> int:
        """Record embedding failure markers for matching report snapshots."""
        ...

    def vector_search_community_reports(
        self, query_vector: list[float], graph_name: str, top_k: int = 3, level: int | None = None,
    ) -> list[dict]:
        """Search embedded community reports ordered by similarity score."""
        ...


@runtime_checkable
class SummaryStore(Protocol):
    """Entity and relationship description summarization persistence."""

    def get_entities_needing_summary(self, graph_name: str, limit: int = 500) -> list[dict]:
        """Return entities whose raw descriptions require summarization."""
        ...

    def get_relationships_needing_summary(self, graph_name: str, limit: int = 500) -> list[dict]:
        """Return relationships whose raw descriptions require summarization."""
        ...

    def persist_entity_summaries(self, graph_name: str, summaries: list[dict]) -> None:
        """Persist entity summary text and status fields."""
        ...

    def persist_relationship_summaries(self, graph_name: str, summaries: list[dict]) -> None:
        """Persist relationship summary text and status fields."""
        ...

    def backfill_descriptions(self, graph_name: str | None = None) -> None:
        """Set missing entity descriptions to empty strings."""
        ...


@runtime_checkable
class CommunityStore(Protocol):
    """Community hierarchy queries and generation-certified report persistence."""

    def get_communities(self, graph_name: str, level: int | None = None) -> list[dict]:
        """Return communities for graph_name, optionally filtered by level."""
        ...

    def get_community_stats(self, graph_name: str) -> list[dict]:
        """Return entity and child counts for every community."""
        ...

    def get_community_generations(self, graph_name: str, level: int) -> list[str | None]:
        """Return distinct generation tokens observed at one level."""
        ...

    def store_community_report(
        self, report: CommunityReport, graph_name: str, *, expected_generation: str | None = None,
    ) -> bool:
        """Persist one report when expected_generation matches, returning whether written."""
        ...

    def mark_community_report_failed(
        self, graph_name: str, community_id: str, level: int, error: str,
        *, expected_generation: str | None = None,
    ) -> bool:
        """Record a report generation failure when expected_generation matches."""
        ...

    def get_community_ranked_context(self, graph_name: str, community_id: str, level: int = 0) -> list[dict]:
        """Fetch degree-ranked member and relationship rows for one community."""
        ...

    def fetch_community_member_graph(
        self, graph_name: str, community_id: str, level: int, member_limit: int = 25,
    ) -> list[dict]:
        """Fetch degree-ranked members and member-to-member edges for one community."""
        ...

    def get_child_community_reports(
        self, graph_name: str, community_id: str, level: int, child_level: int,
    ) -> list[dict]:
        """Fetch child community reports under a parent community."""
        ...

    def get_community_reports_by_keys(self, graph_name: str, keys: list[dict], top_k: int) -> list[dict]:
        """Fetch community reports matching explicit (id, level) keys."""
        ...

    def count_communities_with_reports(self, graph_name: str) -> int:
        """Count communities in graph_name that carry report text."""
        ...


@runtime_checkable
class GraphReadStore(Protocol):
    """Retrieval context queries, claim/citation lookups, and count diagnostics."""

    def fetch_entity_context(
        self, matches: list[dict], retrieval_query: str | None = None,
        query_params: dict | None = None, mode: str = "local", graph_name: str | None = None,
    ) -> list[dict]:
        """Fetch formatted entity, relationship, and chunk context for seed matches."""
        ...

    def get_claims_for_entities(self, graph_name: str, entity_ids: list[str]) -> list[dict]:
        """Fetch claims linked to the given entity IDs."""
        ...

    def resolve_chunk_citations(self, graph_name: str, chunk_ids: list[str]) -> list[dict]:
        """Resolve chunk IDs to document and excerpt citation metadata."""
        ...

    def validate_graph_build(self, graph_name: str | None = None) -> dict:
        """Return node and relationship diagnostic counts for the graph."""
        ...

    def get_entity_count(self, graph_name: str | None = None) -> int:
        """Count __Entity__ nodes."""
        ...

    def get_chunk_count(self, graph_name: str | None = None) -> int:
        """Count Chunk nodes."""
        ...

    def get_evidence_link_count(self, graph_name: str | None = None) -> int:
        """Count FROM_CHUNK relationships."""
        ...

    def get_relationship_count(self, graph_name: str | None = None) -> int:
        """Count entity-to-entity relationships."""
        ...


@runtime_checkable
class GraphStore(
    QueryStore, IndexStore, VectorStore, SummaryStore, CommunityStore, GraphReadStore, Protocol
):
    """Full graph database store protocol composing all six storage capabilities."""


@runtime_checkable
class GraphWriter(Protocol):
    """Protocol for persisting GraphDocument records into a graph store."""

    def write_graph_document(self, graph_document: GraphDocument) -> dict[str, int]:
        """Persist a GraphDocument atomically and return written record counts."""
        ...


__all__ = [
    "CommunityStore", "GraphReadStore", "GraphStore", "GraphWriter",
    "IndexStore", "QueryStore", "SummaryStore", "VectorStore",
]
