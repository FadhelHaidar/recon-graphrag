"""Shared search result and index configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field

from recon_graphrag.models.artifacts import Citation, DocumentSource


@dataclass
class SearchResult:
    """Result from a local, global, or DRIFT search."""

    query: str
    mode: str  # "local", "global", "drift"
    answer: str
    context: str = ""
    citations: list[Citation] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    # Populated only when the caller sets include_graph_evidence=True.
    graph: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.mode.upper()}] {self.answer}"

    @property
    def sources(self) -> list[DocumentSource]:
        """Group citations by document for display."""
        by_doc: dict[str, list[Citation]] = {}
        for citation in self.citations:
            by_doc.setdefault(citation.document_id, []).append(citation)
        return [
            DocumentSource(doc_id, chunks[0].document_name if chunks else None, chunks)
            for doc_id, chunks in by_doc.items()
        ]


@dataclass
class IndexConfig:
    """Configuration for graph-store vector and fulltext indexes."""

    entity_vector_index: str = "entity-embeddings"
    entity_fulltext_index: str = "entity-names"
    community_vector_index: str = "community-report-embeddings"
    entity_label: str = "__Entity__"
    community_label: str = "Community"
    community_report_embedding_property: str = "report_embedding"
