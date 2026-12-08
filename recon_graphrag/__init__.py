"""Recon-GraphRAG: a layered GraphRAG SDK for Neo4j and Memgraph."""

from typing import TYPE_CHECKING

from recon_graphrag._version import __version__, get_git_sha
from recon_graphrag.communities import (
    BaseCommunityDetector,
    CommunityPipeline,
    CommunityReportEmbedder,
    CommunitySummarizer,
    create_community_detector,
    register_community_detector,
)
from recon_graphrag.embeddings import (
    BaseEmbedder,
    ModelParamsEmbedder,
    create_embedder,
    detect_embedding_dim,
)
from recon_graphrag.extraction.prompts import SchemaPromptBuilder
from recon_graphrag.extraction.schema import (
    GraphSchema,
    NodeType,
    PropertyType,
    RelationshipType,
    build_schema,
    load_schema_json,
    save_schema_json,
    schema_to_dict,
)
from recon_graphrag.extraction.schema_analyzer import aanalyze_schema, analyze_schema
from recon_graphrag.extraction.structured import (
    ColumnEntity,
    RowMapping,
    RowRelationship,
    TextColumn,
    iter_csv,
    iter_excel,
    iter_sql,
)
from recon_graphrag.graphdb import (
    CommunityStore,
    CypherGraphWriter,
    GraphReadStore,
    GraphStore,
    GraphWriter,
    IndexStore,
    QueryStore,
    SummaryStore,
    VectorStore,
)
from recon_graphrag.llm import BaseLLM, LLMResponse, LLMUsage, create_llm
from recon_graphrag.models.graph import (
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    EvidenceLink,
    GraphDocument,
    RelationshipRecord,
    graph_document_from_dict,
    graph_document_to_dict,
    load_graph_document_json,
    save_graph_document_json,
)
from recon_graphrag.models.types import IndexConfig, SearchResult
from recon_graphrag.observability import (
    JsonlUsageSink,
    TokenUsageEvent,
    TokenUsageLedger,
    UsageTrackingLLM,
    load_usage_events,
    render_usage_table,
    run_scope,
    summarize_events,
    token_stage,
    track_usage,
    usage_delta,
    usage_snapshot,
)
from recon_graphrag.pipelines import (
    ChunkEmbedder,
    DescriptionSummarizer,
    EntityEmbedder,
    GraphBuilderPipeline,
)
from recon_graphrag.resolution import (
    BaseEntityResolver,
    create_entity_resolver,
    register_entity_resolver,
)
from recon_graphrag.retrieval import (
    BaseRetriever,
    DriftAction,
    DriftQueryState,
    DriftSearchConfig,
    DriftSearchRetriever,
    GlobalSearchRetriever,
    LocalSearchRetriever,
)

# Backend classes are loaded lazily via __getattr__ so database drivers stay off import path.
if TYPE_CHECKING:
    from recon_graphrag.communities.memgraph.detection import MemgraphCommunityDetector
    from recon_graphrag.communities.neo4j.detection import Neo4jCommunityDetector
    from recon_graphrag.graphdb.index_manager import IndexManager
    from recon_graphrag.graphdb.memgraph.store import MemgraphGraphStore
    from recon_graphrag.graphdb.neo4j.store import Neo4jGraphStore
    from recon_graphrag.resolution.memgraph.resolver import MemgraphEntityResolver
    from recon_graphrag.resolution.neo4j.resolver import Neo4jEntityResolver

_LAZY_EXPORTS = {
    "Neo4jGraphStore": ("recon_graphrag.graphdb.neo4j.store", "Neo4jGraphStore"),
    "MemgraphGraphStore": ("recon_graphrag.graphdb.memgraph.store", "MemgraphGraphStore"),
    "IndexManager": ("recon_graphrag.graphdb.index_manager", "IndexManager"),
    "Neo4jEntityResolver": ("recon_graphrag.resolution.neo4j.resolver", "Neo4jEntityResolver"),
    "MemgraphEntityResolver": ("recon_graphrag.resolution.memgraph.resolver", "MemgraphEntityResolver"),
    "Neo4jCommunityDetector": ("recon_graphrag.communities.neo4j.detection", "Neo4jCommunityDetector"),
    "MemgraphCommunityDetector": ("recon_graphrag.communities.memgraph.detection", "MemgraphCommunityDetector"),
}

__all__ = [
    "__version__",
    "get_git_sha",
    # Models
    "ChunkRecord",
    "DocumentRecord",
    "EntityRecord",
    "EvidenceLink",
    "GraphDocument",
    "IndexConfig",
    "RelationshipRecord",
    "SearchResult",
    "graph_document_from_dict",
    "graph_document_to_dict",
    "load_graph_document_json",
    "save_graph_document_json",
    # LLM & Embeddings
    "BaseLLM",
    "LLMResponse",
    "LLMUsage",
    "create_llm",
    "BaseEmbedder",
    "ModelParamsEmbedder",
    "create_embedder",
    "detect_embedding_dim",
    # Observability
    "JsonlUsageSink",
    "TokenUsageEvent",
    "TokenUsageLedger",
    "UsageTrackingLLM",
    "load_usage_events",
    "render_usage_table",
    "run_scope",
    "summarize_events",
    "token_stage",
    "track_usage",
    "usage_delta",
    "usage_snapshot",
    # GraphDB
    "CommunityStore",
    "CypherGraphWriter",
    "GraphReadStore",
    "GraphStore",
    "GraphWriter",
    "IndexManager",
    "IndexStore",
    "MemgraphGraphStore",
    "Neo4jGraphStore",
    "QueryStore",
    "SummaryStore",
    "VectorStore",
    # Extraction & Schema
    "ColumnEntity",
    "GraphSchema",
    "NodeType",
    "PropertyType",
    "RelationshipType",
    "RowMapping",
    "RowRelationship",
    "SchemaPromptBuilder",
    "TextColumn",
    "aanalyze_schema",
    "analyze_schema",
    "build_schema",
    "iter_csv",
    "iter_excel",
    "iter_sql",
    "load_schema_json",
    "save_schema_json",
    "schema_to_dict",
    # Resolution
    "BaseEntityResolver",
    "MemgraphEntityResolver",
    "Neo4jEntityResolver",
    "create_entity_resolver",
    "register_entity_resolver",
    # Communities
    "BaseCommunityDetector",
    "CommunityPipeline",
    "CommunityReportEmbedder",
    "CommunitySummarizer",
    "MemgraphCommunityDetector",
    "Neo4jCommunityDetector",
    "create_community_detector",
    "register_community_detector",
    # Pipelines
    "ChunkEmbedder",
    "DescriptionSummarizer",
    "EntityEmbedder",
    "GraphBuilderPipeline",
    # Retrieval
    "BaseRetriever",
    "DriftAction",
    "DriftQueryState",
    "DriftSearchConfig",
    "DriftSearchRetriever",
    "GlobalSearchRetriever",
    "LocalSearchRetriever",
]


def __getattr__(name: str):
    if target := _LAZY_EXPORTS.get(name):
        module = __import__(target[0], fromlist=[target[1]])
        return getattr(module, target[1])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
