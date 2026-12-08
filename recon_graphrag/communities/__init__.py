"""Community detection, summarization, and report embedding."""

from typing import TYPE_CHECKING

from recon_graphrag.communities.detection import BaseCommunityDetector
from recon_graphrag.communities.embedder import CommunityReportEmbedder
from recon_graphrag.communities.factory import (
    create_community_detector,
    register_community_detector,
)
from recon_graphrag.communities.pipeline import CommunityPipeline
from recon_graphrag.communities.summarization import CommunitySummarizer

if TYPE_CHECKING:
    from recon_graphrag.communities.memgraph.detection import MemgraphCommunityDetector
    from recon_graphrag.communities.neo4j.detection import Neo4jCommunityDetector

__all__ = [
    "BaseCommunityDetector",
    "CommunityPipeline",
    "CommunityReportEmbedder",
    "CommunitySummarizer",
    "MemgraphCommunityDetector",
    "Neo4jCommunityDetector",
    "create_community_detector",
    "register_community_detector",
]


def __getattr__(name: str):
    if name == "Neo4jCommunityDetector":
        from recon_graphrag.communities.neo4j.detection import Neo4jCommunityDetector

        return Neo4jCommunityDetector
    if name == "MemgraphCommunityDetector":
        from recon_graphrag.communities.memgraph.detection import MemgraphCommunityDetector

        return MemgraphCommunityDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
