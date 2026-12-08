"""Versioned artifact types for provenance, claims, and community reports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

ARTIFACT_SCHEMA_VERSION = "1.1"
ARTIFACT_PROMPT_VERSION = "0.1"  # Updated when prompts change.


@dataclass(frozen=True)
class SourceReference:
    """Internal provenance linking an observation back to its source chunk."""

    document_id: str
    chunk_id: str
    document_name: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass(frozen=True)
class Citation:
    """User-facing citation returned in search results."""

    document_id: str
    chunk_id: str
    document_name: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    excerpt: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentSource:
    """Citations grouped by document for display."""

    document_id: str
    document_name: str | None
    chunk_list: list[Citation] = field(default_factory=list)


@dataclass
class DescriptionObservation:
    """Single description observation for an entity."""

    entity_id: str
    description: str
    source: SourceReference
    created_at: str | None = None


@dataclass
class ClaimRecord:
    """Claim or covariate extracted from text."""

    id: str
    entity_id: str
    claim_type: str
    description: str
    source: SourceReference
    status: str = "active"
    graph_name: str = "entity-graph"
    created_at: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    object_entity_id: str | None = None
    source_text: str | None = None
    text_unit_id: str | None = None


@dataclass(frozen=True)
class FindingReference:
    """Typed reference from a finding to evidence in the community context."""

    target_id: str
    target_type: str  # "entity", "relationship", "claim"


@dataclass
class CommunityFinding:
    """Single finding within a community report."""

    id: str
    description: str
    references: list[FindingReference] = field(default_factory=list)
    rank: float = 0.0


@dataclass
class ArtifactVersion:
    """Version metadata attached to derived artifacts."""

    schema_version: str = ARTIFACT_SCHEMA_VERSION
    prompt_version: str = ARTIFACT_PROMPT_VERSION
    input_fingerprint: str | None = None
    created_at: str | None = None


@dataclass
class CommunityReport:
    """Structured community report."""

    id: str
    community_id: str
    level: int
    findings: list[CommunityFinding] = field(default_factory=list)
    summary: str = ""
    title: str = ""
    rating: float | None = None
    rating_explanation: str | None = None
    version: ArtifactVersion = field(default_factory=ArtifactVersion)
    context_tokens_used: int | None = None
    context_truncated: bool = False


def source_ref(source: SourceReference) -> str:
    """Render a stable source reference tag."""
    return f"[Source:{source.document_id}:{source.chunk_id}]"


def report_to_json(report: CommunityReport) -> str:
    """Serialize a community report to sorted-key JSON."""
    data = {
        "id": report.id,
        "community_id": report.community_id,
        "level": report.level,
        "title": report.title,
        "findings": [
            {
                "id": f.id, "description": f.description, "rank": f.rank,
                "references": [{"target_id": r.target_id, "target_type": r.target_type} for r in f.references],
            }
            for f in report.findings
        ],
        "summary": report.summary,
        "rating": report.rating,
        "rating_explanation": report.rating_explanation,
        "version": {
            "schema_version": report.version.schema_version,
            "prompt_version": report.version.prompt_version,
            "input_fingerprint": report.version.input_fingerprint,
            "created_at": report.version.created_at,
        },
    }
    return json.dumps(data, indent=2, sort_keys=True)


def report_to_text(report: CommunityReport) -> str:
    """Render a community report as plain text for storage and retrieval."""
    lines = [report.title] if report.title else []
    lines.append(f"Community {report.community_id} (level {report.level})")
    if report.rating is not None:
        lines.append(f"Rating: {report.rating}")
        if report.rating_explanation:
            lines.append(report.rating_explanation)
    sorted_findings = sorted(report.findings, key=lambda f: (-f.rank, f.id))
    if sorted_findings:
        lines.append("")
        for f in sorted_findings:
            refs = ", ".join(f"{r.target_type}:{r.target_id}" for r in f.references)
            lines.append(f"- {f.description}{f' [refs: {refs}]' if refs else ''}")
    if report.summary:
        lines.extend(["", report.summary])
    return "\n".join(lines)


def citation_excerpt(text: str, max_chars: int = 200) -> str:
    """Return a bounded excerpt from chunk text for citations."""
    return text if len(text) <= max_chars else text[:max_chars] + "..."


__all__ = [
    "ARTIFACT_PROMPT_VERSION", "ARTIFACT_SCHEMA_VERSION", "ArtifactVersion",
    "Citation", "ClaimRecord", "CommunityFinding", "CommunityReport",
    "DescriptionObservation", "DocumentSource", "FindingReference",
    "SourceReference", "citation_excerpt", "report_to_json", "report_to_text",
    "source_ref",
]
