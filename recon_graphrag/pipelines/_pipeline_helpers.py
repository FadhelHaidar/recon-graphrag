"""Stateless validation, metadata, ID, and formatting helpers for GraphBuilderPipeline."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from recon_graphrag.extraction.schema import GraphSchema, NodeType
from recon_graphrag.extraction.structured import row_text
from recon_graphrag.extraction.types import ExtractedRelationship, GraphExtraction
from recon_graphrag.observability import UsageTrackingLLM, render_usage_table, usage_snapshot


class _FileMetadata(dict):
    """Carry a file wrapper's default document ID outside the metadata mapping."""

    def __init__(self, metadata: dict, document_id: str) -> None:
        super().__init__(metadata)
        self.default_document_id = document_id


def extraction_diagnostic(error: Exception) -> str:
    """Format a safe diagnostic string without leaking secrets or source text."""
    name = type(error).__name__
    known_types = {
        "Exception", "RuntimeError", "ValueError", "TypeError", "KeyError",
        "JSONDecodeError", "TimeoutError", "ConnectionError", "APIError",
        "APIStatusError", "APIConnectionError", "APITimeoutError",
        "AuthenticationError", "PermissionDeniedError", "RateLimitError",
        "BadRequestError", "NotFoundError", "UnprocessableEntityError",
        "InternalServerError", "OpenAICompatibleProviderError",
    }
    name = name if name in known_types else "Exception"
    status = vars(error).get("status_code")
    status = status if type(status) is int and 400 <= status <= 599 else None
    if status in (401, 403) or name in {"AuthenticationError", "PermissionDeniedError"}:
        hint = "Check provider credentials and model access."
    elif status == 429 or name == "RateLimitError":
        hint = "Check provider quota/rate limits; reduce extraction_concurrency or retry later."
    elif (status is not None and status >= 500) or name == "InternalServerError":
        hint = "Provider service error; retry later or check provider availability."
    elif status is not None:
        hint = "Check provider model, request limits and configuration."
    elif name in {"TimeoutError", "APITimeoutError", "ConnectionError", "APIConnectionError"}:
        hint = "Check provider connectivity/timeouts; reduce extraction_concurrency or retry later."
    elif name == "OpenAICompatibleProviderError":
        hint = "Provider returned an error payload; check provider availability and configuration."
    elif name == "JSONDecodeError":
        hint = "Check extraction schema, prompt templates and structured-output support."
    elif name in {"ValueError", "TypeError", "KeyError"}:
        hint = "Check provider response format, extraction schema and prompt compatibility."
    else:
        hint = "Check provider configuration and extraction schema/prompt compatibility."
    status_context = f" status={status}" if status is not None else ""
    return f"exception={name}{status_context}; {hint}"


def hash_text(text: str) -> str:
    """Return the SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_rows(rows: list[dict]) -> str:
    """Hash row texts incrementally with identical output to joining with '\\n\\n'."""
    hasher = hashlib.sha256()
    for index, row in enumerate(rows):
        if index > 0:
            hasher.update(b"\n\n")
        hasher.update(row_text(row).encode("utf-8"))
    return hasher.hexdigest()


def make_document_id_from_hash(text_hash: str, metadata: dict) -> str:
    """Derive a stable document ID from metadata or content hash."""
    explicit = metadata.get("document_id")
    if explicit:
        return str(explicit)
    source = metadata.get("source") or metadata.get("title")
    if source:
        return f"doc:{hash_text(str(source))[:16]}"
    return f"doc:{text_hash[:16]}"


def make_document_id(text: str, metadata: dict) -> str:
    """Derive a stable document ID from raw text and metadata."""
    return make_document_id_from_hash(hash_text(text), metadata)


def file_document_id(path: str | Path, worksheet: str | None = None) -> str:
    """Hash the canonical file path and optional worksheet title."""
    identity = str(Path(path).resolve())
    if worksheet is not None:
        identity = f"{identity}\0{worksheet}"
    return f"doc:{hash_text(identity)[:16]}"


def file_metadata(
    path: str | Path, metadata: dict | None, worksheet: str | None = None
) -> dict:
    """Build file metadata carrying a default file document ID when absent."""
    provided = metadata or {}
    result = {"source": Path(path).name, **provided}
    if not provided.get("document_id") and "source" not in provided:
        return _FileMetadata(result, file_document_id(path, worksheet))
    return result


def require_schema(schema: GraphSchema) -> None:
    """Raise ValueError when schema is not a GraphSchema instance."""
    if not isinstance(schema, GraphSchema):
        raise ValueError(
            "schema must be a GraphSchema; to auto-generate one from sample "
            "text, call analyze_schema/aanalyze_schema and pass the result"
        )


def require_concurrency(
    extraction_concurrency: int, document_concurrency: int | None = None
) -> None:
    """Validate extraction and optional document concurrency bounds."""
    if extraction_concurrency < 1:
        raise ValueError("extraction_concurrency must be at least 1")
    if document_concurrency is not None and document_concurrency < 1:
        raise ValueError("document_concurrency must be at least 1")


def validate_document_envelopes(documents: list[dict]) -> None:
    """Validate structure and field types of build_from_documents envelopes."""
    if not isinstance(documents, list):
        raise ValueError("documents must be a list")

    for envelope in documents:
        if not isinstance(envelope, dict):
            raise ValueError("each document envelope must be a dict")

        has_text = "text" in envelope
        has_pages = "pages" in envelope

        if has_text and has_pages:
            raise ValueError(
                "document envelope must not contain both 'text' and 'pages'"
            )
        if not has_text and not has_pages:
            raise ValueError(
                "document envelope must contain either 'text' or 'pages'"
            )

        if has_text and not isinstance(envelope["text"], str):
            raise ValueError("document envelope 'text' must be a string")
        if has_pages and not isinstance(envelope["pages"], list):
            raise ValueError("document envelope 'pages' must be a list")

        metadata = envelope.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("document envelope 'metadata' must be a dict")


def identity_properties(schema: GraphSchema) -> dict[str, str] | None:
    """Map node labels to non-name identity properties."""
    props = {
        node_type.label: node_type.identity_property
        for node_type in schema.node_types
        if node_type.identity_property and node_type.identity_property != "name"
    }
    return props or None


def build_assembly_schema(
    mapping_schema: GraphSchema, llm_schema: GraphSchema
) -> GraphSchema:
    """Combine direct row mapping node types with LLM extraction schema types."""
    assembly_node_types = {node.label: node for node in llm_schema.node_types}
    for direct in mapping_schema.node_types:
        extracted = assembly_node_types.get(direct.label)
        properties = (
            {prop.name: prop for prop in extracted.properties} if extracted else {}
        )
        properties.update({prop.name: prop for prop in direct.properties})
        assembly_node_types[direct.label] = NodeType(
            label=direct.label,
            properties=list(properties.values()),
            identity_property=direct.identity_property,
        )
    return GraphSchema(list(assembly_node_types.values()), [])


def link_extracted_nodes_to_anchors(
    validated: GraphExtraction,
    target: GraphExtraction,
    anchor_specs: list[tuple[str, str, str]],
) -> None:
    """Merge extracted nodes and link non-self nodes to row anchors."""
    target.nodes.extend(validated.nodes)
    target.relationships.extend(validated.relationships)
    for anchor_key, anchor_identity, rel_type in anchor_specs:
        if not anchor_key:
            continue
        anchor_label = anchor_key.split(":", 1)[0]
        anchor_identity_norm = anchor_identity.strip().lower()
        anchor_key_norm = anchor_key.strip().lower()
        for node in validated.nodes:
            # Skip self-links; entity resolution merges matching direct anchors.
            node_id_norm = node.id.strip().lower()
            raw_name = node.properties.get("name")
            node_name_norm = (
                raw_name.strip().lower() if isinstance(raw_name, str) else ""
            )
            if node_id_norm in (anchor_identity_norm, anchor_key_norm):
                continue
            if (
                node.label == anchor_label
                and node_name_norm
                and node_name_norm == anchor_identity_norm
            ):
                continue
            target.relationships.append(
                ExtractedRelationship(
                    source_id=anchor_key,
                    target_id=node.id,
                    type=rel_type,
                )
            )


def format_finalize_summary(
    resolution: dict | None,
    validation: dict,
    token_usage: dict | None = None,
) -> str:
    """Format the post-resolution graph summary table."""
    lines = [
        "graph build summary:",
        f"  final graph: {validation.get('entity_count')} entities, "
        f"{validation.get('entity_relationship_count')} relationships",
    ]
    if resolution and resolution.get("skipped"):
        lines.append(f"  entity resolution: skipped ({resolution.get('reason')})")
    elif resolution:
        merged_groups = resolution.get("merged_groups", 0)
        llm_merged = len(resolution.get("ai_merged_review_groups", []))
        deterministic = merged_groups - llm_merged
        lines.append(
            f"  entity resolution ({resolution.get('strategy')}): "
            f"{resolution.get('merged_nodes', 0)} nodes merged "
            f"across {merged_groups} groups "
            f"(deterministic={deterministic}, llm={llm_merged}); "
            f"{len(resolution.get('review_groups', []))} flagged for review"
        )
    if token_usage:
        lines.append("")
        lines.append(render_usage_table(token_usage))
    return "\n".join(lines)


def graph_store_name(graph_store: object) -> str:
    """Return a short readable name derived from a graph store class."""
    class_name = type(graph_store).__name__
    suffix = "GraphStore"
    if class_name.endswith(suffix) and len(class_name) > len(suffix):
        return class_name[: -len(suffix)]
    return class_name


def format_chunk_validation_error(context: str, error: ValueError) -> str:
    """Format a safe chunk validation error naming only schema field paths."""
    path = re.fullmatch(
        r"((?:nodes|relationships)\[\d+\]\.properties(?:\.[^\r\n]+)?): "
        r"(expected (?:an object|a finite number|STRING|INTEGER|FLOAT|"
        r"BOOLEAN|DATE|DATETIME|LIST)|required property is missing or null)",
        str(error),
    )
    field = f" field={path[1]}: {path[2]}" if path else ""
    return f"Validation failed ({context}{field})"


def attach_document_usage(
    llm: Any, batch_scope_id: str | None, result: dict
) -> None:
    """Attach per-document token usage and merge into batch scope totals."""
    doc_usage = usage_snapshot(llm)
    if doc_usage is None:
        return
    result["token_usage"] = {
        "totals": doc_usage["totals"],
        "stages": doc_usage["stages"],
    }
    if batch_scope_id and isinstance(llm, UsageTrackingLLM):
        llm._ledger._merge_summary(batch_scope_id, doc_usage)


def forget_document_usage(llm: Any, doc_run_id: str) -> None:
    """Drop ephemeral per-document usage ledger entry after completion."""
    if isinstance(llm, UsageTrackingLLM):
        llm._ledger.forget(doc_run_id)
