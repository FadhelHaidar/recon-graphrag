"""Canonical embedding text, summary context filters, and SHA-256 fingerprints."""

from __future__ import annotations

import hashlib
import json
from typing import Any

STANDARD_CONTEXT_FIELDS = (
    "name", "title", "description", "canonical_key", "human_readable_id", "aliases",
)

INTERNAL_CONTEXT_FIELDS = {
    "embedding", "graph_name", "id", "created", "updated", "text", "text_hash", "source_chunk_ids",
}

_NON_CONTEXT_FIELDS = INTERNAL_CONTEXT_FIELDS | set(STANDARD_CONTEXT_FIELDS) | {
    "uid", "descriptions", "observation_count", "type", "weight",
}


def value_to_text(value: Any) -> str:
    """Render a property value as embedding text expects."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return ", ".join(f"{k}: {value_to_text(v)}" for k, v in value.items() if v is not None)
    if isinstance(value, (list, tuple, set)):
        return ", ".join(text for item in value if (text := value_to_text(item)))
    return str(value)


def entity_domain_type(
    *, labels: list[str] | None, entity_type: Any = None, fallback: str = "Entity"
) -> str:
    """Return the recorded entity type, or the first non-internal domain label."""
    if isinstance(entity_type, str) and entity_type:
        return entity_type
    return next((label for label in (labels or []) if label != "__Entity__"), fallback)


def entity_embedding_text(
    *, labels: list[str] | None, name: Any, description: Any, entity_type: Any = None
) -> str:
    """Build the canonical text embedded for one entity."""
    label = entity_domain_type(labels=labels, entity_type=entity_type)
    parts = [f"{label}: {value_to_text(name)}"]
    if desc := value_to_text(description):
        parts.append(desc)
    return " - ".join(parts)


def text_fingerprint(text: str) -> str:
    """Return the SHA-256 hex digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def entity_embedding_fingerprint(
    *, labels: list[str] | None, name: Any, description: Any, entity_type: Any = None
) -> str:
    """Hash the canonical embedding text for one entity."""
    return text_fingerprint(
        entity_embedding_text(labels=labels, name=name, description=description, entity_type=entity_type)
    )


def embedder_fingerprint(embedder: Any) -> str:
    """Return a SHA-256 identity fingerprint for the embedding provider and model."""
    inner = getattr(embedder, "_embedder", embedder)
    model = getattr(inner, "model", None)
    identity = {
        "class": f"{type(inner).__module__}.{type(inner).__qualname__}",
        "model": _model_name(model),
        "params": getattr(embedder, "_model_params", None) or getattr(inner, "_model_params", None),
        "dim": getattr(embedder, "target_embedding_dim", None) or getattr(inner, "target_embedding_dim", None),
    }
    return text_fingerprint(json.dumps(identity, sort_keys=True, default=str))


def _model_name(model: Any) -> str | None:
    if model is None or isinstance(model, str):
        return model
    for attr in ("model_name_or_path", "name_or_path", "model_name"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value:
            return value
    return f"{type(model).__module__}.{type(model).__qualname__}"


def summary_context_properties(item: dict) -> dict:
    """Exclude SDK bookkeeping and empty domain values from summary context."""
    return {
        key: value
        for key, value in (item.get("props") or {}).items()
        if key not in _NON_CONTEXT_FIELDS
        and not key.startswith(("embedding_", "description_"))
        and value not in (None, "", [], {})
    }


def entity_summary_fingerprint(entity: dict) -> str:
    """Hash the normalized entity inputs that the summary prompt consumes."""
    payload = {
        "id": entity.get("entity_id") or entity.get("id"),
        "name": str(entity.get("name") or entity.get("entity_id") or ""),
        "type": str(entity.get("type") or "Entity"),
        "descriptions": sorted(str(t).strip() for t in (entity.get("descriptions") or []) if str(t).strip()),
        "properties": {k: str(v) for k, v in summary_context_properties(entity).items()},
    }
    return text_fingerprint(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def report_embedding_text(title: str | None, report_text: str | None) -> str:
    """Build the canonical string embedded for one community report."""
    # Keep existing formatting (" - "-joined stripped title and text) so vector spaces stay compatible.
    return " - ".join(part for part in ((title or "").strip(), (report_text or "").strip()) if part)


def report_embedding_fingerprint(title: str | None, report_text: str | None) -> str:
    """Hash the canonical report text that an embedding vector represents."""
    return text_fingerprint(report_embedding_text(title, report_text))


__all__ = [
    "INTERNAL_CONTEXT_FIELDS",
    "STANDARD_CONTEXT_FIELDS",
    "embedder_fingerprint",
    "entity_domain_type",
    "entity_embedding_fingerprint",
    "entity_embedding_text",
    "entity_summary_fingerprint",
    "report_embedding_fingerprint",
    "report_embedding_text",
    "summary_context_properties",
    "text_fingerprint",
    "value_to_text",
]
