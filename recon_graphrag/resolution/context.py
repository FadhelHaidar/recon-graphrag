"""Shared helpers for property-aware entity resolution review and conflict checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from recon_graphrag.models.text import INTERNAL_CONTEXT_FIELDS, STANDARD_CONTEXT_FIELDS

CONTEXT_VALUE_LIMIT = 500
CONTEXT_SEQUENCE_LIMIT = 8


def build_entity_profiles(
    entities_by_node_id: dict[Any, Any], node_ids: Sequence[Any],
    *, context_properties: dict[str, list[str]] | list[str] | None = None, context_mode: str = "safe_defaults",
) -> list[dict[str, Any]]:
    """Build compact entity profiles for LLM review prompts."""
    return [
        build_entity_profile(entities_by_node_id[nid], context_properties=context_properties, context_mode=context_mode)
        for nid in node_ids if nid in entities_by_node_id
    ]


def build_entity_profile(
    entity: Any, *, context_properties: dict[str, list[str]] | list[str] | None = None, context_mode: str = "safe_defaults",
) -> dict[str, Any]:
    """Build a single structured entity profile dictionary."""
    properties = dict(getattr(entity, "properties", {}) or {})
    label = getattr(entity, "domain_label", "__Entity__")
    raw_profile = {
        "label": label,
        "name": _clean_value(properties.get("name") or getattr(entity, "resolve_value", "")),
        "title": _clean_value(properties.get("title")),
        "description": _clean_value(properties.get("description")),
        "canonical_key": _clean_value(properties.get("canonical_key")),
        "human_readable_id": _clean_value(properties.get("human_readable_id")),
        "aliases": _clean_value(properties.get("aliases")),
    }
    profile = {k: v for k, v in raw_profile.items() if v not in (None, "", [])}
    if selected := _select_context_properties(properties, label=label, context_properties=context_properties, context_mode=context_mode):
        profile["properties"] = selected
    return profile


def conflict_for_group(group: Sequence[Any], conflict_properties: dict[str, list[str]] | list[str] | None) -> list[dict[str, Any]]:
    """Return non-empty property conflicts across pairs in group."""
    if not conflict_properties or len(group) < 2:
        return []
    conflicts: list[dict[str, Any]] = []
    for index, left in enumerate(group):
        for right in group[index + 1 :]:
            props = list(dict.fromkeys(
                _configured_properties(getattr(left, "domain_label", "__Entity__"), conflict_properties)
                + _configured_properties(getattr(right, "domain_label", "__Entity__"), conflict_properties)
            ))
            for prop in props:
                lv = _first_value((getattr(left, "properties", {}) or {}).get(prop))
                rv = _first_value((getattr(right, "properties", {}) or {}).get(prop))
                if not _is_empty(lv) and not _is_empty(rv) and _normalize_conflict_value(lv) != _normalize_conflict_value(rv):
                    conflicts.append({
                        "property": prop,
                        "values": [_clean_value(lv), _clean_value(rv)],
                        "names": [getattr(left, "resolve_value", ""), getattr(right, "resolve_value", "")],
                    })
    return conflicts


def blocked_review_group(group: Sequence[Any], conflicts: list[dict[str, Any]]) -> dict:
    """Create a blocked review record for conflicting entity properties."""
    return {
        "domain_label": getattr(group[0], "domain_label", "__Entity__") if group else "__Entity__",
        "names": [getattr(e, "resolve_value", "") for e in group],
        "node_ids": [getattr(e, "node_id", None) for e in group],
        "reason": "property_conflict",
        "conflicts": conflicts,
        "scores": {"fuzzy": None, "embedding": None, "llm": None},
        "decision": "blocked",
        "llm_review": {
            "same_entity": False, "confidence": 1.0,
            "reason": "Configured conflict properties differ.", "merge_allowed": False,
        },
    }


def _select_context_properties(
    properties: dict[str, Any], *, label: str, context_properties: dict[str, list[str]] | list[str] | None, context_mode: str,
) -> dict[str, Any]:
    if context_mode not in ("safe_defaults", "all", "config_only"):
        raise ValueError(f"Unknown entity resolution context mode: {context_mode}")
    configured = _configured_properties(label, context_properties)
    if configured:
        names = configured
    elif context_mode == "config_only":
        names = []
    else:
        names = [k for k in properties if k not in INTERNAL_CONTEXT_FIELDS and k not in STANDARD_CONTEXT_FIELDS]
    selected = {}
    for name in names:
        if (name in INTERNAL_CONTEXT_FIELDS and context_mode != "all") or name not in properties:
            continue
        if (value := _clean_value(properties.get(name))) not in (None, "", [], {}):
            selected[name] = value
    return selected


def _configured_properties(label: str, config: dict[str, list[str]] | list[str] | None) -> list[str]:
    if isinstance(config, list):
        return [str(item) for item in config]
    if isinstance(config, dict):
        values = [str(item) for key in ("*", "__default__", label) if isinstance(raw := config.get(key), list) for item in raw]
        return list(dict.fromkeys(values))
    return []


def _clean_value(value: Any) -> Any:
    if isinstance(value, str):
        return value[:CONTEXT_VALUE_LIMIT]
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _clean_value(v) for k, v in list(value.items())[:CONTEXT_SEQUENCE_LIMIT] if str(k) not in INTERNAL_CONTEXT_FIELDS}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_clean_value(item) for item in list(value)[:CONTEXT_SEQUENCE_LIMIT]]
    return str(value)[:CONTEXT_VALUE_LIMIT]


def _first_value(value: Any) -> Any:
    return (value[0] if value else None) if isinstance(value, list) else value


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _normalize_conflict_value(value: Any) -> str:
    return " ".join(value.casefold().split()) if isinstance(value, str) else str(value).casefold()
