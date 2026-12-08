"""Candidate indexing, name normalization, and review prompt helpers."""

from __future__ import annotations

import heapq
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

_ORG_SUFFIXES = [
    "corp", "corporation", "inc", "incorporated", "ltd", "limited",
    "llc", "co", "company", "plc", "llp", "lp", "holdings", "group",
]
_ORG_SUFFIX_PATTERN = re.compile(r"\b(" + "|".join(re.escape(s) for s in _ORG_SUFFIXES) + r")\.?\b", re.IGNORECASE)
_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
_TOKEN_SPLIT_PATTERN = re.compile(r"[\s\-_/.,]+")
_RESCUE_MIN_FUZZY_SCORE = 60.0
_RESCUE_MAX_PER_ENTITY = 3


def _normalize_name(value: str) -> str:
    """Normalize an entity name for deterministic matching."""
    if not value:
        return ""
    value = _PUNCTUATION_PATTERN.sub("", _ORG_SUFFIX_PATTERN.sub("", unicodedata.normalize("NFC", value).casefold()))
    return "".join(value.split()).strip()


def _first_property_value(value: Any) -> Any:
    return (value[0] if value else None) if isinstance(value, list) else value


@dataclass
class _EntityRecord:
    """Normalized entity snapshot loaded for one resolution pass."""

    node_id: Any
    entity_id: str
    graph_name: str
    domain_label: str
    resolve_value: str
    normalized_value: str
    properties: dict = field(default_factory=dict)


def _acronym_tokens(value: str) -> list[str]:
    if not value:
        return []
    cleaned = _PUNCTUATION_PATTERN.sub(" ", unicodedata.normalize("NFC", value).casefold())
    return [tok for tok in _TOKEN_SPLIT_PATTERN.split(cleaned) if tok]


def _multiword_acronym(value: str) -> str | None:
    words = _acronym_tokens(value)
    return "".join(w[0] for w in words) if len(words) >= 2 else None


def _is_multiword_acronym_pair(raw1: str, raw2: str, is_acronym_match) -> bool:
    if _multiword_acronym(raw1) is None and _multiword_acronym(raw2) is None:
        return False
    return bool(is_acronym_match(raw1, raw2))


class _FuzzyCandidateIndex:
    """Gate-compatible fuzzy candidate index scoped by graph, domain, leading char, and length."""

    def __init__(self, pool: list[_EntityRecord]) -> None:
        self._pool = pool
        self._single_token = all(" " not in r.normalized_value for r in pool)
        self.inspections = 0
        self._blocks: dict[tuple[str, str, str], dict[int, list[tuple[int, _EntityRecord]]]] = {}
        self._leading: dict[tuple[str, str], list[str]] = {}
        self._by_acronym: dict[tuple[str, str, str], list[tuple[int, _EntityRecord]]] = {}
        self._by_flat: dict[tuple[str, str, str], list[tuple[int, _EntityRecord]]] = {}
        if not self._single_token:
            return
        for pos, rec in enumerate(pool):
            scope = (rec.graph_name, rec.domain_label)
            val = rec.normalized_value
            lead = val[0] if val else ""
            self._blocks.setdefault((*scope, lead), {}).setdefault(len(val), []).append((pos, rec))
            leads = self._leading.setdefault(scope, [])
            if lead not in leads:
                leads.append(lead)
            if (acr := _multiword_acronym(rec.resolve_value)) and len(acr) >= 2:
                self._by_acronym.setdefault((*scope, acr), []).append((pos, rec))
            if (flat := "".join(_acronym_tokens(rec.resolve_value))) and len(flat) >= 2:
                self._by_flat.setdefault((*scope, flat), []).append((pos, rec))

    def candidates(self, entity: _EntityRecord, max_candidates: int, used: set, is_acronym_match) -> list[_EntityRecord]:
        if not self._single_token:
            return _scan_candidates(entity, self._pool, max_candidates, used, is_acronym_match)
        scope = (entity.graph_name, entity.domain_label)
        if not (leading_chars := self._leading.get(scope)):
            return []
        len1 = len(entity.normalized_value)
        keys = [entity.normalized_value[0], ""] if entity.normalized_value else leading_chars
        found: list[tuple[int, _EntityRecord]] = []
        for key in keys:
            for length, records in self._blocks.get((*scope, key), {}).items():
                if abs(len1 - length) <= max(3, int(min(len1, length) * 0.4)):
                    self.inspections += len(records)
                    found.extend(records)

        if self._by_acronym or self._by_flat:
            seen_pos = {pos for pos, _ in found}
            for lookup, raw_key in (
                (self._by_flat, _multiword_acronym(entity.resolve_value)),
                (self._by_acronym, "".join(_acronym_tokens(entity.resolve_value))),
            ):
                if raw_key and len(raw_key) >= 2:
                    for pos, rec in lookup.get((*scope, raw_key), ()):
                        if pos not in seen_pos and _is_multiword_acronym_pair(entity.resolve_value, rec.resolve_value, is_acronym_match):
                            seen_pos.add(pos)
                            found.append((pos, rec))

        selected = heapq.nsmallest(
            max_candidates,
            ((pos, rec) for pos, rec in found if rec.node_id != entity.node_id and rec.node_id not in used),
            key=lambda item: item[0],
        )
        return [rec for _, rec in selected]


def _scan_candidates(entity: _EntityRecord, pool: list[_EntityRecord], max_candidates: int, used: set, is_acronym_match) -> list[_EntityRecord]:
    candidates = []
    for other in pool:
        if other.node_id == entity.node_id or other.node_id in used or other.graph_name != entity.graph_name or other.domain_label != entity.domain_label:
            continue
        if _is_multiword_acronym_pair(entity.resolve_value, other.resolve_value, is_acronym_match):
            candidates.append(other)
            continue
        l1, l2 = len(entity.normalized_value), len(other.normalized_value)
        if abs(l1 - l2) > max(3, int(min(l1, l2) * 0.4)):
            continue
        t1, t2 = entity.normalized_value.split()[:1], other.normalized_value.split()[:1]
        if t1 and t2 and t1[0] != t2[0] and not is_acronym_match(entity.normalized_value, other.normalized_value):
            continue
        candidates.append(other)
    return candidates[:max_candidates]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return (sum(x * y for x, y in zip(a, b)) / (na * nb)) if (na and nb) else 0.0


def _build_llm_review_prompt(review_group: dict, aliases: dict | None, llm_guidance: str | None) -> str:
    payload = {
        "task": "entity_deduplication_review",
        "instruction": (
            "Decide whether the candidate entity profiles refer to the same real-world entity in this graph context. "
            "Compare names, labels, descriptions, aliases, and supplied properties. Be conservative. "
            "Return only a JSON object and do not include markdown."
        ),
        "candidate": review_group,
        "user_aliases": aliases or {},
        "llm_guidance": llm_guidance or "",
        "expected_json": {
            "same_entity": "boolean", "confidence": "number from 0.0 to 1.0",
            "reason": "short explanation", "merge_allowed": "boolean",
        },
    }
    return json.dumps(payload, ensure_ascii=True, indent=2)


def _parse_llm_json(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", content))
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end > start:
            return json.loads(content[start : end + 1])
        raise
