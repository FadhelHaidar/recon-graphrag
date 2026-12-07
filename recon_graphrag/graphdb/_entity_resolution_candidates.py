"""Candidate indexing and name normalization helpers for entity resolution."""

from __future__ import annotations

import heapq
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

_ORG_SUFFIXES = [
    "corp",
    "corporation",
    "inc",
    "incorporated",
    "ltd",
    "limited",
    "llc",
    "co",
    "company",
    "plc",
    "llp",
    "lp",
    "holdings",
    "group",
]

_ORG_SUFFIX_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in _ORG_SUFFIXES) + r")\.?\b",
    re.IGNORECASE,
)

_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
_TOKEN_SPLIT_PATTERN = re.compile(r"[\s\-_/.,]+")
_RESCUE_MIN_FUZZY_SCORE = 60.0
_RESCUE_MAX_PER_ENTITY = 3


def _normalize_name(value: str) -> str:
    """Normalize an entity name for deterministic matching."""
    if not value:
        return ""
    value = unicodedata.normalize("NFC", value)
    value = value.casefold()
    value = _ORG_SUFFIX_PATTERN.sub("", value)
    value = _PUNCTUATION_PATTERN.sub("", value)
    value = " ".join(value.split())
    # Remove spaces so "Open AI" and "OpenAI" both become "openai"
    value = value.replace(" ", "")
    return value.strip()


def _first_property_value(value):
    if isinstance(value, list):
        return value[0] if value else None
    return value


@dataclass
class _EntityRecord:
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
    cleaned = _PUNCTUATION_PATTERN.sub(
        " ", unicodedata.normalize("NFC", value).casefold()
    )
    return [tok for tok in _TOKEN_SPLIT_PATTERN.split(cleaned) if tok]


def _multiword_acronym(value: str) -> str | None:
    words = _acronym_tokens(value)
    if len(words) < 2:
        return None
    return "".join(w[0] for w in words)


def _is_multiword_acronym_pair(raw1: str, raw2: str, is_acronym_match) -> bool:
    acr1 = _multiword_acronym(raw1)
    acr2 = _multiword_acronym(raw2)
    if acr1 is None and acr2 is None:
        return False
    return bool(is_acronym_match(raw1, raw2))


class _FuzzyCandidateIndex:
    """Gate-compatible fuzzy candidate blocks for one resolution pass.

    ``_normalize_name`` strips spaces, so every normalized value is a single
    token and the acronym gate can only admit another record that shares the
    leading character (or whose value is empty, which skips the gate). Blocking
    by graph/domain/leading character then length lets an anchor inspect its
    gate-compatible block instead of the whole singleton pool. Multi-word
    acronyms are indexed separately on pre-space-stripped tokens.

    Gates, pool order, used/self exclusion, and the candidate cap match a full
    scan exactly. If normalization ever stops producing single tokens the index
    falls back to the original full scan.
    """

    def __init__(self, pool: list[_EntityRecord]) -> None:
        self._pool = pool
        self._single_token = all(" " not in r.normalized_value for r in pool)
        # Candidate records inspected per pass; read by the scaling checks and
        # the F9 benchmark, never by production control flow.
        self.inspections = 0
        # (graph_name, domain_label, leading_char) -> length -> [(pool_order, record)]
        self._blocks: dict[tuple[str, str, str], dict[int, list[tuple[int, _EntityRecord]]]] = {}
        self._leading: dict[tuple[str, str], list[str]] = {}
        self._by_acronym: dict[tuple[str, str, str], list[tuple[int, _EntityRecord]]] = {}
        self._by_flat: dict[tuple[str, str, str], list[tuple[int, _EntityRecord]]] = {}
        if not self._single_token:
            return
        for position, record in enumerate(pool):
            scope = (record.graph_name, record.domain_label)
            value = record.normalized_value
            leading = value[0] if value else ""
            self._blocks.setdefault((*scope, leading), {}).setdefault(len(value), []).append(
                (position, record)
            )
            leading_chars = self._leading.setdefault(scope, [])
            if leading not in leading_chars:
                leading_chars.append(leading)
            acronym = _multiword_acronym(record.resolve_value)
            if acronym and len(acronym) >= 2:
                self._by_acronym.setdefault((*scope, acronym), []).append((position, record))
            flat_tokens = "".join(_acronym_tokens(record.resolve_value))
            if flat_tokens and len(flat_tokens) >= 2:
                self._by_flat.setdefault((*scope, flat_tokens), []).append((position, record))

    def candidates(
        self,
        entity: _EntityRecord,
        max_candidates: int,
        used: set,
        is_acronym_match,
    ) -> list[_EntityRecord]:
        if not self._single_token:
            return _scan_candidates(entity, self._pool, max_candidates, used, is_acronym_match)

        scope = (entity.graph_name, entity.domain_label)
        leading_chars = self._leading.get(scope)
        if not leading_chars:
            return []

        len1 = len(entity.normalized_value)
        # An empty value skips the leading-character gate, so it is reachable
        # from every anchor; conversely an empty anchor skips it entirely.
        keys = [entity.normalized_value[0], ""] if entity.normalized_value else leading_chars

        found: list[tuple[int, _EntityRecord]] = []
        for key in keys:
            for length, records in self._blocks.get((*scope, key), {}).items():
                if abs(len1 - length) > max(3, int(min(len1, length) * 0.4)):
                    continue
                self.inspections += len(records)
                found.extend(records)

        if self._by_acronym or self._by_flat:
            seen_positions = {pos for pos, _ in found}
            acronym = _multiword_acronym(entity.resolve_value)
            if acronym and len(acronym) >= 2:
                for pos, rec in self._by_flat.get((*scope, acronym), ()):
                    if pos not in seen_positions and _is_multiword_acronym_pair(
                        entity.resolve_value, rec.resolve_value, is_acronym_match
                    ):
                        seen_positions.add(pos)
                        found.append((pos, rec))
            flat_tokens = "".join(_acronym_tokens(entity.resolve_value))
            if flat_tokens and len(flat_tokens) >= 2:
                for pos, rec in self._by_acronym.get((*scope, flat_tokens), ()):
                    if pos not in seen_positions and _is_multiword_acronym_pair(
                        entity.resolve_value, rec.resolve_value, is_acronym_match
                    ):
                        seen_positions.add(pos)
                        found.append((pos, rec))

        selected = heapq.nsmallest(
            max_candidates,
            (
                (position, record)
                for position, record in found
                if record.node_id != entity.node_id and record.node_id not in used
            ),
            key=lambda item: item[0],
        )
        return [record for _, record in selected]


def _scan_candidates(
    entity: _EntityRecord,
    pool: list[_EntityRecord],
    max_candidates: int,
    used: set,
    is_acronym_match,
) -> list[_EntityRecord]:
    """Reference implementation: one linear pool scan per anchor."""
    candidates = []
    for other in pool:
        if other.node_id == entity.node_id or other.node_id in used:
            continue
        if other.graph_name != entity.graph_name:
            continue
        if other.domain_label != entity.domain_label:
            continue
        if _is_multiword_acronym_pair(
            entity.resolve_value, other.resolve_value, is_acronym_match
        ):
            candidates.append(other)
            continue
        len1 = len(entity.normalized_value)
        len2 = len(other.normalized_value)
        if abs(len1 - len2) > max(3, int(min(len1, len2) * 0.4)):
            continue
        tok1 = entity.normalized_value.split()[:1]
        tok2 = other.normalized_value.split()[:1]
        if tok1 and tok2 and tok1[0] != tok2[0] and not is_acronym_match(
            entity.normalized_value, other.normalized_value
        ):
            continue
        candidates.append(other)
    return candidates[:max_candidates]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _build_llm_review_prompt(
    review_group: dict,
    aliases: dict | None,
    llm_guidance: str | None,
) -> str:
    payload = {
        "task": "entity_deduplication_review",
        "instruction": (
            "Decide whether the candidate entity profiles refer to the same "
            "real-world entity in this graph context. Compare names, labels, "
            "descriptions, aliases, and supplied properties. Be conservative. "
            "Return only a "
            "JSON object and do not include markdown."
        ),
        "candidate": review_group,
        "user_aliases": aliases or {},
        "llm_guidance": llm_guidance or "",
        "expected_json": {
            "same_entity": "boolean",
            "confidence": "number from 0.0 to 1.0",
            "reason": "short explanation",
            "merge_allowed": "boolean",
        },
    }
    return json.dumps(payload, ensure_ascii=True, indent=2)


def _parse_llm_json(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(content[start : end + 1])
        raise
