"""Propose a GraphSchema from sample text using an LLM."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Iterable, get_args

from recon_graphrag.extraction.parser import _extract_json
from recon_graphrag.extraction.schema import GraphSchema, PropertyDataType, build_schema, schema_to_dict
from recon_graphrag.llm.base import BaseLLM
from recon_graphrag.observability import token_stage
from recon_graphrag.utils.tokens import TiktokenTokenCounter, TokenCounter

logger = logging.getLogger(__name__)
_ALLOWED_PROPERTY_TYPES = set(get_args(PropertyDataType))
_RETRY_SUFFIX = "\n\nYour previous response was not valid JSON. Return only the JSON object, with no markdown or commentary."

_SCHEMA_RULES_AND_FORMAT = """Rules:
1. Node labels use PascalCase (e.g. "Person"). Relationship labels use UPPER_SNAKE_CASE (e.g. "WORKS_AT").
2. No duplicate labels.
3. Every pattern is [source_node_label, relationship_label, target_node_label] and uses defined labels only.
4. Do not include "name" or "description" node properties; they are added automatically.
5. Property types must be one of: STRING, INTEGER, FLOAT, BOOLEAN, DATE, DATETIME, LIST.
6. Prefer a small, general schema over many overly specific types.
7. Return valid JSON only. Do not include markdown.

JSON format:
{
  "node_types": [{"label": "Company", "description": "A business organization", "properties": [{"name": "founded", "type": "DATE"}]}],
  "relationship_types": [{"label": "ACQUIRED", "description": "A company acquired another company"}],
  "patterns": [["Company", "ACQUIRED", "Company"]]
}"""


def analyze_schema(
    llm: BaseLLM, texts: str | Iterable[str], *, hint: str = "",
    max_sample_tokens: int = 2000, max_batches: int = 10, token_counter: TokenCounter | None = None,
) -> GraphSchema:
    """Propose a validated GraphSchema from sample text with sequential LLM calls."""
    batches = _make_batches(texts, max_sample_tokens, max_batches, token_counter)
    partials = [_invoke_and_parse(llm, _build_analysis_prompt(b, hint)) for b in batches]
    return partials[0] if len(partials) == 1 else _invoke_and_parse(llm, _build_merge_prompt(partials, hint))


async def aanalyze_schema(
    llm: BaseLLM, texts: str | Iterable[str], *, hint: str = "",
    max_sample_tokens: int = 2000, max_batches: int = 10, token_counter: TokenCounter | None = None,
) -> GraphSchema:
    """Propose a validated GraphSchema from sample text with concurrent LLM calls."""
    batches = _make_batches(texts, max_sample_tokens, max_batches, token_counter)
    partials = list(await asyncio.gather(*(_ainvoke_and_parse(llm, _build_analysis_prompt(b, hint)) for b in batches)))
    return partials[0] if len(partials) == 1 else await _ainvoke_and_parse(llm, _build_merge_prompt(partials, hint))


def _make_batches(texts: str | Iterable[str], max_sample_tokens: int, max_batches: int, token_counter: TokenCounter | None = None) -> list[str]:
    counter = token_counter or TiktokenTokenCounter()
    items = [texts] if isinstance(texts, str) else list(texts)
    batches: list[str] = []
    current, current_tokens = "", 0
    for text in items:
        text_tokens = counter.count(text)
        if current and current_tokens + text_tokens <= max_sample_tokens:
            current = f"{current}\n\n{text}"
            current_tokens += text_tokens
            continue
        if current:
            batches.append(current)
        current = counter.truncate(text, max_sample_tokens)
        current_tokens = counter.count(current)
    if current:
        batches.append(current)
    if len(batches) > max_batches:
        logger.warning("schema analysis: input packs into %s batches; analyzing only the first %s (raise max_batches to cover more)", len(batches), max_batches)
        batches = batches[:max_batches]
    if len(batches) > 1:
        logger.info("schema analysis: %s analysis calls + 1 merge call", len(batches))
    return batches


def _build_analysis_prompt(sample: str, hint: str) -> str:
    hint_block = f"\nDomain context from the user:\n{hint}\n" if hint else ""
    return (
        "You are a knowledge-graph schema designer. Analyze the sample text and propose a graph schema "
        f"for extracting entities and relationships from documents like it.\n\n"
        f"{_SCHEMA_RULES_AND_FORMAT}\n{hint_block}\nSample text:\n{sample}"
    ).strip()


def _build_merge_prompt(schemas: list[GraphSchema], hint: str) -> str:
    proposals = "\n\n".join(f"Proposal {i + 1}:\n{json.dumps(schema_to_dict(s), indent=2)}" for i, s in enumerate(schemas))
    hint_block = f"\nDomain context from the user:\n{hint}\n" if hint else ""
    return (
        "You are a knowledge-graph schema designer. Merge these schema proposals from different corpus samples into a single schema.\n\n"
        'Merging guidance:\n- Unify labels that mean the same thing (e.g. "Actor" and "Person") and rewrite patterns.\n'
        "- Keep every distinct entity and relationship type found in any proposal.\n\n"
        f"{_SCHEMA_RULES_AND_FORMAT}\n{hint_block}\nSchema proposals:\n{proposals}"
    ).strip()


def _invoke_and_parse(llm: BaseLLM, prompt: str) -> GraphSchema:
    with token_stage("construction.schema_analysis"):
        response = llm.invoke(prompt)
    try:
        return _parse_schema(response.content)
    except json.JSONDecodeError:
        with token_stage("construction.schema_analysis"):
            response = llm.invoke(prompt + _RETRY_SUFFIX)
        try:
            return _parse_schema(response.content)
        except json.JSONDecodeError as err:
            raise ValueError(f"Schema analysis returned invalid JSON: {response.content[:500]}") from err


async def _ainvoke_and_parse(llm: BaseLLM, prompt: str) -> GraphSchema:
    with token_stage("construction.schema_analysis"):
        response = await llm.ainvoke(prompt)
    try:
        return _parse_schema(response.content)
    except json.JSONDecodeError:
        with token_stage("construction.schema_analysis"):
            response = await llm.ainvoke(prompt + _RETRY_SUFFIX)
        try:
            return _parse_schema(response.content)
        except json.JSONDecodeError as err:
            raise ValueError(f"Schema analysis returned invalid JSON: {response.content[:500]}") from err


def _parse_schema(content: str) -> GraphSchema:
    payload = _extract_json(content)
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise json.JSONDecodeError("expected a JSON object", payload, 0)
    node_types = _dedupe_by_label(data.get("node_types") or [])
    rel_types = _dedupe_by_label(data.get("relationship_types") or [])
    for item in node_types + rel_types:
        for prop in item.get("properties") or []:
            if isinstance(prop, dict):
                ptype = str(prop.get("type", "STRING")).upper()
                prop["type"] = ptype if ptype in _ALLOWED_PROPERTY_TYPES else "STRING"
    node_labels, rel_labels = {nt["label"] for nt in node_types}, {rt["label"] for rt in rel_types}
    patterns = [
        (p[0], p[1], p[2]) for p in (data.get("patterns") or [])
        if isinstance(p, (list, tuple)) and len(p) == 3 and p[0] in node_labels and p[1] in rel_labels and p[2] in node_labels
    ]
    return build_schema(node_types, rel_types, patterns)


def _dedupe_by_label(items: list) -> list[dict]:
    seen: set[str] = set()
    result = []
    for item in items:
        if isinstance(item, dict) and (label := item.get("label")) and label not in seen:
            seen.add(label)
            result.append(item)
    return result
