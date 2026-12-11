"""Prompts, JSON validation, report alias mapping, and trace helpers for DRIFT search."""

from __future__ import annotations

import contextlib
import json
import logging
import re
from collections import Counter

from recon_graphrag.retrieval._common import (
    ALLOWED_REFERENCE_TYPES,
    extract_json_object,
    extract_report_json_refs,
    extract_report_text_refs,
    filter_typed_references,
)
from recon_graphrag.retrieval.drift_types import DriftQueryState

PRIMER_PROMPT = """\
You are answering a question using community reports from a knowledge graph.

## Question
{query}
{conversation_history}
## Community Reports
{report_context}

## Instructions
1. Answer the question using ONLY information from the reports above.
2. Rate your confidence from 0 to 100.
3. Generate up to 3 follow-up questions that would help refine the answer.
4. Cite report IDs you used.
5. For each reference, `target_type` must be one of entity, claim, relationship,
   and `target_id` must be an id copied exactly from the reports above. Omit any
   reference you cannot match to an id.
6. Return valid JSON only.

JSON format:
{{
  "answer": "Your initial answer...",
  "score": 75,
  "follow_ups": ["follow-up question 1", "follow-up question 2"],
  "report_ids": ["report:0:0"],
  "references": [
    {{"target_id": "<id copied from the reports>", "target_type": "entity"}}
  ]
}}

If the reports contain no relevant information, set score to 0 and
answer to "No relevant information found."
"""

PRIMER_REPORT_KEY_INSTRUCTION = """\
Some reports above use temporary keys. Use these keys only in the
`report_ids` JSON field. Do not copy a temporary key into `answer` or
`follow_ups`; refer to the report in prose instead.
"""

ACTION_PROMPT = """\
You are answering a follow-up question using local graph context.

## Original Question
{query}
{conversation_history}
## Follow-up Question
{action_query}

## Local Context
{local_context}

## Instructions
1. Answer the follow-up question using ONLY the local context above.
2. Rate your confidence from 0 to 100.
3. Generate up to 2 additional follow-up questions if the context suggests
   new angles worth exploring.
4. For each reference, `target_type` must be one of entity, claim, relationship,
   and `target_id` must be an id copied exactly from the local context above.
   Omit any reference you cannot match to an id; never cite a description.
5. Return valid JSON only.

JSON format:
{{
  "answer": "Your refined answer...",
  "score": 60,
  "follow_ups": ["new follow-up 1"],
  "references": [
    {{"target_id": "<id copied from the local context>", "target_type": "entity"}}
  ]
}}

If the context doesn't help, set score to 0.
"""


def _drift_response_schema(name: str, *, include_report_ids: bool) -> dict:
    properties = {
        "answer": {"type": "string"},
        "score": {"type": "number"},
        "follow_ups": {"type": "array", "items": {"type": "string"}},
        "references": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string"},
                    "target_type": {"type": "string", "enum": ["entity", "relationship", "claim"]},
                },
                "required": ["target_id", "target_type"],
                "additionalProperties": False,
            },
        },
    }
    required = ["answer", "score", "follow_ups", "references"]
    if include_report_ids:
        properties["report_ids"] = {"type": "array", "items": {"type": "string"}}
        required.append("report_ids")
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


DRIFT_PRIMER_RESPONSE_FORMAT = _drift_response_schema("drift_primer_response", include_report_ids=True)
DRIFT_ACTION_RESPONSE_FORMAT = _drift_response_schema("drift_action_response", include_report_ids=False)

REDUCE_PROMPT = """\
You are synthesizing multiple partial answers into a comprehensive final answer.

## Original Question
{query}
{conversation_history}
## Partial Answers (sorted by confidence)
{action_context}

## Instructions
1. Combine these partial answers into one coherent, comprehensive answer.
2. Remove redundancy and resolve contradictions.
3. Preserve specific details and cite sources where appropriate.
4. If no partial answers contain relevant information, say so.

Final Answer:"""

REPAIR_PROMPT = """\
Your previous response had invalid JSON. Fix it and return valid JSON.

## Errors
{errors}

## Your previous response
{raw_content}

Return ONLY valid JSON. Do not include markdown fences.
"""

HYDE_PROMPT = """\
You are writing a hypothetical community report that answers the following question.
Write the report in the same style as the example report below.

## Question
{query}

## Example Report Style
{template_report}

Write a hypothetical report that answers the question above. Be specific and detailed.
Return only the report text, no JSON formatting.

Hypothetical Report:"""

FALLBACK_ANSWER_PROMPT = """Answer the query using the local graph findings.

Query: {query}

=== Local Findings ===
{context}

Answer:"""

_PrimerReportKeys = dict[tuple[str, int | None], str]


def decode_drift_json(content: str) -> dict:
    """Parse one JSON object from a DRIFT LLM response, stripping optional code fences."""
    cleaned = content.strip()
    if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL):
        cleaned = fenced.group(1).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        data = extract_json_object(cleaned)
    if not isinstance(data, dict) or not data:
        raise ValueError("response is not a non-empty JSON object")
    return data


def validate_drift_json(data: dict, phase: str, *, log: logging.Logger | None = None) -> dict:
    """Validate and normalize a decoded DRIFT primer or action JSON response."""
    answer, score, follow_ups = data.get("answer"), data.get("score"), data.get("follow_ups")
    if not isinstance(answer, str):
        raise ValueError("answer must be a string")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("score must be numeric")
    if not 0 <= float(score) <= 100:
        raise ValueError("score must be between 0 and 100")
    if not isinstance(follow_ups, list) or not all(isinstance(q, str) and q.strip() for q in follow_ups):
        raise ValueError("follow_ups must be a list of non-empty strings")

    references = data.get("references", [])
    if not isinstance(references, list):
        raise ValueError("references must be a list")
    usable_refs = filter_typed_references(references)
    if len(usable_refs) != len(references) and log is not None:
        log.warning(
            "drift %s response dropped %d of %d unusable reference(s)",
            phase, len(references) - len(usable_refs), len(references),
        )

    report_ids = data.get("report_ids", [])
    if phase == "primer" and (
        not isinstance(report_ids, list) or not all(isinstance(rid, str) for rid in report_ids)
    ):
        raise ValueError("report_ids must be a list of strings")

    data["score"] = float(score)
    data["follow_ups"] = [q.strip() for q in follow_ups]
    data["references"] = usable_refs
    data["report_ids"] = report_ids if isinstance(report_ids, list) else []
    return data


def normalize_question(question: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", question.casefold()).split())


def primer_report_identity(report: dict) -> tuple[str, int | None]:
    return str(report.get("id", "?")), report.get("level")


def primer_report_keys(reports: list[dict]) -> _PrimerReportKeys:
    identities = [primer_report_identity(report) for report in reports]
    counts = Counter(rid for rid, _ in identities)
    reserved = set(counts)
    keys: _PrimerReportKeys = {}
    for index, identity in enumerate(identities):
        rid, _ = identity
        key = rid
        if counts[rid] > 1:
            key = f"selected-report:{index}"
            while key in reserved:
                key += ":"
            reserved.add(key)
        keys[identity] = key
    return keys


def resolve_primer_reports(
    reports: list[dict], keys: _PrimerReportKeys, report_ids: list[str]
) -> list[dict]:
    if not report_ids:
        return reports
    selected = set(report_ids)
    return [report for report in reports if keys[primer_report_identity(report)] in selected]


def primer_report_aliases(
    report_keys: _PrimerReportKeys, reports: list[dict] | None = None
) -> dict[str, tuple[str, int | None]]:
    identities = (
        [primer_report_identity(report) for report in reports] if reports is not None else list(report_keys)
    )
    aliases: dict[str, tuple[str, int | None]] = {}
    for identity in identities:
        key = report_keys[identity]
        real_id, level = identity
        if key != real_id:
            aliases[key] = (real_id, level)
    return aliases


def replace_primer_report_aliases(text: str, aliases: dict[str, tuple[str, int | None]]) -> str:
    if not text or not aliases:
        return text
    alternatives = "|".join(re.escape(key) for key in sorted(aliases, key=len, reverse=True))
    pattern = re.compile(rf"(?<![A-Za-z0-9_:\-])(?:{alternatives})(?![A-Za-z0-9_:\-])")

    def replace(match: re.Match[str]) -> str:
        real_id, level = aliases[match.group(0)]
        return f"{real_id} (level {level})"

    return pattern.sub(replace, text)


def normalize_primer_report_text(data: dict, report_keys: _PrimerReportKeys | None) -> None:
    aliases = primer_report_aliases(report_keys) if report_keys is not None else {}
    if not aliases:
        return
    data["answer"] = replace_primer_report_aliases(data.get("answer", ""), aliases)
    data["follow_ups"] = [replace_primer_report_aliases(q, aliases) for q in data.get("follow_ups", [])]


def format_primer_reports(reports: list[dict], report_keys: _PrimerReportKeys | None = None) -> str:
    parts = [
        f"Report {report.get('id', '?') if report_keys is None else report_keys[primer_report_identity(report)]} "
        f"(level {report.get('level', '?')}):\n{report.get('report_text', '')}"
        for report in reports
    ]
    if report_keys is not None and primer_report_aliases(report_keys, reports):
        parts.append(PRIMER_REPORT_KEY_INSTRUCTION)
    return "\n\n".join(parts) if parts else "No community reports available."


def format_history(history: str) -> str:
    return f"\n## Conversation History\n{history}\n" if history else ""


def extract_report_refs_from_state(
    state: DriftQueryState, selected_reports: list[dict] | None = None
) -> list[dict]:
    """Extract typed references from primer reports via report JSON or ``[refs: ...]`` text."""
    refs: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _add_refs(candidates: list[dict]) -> None:
        for ref in candidates:
            key = (str(ref.get("target_type", "")), str(ref.get("target_id", "")))
            if key[0] in ALLOWED_REFERENCE_TYPES and key[1] and key not in seen:
                seen.add(key)
                refs.append({"target_type": key[0], "target_id": key[1]})

    reports = selected_reports
    if reports is None:
        primer = next((action for action in state.actions if action.id == "primer"), None)
        available_ids = {str(r.get("id")) for r in state.primer_reports if r.get("id")}
        selected_ids = (set(primer.report_ids) & available_ids) if primer else set()
        reports = [r for r in state.primer_reports if str(r.get("id")) in (selected_ids or available_ids)]
        _add_refs(primer.references if primer else [])

    for report in reports:
        report_json = report.get("report_json", "")
        json_refs: list[dict] = []
        if report_json:
            try:
                json_refs = extract_report_json_refs(report_json)
                _add_refs(json_refs)
            except Exception as error:
                state.failures.append(f"report reference JSON failed for {report.get('id')}: {error}")
        if not json_refs and (report_text := report.get("report_text", "")):
            with contextlib.suppress(Exception):
                _add_refs(extract_report_text_refs(report_text))
    return refs


def build_trace(state: DriftQueryState) -> dict:
    """Serialize DRIFT execution trace for ``SearchResult.metadata['drift_trace']``."""
    return {
        "primer_report_ids": [r.get("id") for r in state.primer_reports],
        "generated_questions": [a.query for a in state.actions if a.parent_id == "primer"],
        "actions": [
            {
                "id": a.id,
                "parent_id": a.parent_id,
                "depth": a.depth,
                "query": a.query,
                "answer": a.answer,
                "score": a.score,
                "status": a.status,
            }
            for a in state.actions
        ],
        "stopping_reason": state.stopping_reason,
        "total_llm_calls": state.total_llm_calls,
        "phase_tokens": dict(state.phase_tokens),
        "phase_ms": dict(state.phase_ms),
        "failures": list(state.failures),
    }
