"""Pure JSON validation, report alias, reference, and trace helpers for DRIFT search."""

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
from recon_graphrag.retrieval._drift_prompts import PRIMER_REPORT_KEY_INSTRUCTION
from recon_graphrag.retrieval.drift_types import DriftQueryState

_PrimerReportKeys = dict[tuple[str, int | None], str]


def decode_drift_json(content: str) -> dict:
    """Parse a JSON object from a DRIFT LLM response, stripping optional code fences."""
    content = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
    if fenced:
        content = fenced.group(1).strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        data = extract_json_object(content)
    if not isinstance(data, dict) or not data:
        raise ValueError("response is not a non-empty JSON object")
    return data


def validate_drift_json(
    data: dict, phase: str, *, log: logging.Logger | None = None
) -> dict:
    """Validate and normalize a decoded DRIFT JSON response."""
    answer = data.get("answer")
    score = data.get("score")
    follow_ups = data.get("follow_ups")
    if not isinstance(answer, str):
        raise ValueError("answer must be a string")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("score must be numeric")
    if not 0 <= float(score) <= 100:
        raise ValueError("score must be between 0 and 100")
    if not isinstance(follow_ups, list) or not all(
        isinstance(question, str) and question.strip() for question in follow_ups
    ):
        raise ValueError("follow_ups must be a list of non-empty strings")
    references = data.get("references", [])
    if not isinstance(references, list):
        raise ValueError("references must be a list")
    usable_references = filter_typed_references(references)
    if len(usable_references) != len(references) and log is not None:
        # Models cite descriptions or unresolvable types (community, document).
        # Dropping those keeps an otherwise valid answer instead of discarding it.
        log.warning(
            "drift %s response dropped %d of %d unusable reference(s)",
            phase,
            len(references) - len(usable_references),
            len(references),
        )
    report_ids = data.get("report_ids", [])
    if phase == "primer" and (
        not isinstance(report_ids, list)
        or not all(isinstance(report_id, str) for report_id in report_ids)
    ):
        raise ValueError("report_ids must be a list of strings")
    data["score"] = float(score)
    data["follow_ups"] = [question.strip() for question in follow_ups]
    data["references"] = usable_references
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
    return [
        report for report in reports if keys[primer_report_identity(report)] in selected
    ]


def primer_report_aliases(
    report_keys: _PrimerReportKeys,
    reports: list[dict] | None = None,
) -> dict[str, tuple[str, int | None]]:
    identities = (
        [primer_report_identity(report) for report in reports]
        if reports is not None
        else list(report_keys)
    )
    aliases: dict[str, tuple[str, int | None]] = {}
    for identity in identities:
        key = report_keys[identity]
        real_id, level = identity
        if key != real_id:
            aliases[key] = (real_id, level)
    return aliases


def replace_primer_report_aliases(
    text: str, aliases: dict[str, tuple[str, int | None]]
) -> str:
    if not text or not aliases:
        return text
    alternatives = "|".join(
        re.escape(key) for key in sorted(aliases, key=len, reverse=True)
    )
    # Keep identifier punctuation inside the matched token so an alias is
    # never replaced inside a longer real ID or unrelated word.
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_:\-])(?:{alternatives})(?![A-Za-z0-9_:\-])"
    )

    def replace(match: re.Match[str]) -> str:
        real_id, level = aliases[match.group(0)]
        return f"{real_id} (level {level})"

    return pattern.sub(replace, text)


def normalize_primer_report_text(
    data: dict, report_keys: _PrimerReportKeys | None
) -> None:
    aliases = primer_report_aliases(report_keys) if report_keys is not None else {}
    if not aliases:
        return
    data["answer"] = replace_primer_report_aliases(data.get("answer", ""), aliases)
    data["follow_ups"] = [
        replace_primer_report_aliases(question, aliases)
        for question in data.get("follow_ups", [])
    ]


def format_primer_reports(
    reports: list[dict], report_keys: _PrimerReportKeys | None = None
) -> str:
    parts = []
    for report in reports:
        rid = (
            report.get("id", "?")
            if report_keys is None
            else report_keys[primer_report_identity(report)]
        )
        level = report.get("level", "?")
        report_text = report.get("report_text", "")
        parts.append(f"Report {rid} (level {level}):\n{report_text}")
    if report_keys is not None and primer_report_aliases(report_keys, reports):
        parts.append(PRIMER_REPORT_KEY_INSTRUCTION)
    return "\n\n".join(parts) if parts else "No community reports available."


def format_history(history: str) -> str:
    if not history:
        return ""
    return f"\n## Conversation History\n{history}\n"


def extract_report_refs_from_state(
    state: DriftQueryState, selected_reports: list[dict] | None = None
) -> list[dict]:
    """Extract references from primer reports via JSON or [refs: ...] text."""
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
        available_ids = {
            str(report.get("id")) for report in state.primer_reports if report.get("id")
        }
        selected_ids = (set(primer.report_ids) & available_ids) if primer else set()
        reports = [
            report
            for report in state.primer_reports
            if str(report.get("id")) in (selected_ids or available_ids)
        ]
        _add_refs(primer.references if primer else [])

    for report in reports:
        report_json = report.get("report_json", "")
        json_refs: list[dict] = []
        if report_json:
            try:
                json_refs = extract_report_json_refs(report_json)
                _add_refs(json_refs)
            except Exception as error:
                state.failures.append(
                    f"report reference JSON failed for {report.get('id')}: {error}"
                )
        if not json_refs:
            report_text = report.get("report_text", "")
            if report_text:
                with contextlib.suppress(Exception):
                    _add_refs(extract_report_text_refs(report_text))

    return refs


def build_trace(state: DriftQueryState) -> dict:
    return {
        "primer_report_ids": [r.get("id") for r in state.primer_reports],
        "generated_questions": [
            a.query for a in state.actions if a.parent_id == "primer"
        ],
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
