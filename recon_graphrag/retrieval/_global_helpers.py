"""Data structures, JSON parsing, batching, and point-packing helpers for global search."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from recon_graphrag.retrieval._common import (
    extract_json_object,
    filter_typed_references,
)
from recon_graphrag.retrieval._global_prompts import POINT_OMITTED_NOTICE
from recon_graphrag.utils.tokens import TokenCounter


class _MapPointsError(ValueError):
    """A point-mode map failure carrying a fixed, publishable reason code."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class MapBatch:
    """A prepared batch of reports for the map phase."""

    batch_id: str
    report_ids: list[str]
    text: str
    token_count: int


@dataclass
class PartialAnswer:
    """A scored partial answer from one map batch."""

    batch_id: str
    answer: str
    helpfulness: int
    report_ids: list[str]
    references: list[dict] = field(default_factory=list)
    batch_report_ids: list[str] = field(default_factory=list)
    error: str | None = None
    # Scored-point strategy only: validated points and dropped report IDs.
    points: list[dict] = field(default_factory=list)
    rejected_references: int = 0


@dataclass
class GlobalSearchDiagnostics:
    """Diagnostics for global search."""

    selected_level: int | None = None
    selection_mode: str = "static"
    levels_visited: list[int] = field(default_factory=list)
    selected_report_keys: list[dict] = field(default_factory=list)
    reports_rated: int = 0
    valid_rejections: int = 0
    rating_errors: int = 0
    rating_error_counts: dict[str, int] = field(default_factory=dict)
    fallback_levels_attempted: list[int] = field(default_factory=list)
    random_seed: int | None = None
    reports_available: int = 0
    reports_used: int = 0
    map_batches: int = 0
    map_succeeded: int = 0
    map_failed: int = 0
    map_filtered_zero: int = 0
    reduce_partials_used: int = 0
    source_report_ids_used: int = 0
    source_references_extracted: int = 0
    source_citations_resolved: int = 0
    source_resolution_errors: list[str] = field(default_factory=list)
    elapsed_ms: int = 0


def _parse_rating_json(content: str) -> Any:
    """Parse a rating payload, tolerating markdown fences around the JSON."""
    try:
        return json.loads(content)
    except ValueError:
        # Providers often wrap JSON in ```json fences; retry once unfenced.
        return json.loads(
            re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content, flags=re.MULTILINE)
        )


def _diag_to_dict(diag: GlobalSearchDiagnostics) -> dict:
    """Convert diagnostics to a plain dict for SearchResult.metadata."""
    return {
        "selected_level": diag.selected_level,
        "selection_mode": diag.selection_mode,
        "levels_visited": list(diag.levels_visited),
        "selected_report_keys": list(diag.selected_report_keys),
        "reports_rated": diag.reports_rated,
        "valid_rejections": diag.valid_rejections,
        "rating_errors": diag.rating_errors,
        "rating_error_counts": dict(diag.rating_error_counts),
        "fallback_levels_attempted": list(diag.fallback_levels_attempted),
        "random_seed": diag.random_seed,
        "reports_available": diag.reports_available,
        "reports_used": diag.reports_used,
        "map_batches": diag.map_batches,
        "map_succeeded": diag.map_succeeded,
        "map_failed": diag.map_failed,
        "map_filtered_zero": diag.map_filtered_zero,
        "reduce_partials_used": diag.reduce_partials_used,
        "source_report_ids_used": diag.source_report_ids_used,
        "source_references_extracted": diag.source_references_extracted,
        "source_citations_resolved": diag.source_citations_resolved,
        "source_resolution_errors": list(diag.source_resolution_errors),
        "elapsed_ms": diag.elapsed_ms,
    }


def parse_json_object(content: str) -> dict:
    """Parse the JSON object in a response body, stripping code fences."""
    content = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
    if fenced:
        content = fenced.group(1).strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        data = extract_json_object(content, raise_on_missing=True)
    if not isinstance(data, dict):
        raise ValueError("Map response must be a JSON object")
    return data


def parse_map_response(content: str) -> dict:
    """Parse map response JSON, stripping fences and normalizing scores/refs."""
    data = parse_json_object(content)
    score = data.get("helpfulness", 0)
    if isinstance(score, str):
        try:
            score = float(score)
        except ValueError:
            score = 0
    if not isinstance(score, (int, float)) or score < 0 or score > 100:
        data["helpfulness"] = 0
    else:
        data["helpfulness"] = int(score)
    data["references"] = filter_typed_references(data.get("references", []))
    return data


def parse_point_response(response: Any) -> list[dict]:
    """Parse a scored-point map response strictly under the point schema."""
    finish_reason = getattr(response, "finish_reason", None)
    if finish_reason in ("length", "max_tokens"):
        raise _MapPointsError("truncated")
    if finish_reason in ("refusal", "content_filter"):
        raise _MapPointsError("refused")
    try:
        data = parse_json_object(response.content)
    except ValueError:
        raise _MapPointsError("invalid_schema") from None

    raw_points = data.get("points")
    if not isinstance(raw_points, list):
        raise _MapPointsError("invalid_schema")
    points: list[dict] = []
    for item in raw_points:
        if not isinstance(item, dict):
            raise _MapPointsError("invalid_schema")
        description = item.get("description")
        score = item.get("score")
        report_ids = item.get("report_ids")
        if not isinstance(description, str) or not description.strip():
            raise _MapPointsError("invalid_schema")
        if (
            isinstance(score, bool)
            or not isinstance(score, int)
            or not 0 <= score <= 100
        ):
            raise _MapPointsError("invalid_schema")
        if not isinstance(report_ids, list) or not all(
            isinstance(rid, str) and rid.strip() for rid in report_ids
        ):
            raise _MapPointsError("invalid_schema")
        points.append(
            {
                "description": description.strip(),
                "score": score,
                "report_ids": [rid.strip() for rid in report_ids],
            }
        )
    return points


def build_point_partial(batch: MapBatch, response: Any) -> PartialAnswer:
    """Validate a batch's points and scope their report IDs to the batch."""
    points = parse_point_response(response)
    allowed = set(batch.report_ids)
    rejected = 0
    for point in points:
        claimed = list(dict.fromkeys(point["report_ids"]))
        valid = [rid for rid in claimed if rid in allowed]
        rejected += len(claimed) - len(valid)
        point["report_ids"] = valid

    positive = [p for p in points if p["score"] > 0]
    report_ids: list[str] = []
    for point in positive:
        for rid in point["report_ids"]:
            if rid not in report_ids:
                report_ids.append(rid)

    return PartialAnswer(
        batch_id=batch.batch_id,
        answer="",
        helpfulness=max((p["score"] for p in positive), default=0),
        report_ids=report_ids,
        batch_report_ids=batch.report_ids,
        points=points,
        rejected_references=rejected,
    )


def create_map_batches(
    *,
    query: str,
    reports: list[dict],
    map_prompt: str,
    map_budget_tokens: int,
    counter: TokenCounter,
    max_batches: int | None = None,
    max_tokens: int | None = None,
) -> list[MapBatch]:
    """Pack reports into token-budgeted batches."""
    prompt_overhead = counter.count(map_prompt.format(query=query, batch_text=""))
    available = map_budget_tokens - prompt_overhead
    if available <= 0:
        raise ValueError("map_budget_tokens is too small for the map prompt")

    batches: list[MapBatch] = []
    current_texts: list[str] = []
    current_ids: list[str] = []
    current_tokens = 0
    total_tokens = 0

    def append_batch() -> bool:
        nonlocal total_tokens
        text = "\n\n".join(current_texts)
        prompt_tokens = counter.count(map_prompt.format(query=query, batch_text=text))
        if max_tokens is not None and total_tokens + prompt_tokens > max_tokens:
            return False
        batches.append(
            MapBatch(
                batch_id=str(len(batches)),
                report_ids=list(current_ids),
                text=text,
                token_count=current_tokens,
            )
        )
        total_tokens += prompt_tokens
        return True

    for report in reports:
        if max_batches is not None and len(batches) >= max_batches:
            break
        if max_tokens is not None and total_tokens >= max_tokens:
            break
        rid = str(report.get("id", ""))
        report_text = report.get("report_text", "")
        text = f"Report {rid}:\n{report_text}"
        tokens = counter.count(text)
        if tokens > available:
            text = counter.truncate(text, available)
            tokens = counter.count(text)

        if current_tokens + tokens > available and current_texts:
            if not append_batch():
                return batches
            if max_batches is not None and len(batches) >= max_batches:
                return batches
            current_texts = []
            current_ids = []
            current_tokens = 0

        current_texts.append(text)
        current_ids.append(rid)
        current_tokens += tokens

    if current_texts and (max_batches is None or len(batches) < max_batches):
        append_batch()

    return batches


def pack_point_context(
    query: str,
    partials: list[PartialAnswer],
    diag: GlobalSearchDiagnostics,
    *,
    counter: TokenCounter,
    budget: int,
) -> tuple[str, dict, list[PartialAnswer]]:
    """Pack scored points and return only their contributing reports."""
    blocks: list[tuple[str, str, list[str]]] = []
    ordered = sorted(
        (
            (partial.batch_id, index, point)
            for partial in partials
            if partial.error is None
            for index, point in enumerate(partial.points)
            if point["score"] > 0
        ),
        key=lambda item: (-item[2]["score"], item[0], item[1]),
    )
    for batch_id, _, point in ordered:
        text = f"[Score {point['score']}] {point['description']}"
        report_ids = point["report_ids"]
        if report_ids:
            text += "\nReports: " + ", ".join(report_ids)
        blocks.append((text, batch_id, report_ids))

    envelope = {
        "query": query,
        "mode": "global",
        "answer": "",
        "context": "",
        "citations": [],
    }

    def render(kept: list[int], notice: str | None) -> str:
        return "\n\n".join(([notice] if notice else []) + [blocks[i][0] for i in kept])

    def over_budget(kept: list[int], notice: str | None) -> bool:
        envelope["context"] = render(kept, notice)
        return counter.count(json.dumps(envelope, ensure_ascii=False)) > budget

    if over_budget([], None):
        del envelope["query"]  # Already present in the caller's history.
    if over_budget([], None):
        raise ValueError(
            "reduce_budget_tokens is too small for the global context envelope"
        )

    def pack(notice: str | None) -> list[int]:
        packed: list[int] = []
        for index in range(len(blocks)):
            if not over_budget([*packed, index], notice):
                packed.append(index)
        return packed

    kept = pack(None)
    notice = POINT_OMITTED_NOTICE if len(kept) < len(blocks) else None
    if notice:
        kept = pack(notice)
        if over_budget(kept, notice):
            raise ValueError(
                "reduce_budget_tokens is too small for the global context envelope"
            )

    dropped = len(blocks) - len(kept)
    context = render(kept, notice)
    retained_reports: dict[str, list[str]] = {}
    for i in kept:
        _, batch_id, report_ids = blocks[i]
        retained_reports.setdefault(batch_id, []).extend(report_ids)
    evidence = [
        PartialAnswer(batch_id, "", 0, report_ids, batch_report_ids=report_ids)
        for batch_id, report_ids in retained_reports.items()
    ]

    all_failed = diag.map_batches > 0 and diag.map_failed == diag.map_batches
    warnings: list[str] = []
    if all_failed:
        warnings.append(
            f"All {diag.map_batches} map batches failed; no evidence was returned."
        )
    elif diag.map_failed:
        warnings.append(
            f"{diag.map_failed} of {diag.map_batches} map batches failed; "
            "context may be incomplete."
        )
    rejected = sum(p.rejected_references for p in partials)
    if rejected:
        warnings.append(
            f"Dropped {rejected} report references that did not belong to "
            "their mapped batch."
        )
    if dropped:
        warnings.append(
            f"Omitted {dropped} of {len(blocks)} scored points to fit the "
            "context budget."
        )

    metadata = {
        "context_budget_tokens": budget,
        "context_tokens": counter.count(context),
        "context_parts_available": len(blocks),
        "context_parts_kept": len(kept),
        "context_parts_dropped": dropped,
        "context_warnings": warnings,
        "context_failed": all_failed,
    }
    return context, metadata, evidence


def pack_reduce_partials(
    partials: list[PartialAnswer],
    *,
    counter: TokenCounter,
    budget: int,
) -> tuple[list[PartialAnswer], str]:
    """Pack whole partial answers into the reduce budget."""
    packed: list[PartialAnswer] = []
    parts: list[str] = []
    for partial in partials:
        refs = ", ".join(
            f"{r['target_type']}:{r['target_id']}" for r in partial.references
        )
        text = f"[Score {partial.helpfulness}] {partial.answer}"
        if refs:
            text += f"\nReferences: {refs}"
        candidate = "\n\n".join([*parts, text])
        if counter.count(candidate) > budget:
            continue
        packed.append(partial)
        parts.append(text)
    return packed, "\n\n".join(parts)
