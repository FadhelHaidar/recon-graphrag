"""Structured, evidence-referenced community report prompts, schemas, and parser."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from recon_graphrag.models.artifacts import CommunityFinding, CommunityReport, FindingReference
from recon_graphrag.utils.templates import format_template, has_placeholder

COMMUNITY_REPORT_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "community_report",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["title", "summary", "rating", "rating_explanation", "findings"],
            "properties": {
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "rating": {"type": ["number", "null"]},
                "rating_explanation": {"type": ["string", "null"]},
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["description", "references"],
                        "properties": {
                            "description": {"type": "string"},
                            "references": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["target_id", "target_type"],
                                    "properties": {
                                        "target_id": {"type": "string"},
                                        "target_type": {"type": "string", "enum": ["entity", "relationship", "claim"]},
                                    },
                                },
                            },
                        },
                    },
                },
            },
        },
    },
}

DEFAULT_REPORT_PROMPT = """\
You are generating a structured community report for a knowledge graph.

## Community context

The following entities, relationships, and claims belong to community
{community_id} (level {level}):

{context}

## Reference ID allowlist

Every finding MUST reference at least one ID from this list:
{reference_ids}

## Instructions

1. Write a title (one line) summarizing the community's main theme.
2. Write a summary (2-4 paragraphs) describing the community.
3. List key findings. Each finding must:
   - Have a short description.
   - Reference at least one entity, relationship, or claim ID from the allowlist.
   - Use "entity" for entity IDs, "relationship" for relationship keys
     (source:type:target), or "claim" for claim IDs.
4. Rate the community's importance from {min_rating} to {max_rating}
   ({rating_name}: {rating_description}).
5. Return valid JSON only. Do not include markdown fences.

JSON format:
{{
  "title": "Community theme title",
  "summary": "Multi-paragraph summary...",
  "rating": 7.5,
  "rating_explanation": "One sentence explaining the rating.",
  "findings": [
    {{
      "description": "Finding description.",
      "references": [
        {{"target_id": "person:alice", "target_type": "entity"}},
        {{"target_id": "person:alice:WORKS_AT:org:acme", "target_type": "relationship"}}
      ]
    }}
  ]
}}

Produce at least one finding grounded in the allowlist.
Do NOT reference IDs not present in the allowlist.
{length_instruction}"""

_DEFAULT_REPORT_BODY = DEFAULT_REPORT_PROMPT.split("\n\n", 1)[1]

REQUIRED_REPORT_PLACEHOLDERS = [
    "community_id",
    "level",
    "context",
    "reference_ids",
    "min_rating",
    "max_rating",
    "rating_name",
    "rating_description",
    "length_instruction",
]


def validate_report_prompt_template(template: str | None) -> None:
    """Validate that a templated report prompt contains every required placeholder."""
    if template is None:
        return
    present = [name for name in REQUIRED_REPORT_PLACEHOLDERS if has_placeholder(template, name)]
    if not present:
        return
    missing = [name for name in REQUIRED_REPORT_PLACEHOLDERS if name not in present]
    if missing:
        raise ValueError(f"report prompt template is missing required placeholders: {', '.join(missing)}")


@dataclass
class ReportRubric:
    """Rating rubric for community reports."""

    rating_name: str = "impact"
    rating_description: str = "How impactful is this community to the overall knowledge graph"
    min_rating: float = 0.0
    max_rating: float = 10.0


def build_report_prompt(
    community_id: str,
    level: int,
    context: str,
    reference_ids: list[str],
    rubric: ReportRubric | None = None,
    max_report_words: int | None = 2000,
    prompt_template: str | None = None,
) -> str:
    """Build a structured report prompt for one community."""
    rubric = rubric or ReportRubric()
    ref_list = "\n".join(f"  - {rid}" for rid in reference_ids)
    length_instruction = f"Limit the total report length to {max_report_words} words.\n" if max_report_words else ""

    validate_report_prompt_template(prompt_template)
    if prompt_template is None:
        template = DEFAULT_REPORT_PROMPT
    elif not any(has_placeholder(prompt_template, p) for p in REQUIRED_REPORT_PLACEHOLDERS):
        template = prompt_template + "\n\n" + _DEFAULT_REPORT_BODY
    else:
        template = prompt_template

    return format_template(
        template,
        community_id=community_id,
        level=level,
        context=context,
        reference_ids=ref_list,
        min_rating=rubric.min_rating,
        max_rating=rubric.max_rating,
        rating_name=rubric.rating_name,
        rating_description=rubric.rating_description,
        length_instruction=length_instruction,
    )


def extract_reference_ids(entity_ids: list[str], relationship_keys: list[str], claim_ids: list[str]) -> list[str]:
    """Build the flat reference ID allowlist from context component IDs."""
    return [*entity_ids, *relationship_keys, *claim_ids]


class ReportValidationError(Exception):
    """Raised when a generated report fails schema or reference validation."""

    def __init__(self, errors: list[str], raw_content: str = ""):
        self.errors = errors
        self.raw_content = raw_content
        super().__init__(f"Report validation failed: {'; '.join(errors)}")


class ReportParser:
    """Parse and validate structured report JSON returned by an LLM."""

    def parse(
        self, content: str, community_id: str, level: int, valid_ids: set[str] | None = None
    ) -> CommunityReport:
        """Parse raw JSON output into a validated CommunityReport."""
        data = self._extract_json(content)
        errors = self._validate(data, valid_ids)
        if errors:
            raise ReportValidationError(errors=errors, raw_content=content)

        findings = self._parse_findings(data.get("findings", []), valid_ids)
        if valid_ids and not findings:
            raise ReportValidationError(
                errors=["No findings referenced a valid ID from the allowlist."], raw_content=content
            )
        return CommunityReport(
            id=f"report:{community_id}:{level}",
            community_id=community_id,
            level=level,
            title=str(data.get("title", "")),
            summary=str(data.get("summary", "")),
            rating=data.get("rating"),
            rating_explanation=data.get("rating_explanation"),
            findings=findings,
        )

    def _extract_json(self, content: str) -> dict:
        cleaned = content.strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1).strip()
        return json.loads(cleaned)

    def _validate(self, data: dict, valid_ids: set[str] | None) -> list[str]:
        if not isinstance(data, dict):
            return ["Response is not a JSON object."]
        errors: list[str] = []
        if not data.get("title"):
            errors.append("Missing or empty 'title'.")
        if not data.get("summary"):
            errors.append("Missing or empty 'summary'.")
        findings = data.get("findings", [])
        if not isinstance(findings, list):
            errors.append("'findings' must be an array.")
        elif not findings:
            errors.append("'findings' array is empty.")
        rating = data.get("rating")
        if rating is not None and not isinstance(rating, (int, float)):
            errors.append("'rating' must be a number or null.")
        return errors

    def _parse_findings(
        self, raw_findings: list[dict], valid_ids: set[str] | None
    ) -> list[CommunityFinding]:
        findings: list[CommunityFinding] = []
        for idx, raw in enumerate(raw_findings):
            if not isinstance(raw, dict):
                continue
            description = str(raw.get("description", "")).strip()
            if not description:
                continue
            references = self._parse_references(raw.get("references", []), valid_ids)
            if valid_ids is not None and not references:
                continue
            findings.append(
                CommunityFinding(
                    id=f"finding:{idx}",
                    description=description,
                    references=references,
                    rank=float(raw.get("rank", 0.0)),
                )
            )
        return findings

    def _parse_references(
        self, raw_refs: list[dict], valid_ids: set[str] | None
    ) -> list[FindingReference]:
        refs: list[FindingReference] = []
        seen: set[str] = set()
        for raw in raw_refs:
            if not isinstance(raw, dict):
                continue
            target_id = str(raw.get("target_id", "")).strip()
            target_type = str(raw.get("target_type", "")).strip()
            if not target_id or target_type not in ("entity", "relationship", "claim"):
                continue
            if valid_ids is not None and target_id not in valid_ids:
                continue
            key = f"{target_type}:{target_id}"
            if key not in seen:
                seen.add(key)
                refs.append(FindingReference(target_id=target_id, target_type=target_type))
        return refs


def build_repair_prompt(
    raw_content: str, errors: list[str], valid_ids: list[str], rubric: ReportRubric | None = None
) -> str:
    """Build a JSON repair prompt showing validation errors and allowlisted IDs."""
    rubric = rubric or ReportRubric()
    error_list = "\n".join(f"  - {err}" for err in errors)
    ref_list = "\n".join(f"  - {rid}" for rid in valid_ids)
    return f"""\
Your previous report had validation errors. Fix them and return valid JSON.

## Errors
{error_list}

## Valid reference IDs (use ONLY these)
{ref_list}

## Required JSON format
{{
  "title": "...",
  "summary": "...",
  "rating": {rubric.min_rating}-{rubric.max_rating} or null,
  "rating_explanation": "..." or null,
  "findings": [
    {{
      "description": "...",
      "references": [
        {{"target_id": "...", "target_type": "entity|relationship|claim"}}
      ]
    }}
  ]
}}

## Your previous response
{raw_content}

Return ONLY valid JSON. Do not include markdown fences.
"""
