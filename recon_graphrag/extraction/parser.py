"""Parsers for LLM extraction, gleaning assessment, claims, and summary responses."""

import json
import re

from recon_graphrag.extraction.types import ExtractedClaim, ExtractedNode, ExtractedRelationship, GraphExtraction


class _ExtractionValidationError(ValueError):
    """Trusted parser field error separate from arbitrary provider text."""

    def __init__(self, path: str, reason: str) -> None:
        self.path, self.reason = path, reason
        super().__init__(f"{self.path}: {self.reason}")


def _extract_json(content: str) -> str:
    """Extract JSON text from fenced or prose-wrapped provider output."""
    content = content.strip()
    if fenced := re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL):
        return fenced.group(1).strip()
    if not content.startswith(("{", "[")):
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end > start:
            return content[start : end + 1]
    return content


class GraphExtractionParser:
    """Parse extraction JSON objects into GraphExtraction instances."""

    def parse(self, content: str) -> GraphExtraction:
        data = json.loads(_extract_json(content))
        if not isinstance(data, dict) or not ({"nodes", "relationships"} & data.keys()):
            raise _ExtractionValidationError("extraction", "expected an object with nodes or relationships")
        nodes_data = self._parse_container(data.get("nodes"), "nodes")
        rels_data = self._parse_container(data.get("relationships"), "relationships")
        nodes = [
            ExtractedNode(id=str(n["id"]), label=str(n["label"]), properties=self._parse_properties(n, f"nodes[{i}].properties"))
            for i, n in enumerate(nodes_data) if n.get("id") and n.get("label")
        ]
        relationships = [
            ExtractedRelationship(
                source_id=str(r["source_id"]), target_id=str(r["target_id"]), type=str(r["type"]),
                properties=self._parse_properties(r, f"relationships[{i}].properties"),
            )
            for i, r in enumerate(rels_data) if r.get("source_id") and r.get("target_id") and r.get("type")
        ]
        return GraphExtraction(nodes=nodes, relationships=relationships)

    @staticmethod
    def _parse_container(value: object, field: str) -> list:
        if value is None:
            return []
        if not isinstance(value, list):
            raise _ExtractionValidationError(field, "expected an array or null")
        return value

    @staticmethod
    def _parse_properties(item: dict, path: str) -> dict:
        if (props := item.get("properties")) is None:
            return {}
        if not isinstance(props, dict):
            raise _ExtractionValidationError(path, "expected an object")
        return dict(props)


class AssessmentParser:
    """Parse binary yes/no gleaning assessment responses."""

    def parse(self, content: str) -> bool:
        normalized = content.strip().lower()
        if re.match(r"^\W*no\b", normalized):
            return False
        if re.match(r"^\W*yes\b", normalized):
            return True
        return bool(re.search(r"\byes\b", normalized[:30]))


class ClaimParser:
    """Parse claim extraction JSON and filter by known chunk entity IDs."""

    def parse(
        self, content: str, valid_entity_ids: set[str] | None = None,
        source_text: str | None = None, text_unit_id: str | None = None,
    ) -> list[ExtractedClaim]:
        data = json.loads(_extract_json(content))
        if not isinstance(data, (list, dict)):
            raise ValueError("claims: expected an array or object")
        raw_claims = data if isinstance(data, list) else data.get("claims", [])
        if not isinstance(raw_claims, list):
            raise ValueError("claims: expected an array")

        claims: list[ExtractedClaim] = []
        for item in raw_claims:
            if not isinstance(item, dict) or any(v is not None and not isinstance(v, str) for v in item.values()):
                continue
            if not isinstance(item.get("description"), str):
                continue
            subject, desc = (item.get("subject_entity_id") or "").strip(), item["description"].strip()
            if not subject or not desc or (valid_entity_ids is not None and subject not in valid_entity_ids):
                continue
            obj_id = str(raw_obj).strip() or None if (raw_obj := item.get("object_entity_id")) is not None else None
            if obj_id is not None and valid_entity_ids is not None and obj_id not in valid_entity_ids:
                continue
            claims.append(ExtractedClaim(
                subject_entity_id=subject, claim_type=(item.get("claim_type") or "").strip() or "general",
                description=desc, status=(item.get("status") or "active").strip() or "active",
                start_date=item.get("start_date"), end_date=item.get("end_date"),
                object_entity_id=obj_id, source_text=item.get("source_text") or source_text,
                text_unit_id=item.get("text_unit_id") or text_unit_id,
            ))
        return claims


class DescriptionSummaryParser:
    """Parse plain-text description summaries from the LLM."""

    def parse(self, content: str) -> str:
        summary = content.strip()
        if fenced := re.search(r"```(?:text|markdown)?\s*(.*?)```", summary, re.DOTALL):
            summary = fenced.group(1).strip()
        if not summary:
            raise ValueError("description summary is empty")
        return summary
