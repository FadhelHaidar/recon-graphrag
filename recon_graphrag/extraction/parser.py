"""JSON parser for LLM graph extraction output."""

import json
import re

from recon_graphrag.extraction.types import (
    ExtractedClaim,
    ExtractedNode,
    ExtractedRelationship,
    GraphExtraction,
)


class _ExtractionValidationError(ValueError):
    """Trusted parser field context, separate from arbitrary provider messages."""

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"{self.path}: {self.reason}")


class GraphExtractionParser:
    def parse(self, content: str) -> GraphExtraction:
        payload = self._extract_json(content)
        data = json.loads(payload)
        nodes_data, relationships_data = self._parse_envelope(data)

        nodes = [
            ExtractedNode(
                id=str(node["id"]),
                label=str(node["label"]),
                properties=self._parse_properties(node, f"nodes[{index}].properties"),
            )
            for index, node in enumerate(nodes_data)
            if node.get("id") and node.get("label")
        ]

        relationships = [
            ExtractedRelationship(
                source_id=str(rel["source_id"]),
                target_id=str(rel["target_id"]),
                type=str(rel["type"]),
                properties=self._parse_properties(
                    rel, f"relationships[{index}].properties"
                ),
            )
            for index, rel in enumerate(relationships_data)
            if rel.get("source_id") and rel.get("target_id") and rel.get("type")
        ]

        return GraphExtraction(nodes=nodes, relationships=relationships)

    def _parse_envelope(self, data: object) -> tuple[list, list]:
        """Return node and relationship containers from a recognized envelope."""
        if not isinstance(data, dict) or not ({"nodes", "relationships"} & data.keys()):
            raise _ExtractionValidationError(
                "extraction", "expected an object with nodes or relationships"
            )
        return (
            self._parse_container(data.get("nodes"), "nodes"),
            self._parse_container(data.get("relationships"), "relationships"),
        )

    def _parse_container(self, value: object, field: str) -> list:
        if value is None:
            return []
        if not isinstance(value, list):
            raise _ExtractionValidationError(field, "expected an array or null")
        return value

    def _parse_properties(self, item: dict, path: str) -> dict:
        properties = item.get("properties")
        if properties is None:
            return {}
        if not isinstance(properties, dict):
            raise _ExtractionValidationError(path, "expected an object")
        return dict(properties)

    def _extract_json(self, content: str) -> str:
        content = content.strip()

        fenced = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
        if fenced:
            return fenced.group(1).strip()

        if not content.startswith(("{", "[")):
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end > start:
                return content[start : end + 1]

        return content


class AssessmentParser:
    """Parse a binary yes/no assessment response from the LLM."""

    def parse(self, content: str) -> bool:
        """Return True if the LLM indicates entities were missed."""
        normalized = content.strip().lower()
        if re.match(r"^\W*no\b", normalized):
            return False
        if re.match(r"^\W*yes\b", normalized):
            return True
        return bool(re.search(r"\byes\b", normalized[:30]))


class ClaimParser:
    """Parse claim extraction JSON from the LLM.

    Validates that each claim has required fields and that subject entity IDs
    reference nodes present in the provided entity set.
    """

    def __init__(self) -> None:
        self._json_parser = GraphExtractionParser()

    def parse(
        self,
        content: str,
        valid_entity_ids: set[str] | None = None,
        source_text: str | None = None,
        text_unit_id: str | None = None,
    ) -> list[ExtractedClaim]:
        """Parse claims from LLM output.

        Args:
            content: Raw LLM response content.
            valid_entity_ids: Optional set of entity IDs extracted from the same
                text. Claims referencing unknown entities are skipped.

        Returns:
            List of validated ExtractedClaim instances.
        """
        payload = self._json_parser._extract_json(content)
        data = json.loads(payload)

        if not isinstance(data, (list, dict)):
            raise ValueError("claims: expected an array or object")
        raw_claims = data if isinstance(data, list) else data.get("claims", [])
        if not isinstance(raw_claims, list):
            raise ValueError("claims: expected an array")

        claims: list[ExtractedClaim] = []
        for item in raw_claims:
            if not isinstance(item, dict):
                continue

            if any(
                value is not None and not isinstance(value, str)
                for value in item.values()
            ):
                continue
            if not isinstance(item.get("description"), str):
                continue
            subject = (item.get("subject_entity_id") or "").strip()
            claim_type = (item.get("claim_type") or "").strip()
            description = item["description"].strip()

            if not subject or not description:
                continue

            # Skip claims referencing unknown entities
            if valid_entity_ids is not None and subject not in valid_entity_ids:
                continue

            object_entity_id = item.get("object_entity_id")
            if object_entity_id is not None:
                object_entity_id = str(object_entity_id).strip() or None
            if (
                object_entity_id is not None
                and valid_entity_ids is not None
                and object_entity_id not in valid_entity_ids
            ):
                continue

            claims.append(
                ExtractedClaim(
                    subject_entity_id=subject,
                    claim_type=claim_type or "general",
                    description=description,
                    status=(item.get("status") or "active").strip() or "active",
                    start_date=item.get("start_date"),
                    end_date=item.get("end_date"),
                    object_entity_id=object_entity_id,
                    source_text=item.get("source_text") or source_text,
                    text_unit_id=item.get("text_unit_id") or text_unit_id,
                )
            )

        return claims


class DescriptionSummaryParser:
    """Parse plain-text description summaries from the LLM."""

    def parse(self, content: str) -> str:
        summary = content.strip()
        fenced = re.search(r"```(?:text|markdown)?\s*(.*?)```", summary, re.DOTALL)
        if fenced:
            summary = fenced.group(1).strip()
        if not summary:
            raise ValueError("description summary is empty")
        return summary
