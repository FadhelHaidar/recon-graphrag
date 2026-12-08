"""Schema-aware prompt generation for LLM extraction, gleanings, and summaries."""

from recon_graphrag.extraction.schema import GraphSchema
from recon_graphrag.extraction.types import GraphExtraction
from recon_graphrag.utils.templates import format_template, has_placeholder

_JSON_FORMAT_SECTION = """JSON format:
{
  "nodes": [
    {"id": "person:example", "label": "Person",
     "properties": {"name": "Example", "description": "Concise description supported by the text."}}
  ],
  "relationships": [
    {"source_id": "person:example", "target_id": "movie:example", "type": "ACTED_IN",
     "properties": {"description": "The text states that Example acted in Example.", "weight": 1.0}}
  ]
}"""


class SchemaPromptBuilder:
    """Build prompts for graph extraction, gleaning, claims, and summarization."""

    def __init__(
        self,
        extraction_prompt: str | None = None,
        assessment_prompt: str | None = None,
        continuation_prompt: str | None = None,
        claim_prompt: str | None = None,
        entity_summary_prompt: str | None = None,
        relationship_summary_prompt: str | None = None,
    ):
        self.extraction_prompt = extraction_prompt
        self.assessment_prompt = assessment_prompt
        self.continuation_prompt = continuation_prompt
        self.claim_prompt = claim_prompt
        self.entity_summary_prompt = entity_summary_prompt
        self.relationship_summary_prompt = relationship_summary_prompt

    def build_entity_summary_prompt(
        self, descriptions: list[str], entity_name: str, entity_type: str, properties: dict | None = None,
    ) -> str:
        observations = "\n".join(f"- {d}" for d in descriptions if d.strip())
        base = (
            self.entity_summary_prompt
            or "Summarize the following observations about a single entity into one concise description.\n"
            "Use only the provided observations and attributes. Return plain text only, with no JSON or markdown."
        )
        has_d, has_n, has_t = has_placeholder(base, "descriptions"), has_placeholder(base, "entity_name"), has_placeholder(base, "entity_type")
        base = format_template(base, descriptions=observations, entity_name=entity_name, entity_type=entity_type)
        parts = [base]
        if not has_n:
            parts.append(f"Entity name: {entity_name}")
        if not has_t:
            parts.append(f"Entity type: {entity_type}")
        if properties:
            parts.append("Known attributes:\n" + "\n".join(f"- {k}: {v}" for k, v in sorted(properties.items())))
        if not has_d:
            parts.append(f"Observations:\n{observations}")
        return "\n\n".join(parts)

    def build_relationship_summary_prompt(self, descriptions: list[str], source: str, target: str, rel_type: str) -> str:
        observations = "\n".join(f"- {d}" for d in descriptions if d.strip())
        base = (
            self.relationship_summary_prompt
            or "Summarize the following observations about a single relationship into one concise description.\n"
            "Use only the provided observations. Return plain text only, with no JSON or markdown."
        )
        has_d = has_placeholder(base, "descriptions")
        has_rel = has_placeholder(base, "source") and has_placeholder(base, "target") and has_placeholder(base, "rel_type")
        base = format_template(base, descriptions=observations, source=source, target=target, rel_type=rel_type)
        parts = [base]
        if not has_rel:
            parts.append(f"Relationship: {source} -[{rel_type}]-> {target}")
        if not has_d:
            parts.append(f"Observations:\n{observations}")
        return "\n\n".join(parts)

    def build_prompt(self, text: str, schema: GraphSchema) -> str:
        schema.validate()
        base = self.extraction_prompt or "You are extracting a knowledge graph from text."
        has_t = has_placeholder(base, "text")
        base = format_template(base, text=text)
        parts = [
            base,
            f"Allowed node types:\n{self._format_nodes(schema)}",
            f"Allowed relationship types:\n{self._format_relationships(schema)}",
            f"Allowed relationship patterns:\n{self._format_patterns(schema)}",
            """Rules:
1. Extract only facts explicitly supported by the text.
2. Use only the allowed node labels.
3. Use only the allowed relationship types.
4. Use only the allowed relationship patterns.
5. Every relationship source_id and target_id must refer to a node in "nodes".
6. Every node must have a stable "id".
7. Prefer IDs in this format: "<label>:<normalized-name>".
8. Return valid JSON only. Do not include markdown.
9. If there are no valid nodes or relationships, return empty arrays.
10. Every relationship should include a numeric "weight" property (1.0 for normal, higher for repeated/strong, lower positive for weak).
11. Every node should include a concise "description" property grounded in the text.""",
            _JSON_FORMAT_SECTION,
        ]
        if not has_t:
            parts.append(f"Text:\n{text}")
        return "\n\n".join(parts)

    def build_assessment_prompt(self, text: str, schema: GraphSchema, current: GraphExtraction) -> str:
        """Build a prompt asking whether the prior extraction missed entities or relationships."""
        schema.validate()
        existing = self._format_existing(current)
        base = (
            self.assessment_prompt
            or "You previously extracted a knowledge graph from text. Review whether you\nmissed any important entities or relationships."
        )
        has_t, has_e = has_placeholder(base, "text"), has_placeholder(base, "existing")
        base = format_template(base, text=text, existing=existing)
        parts = [
            base,
            f"Allowed node types:\n{self._format_nodes(schema)}",
            f"Allowed relationship types:\n{self._format_relationships(schema)}",
        ]
        if not has_e:
            parts.append(f"Already extracted:\n{existing}")
        parts.append(
            'Rules:\n1. Answer only "yes" or "no".\n'
            '2. Say "yes" only if there are important entities or relationships clearly supported by the text that are NOT in the already-extracted list.\n'
            '3. Do not suggest duplicates or minor variations of existing items.'
        )
        if not has_t:
            parts.append(f"Text:\n{text}")
        parts.append('Did you miss any entities or relationships? Answer only "yes" or "no".')
        return "\n\n".join(parts)

    def build_continuation_prompt(self, text: str, schema: GraphSchema, current: GraphExtraction) -> str:
        """Build a prompt asking the LLM to extract only missed items."""
        schema.validate()
        existing = self._format_existing(current)
        base = (
            self.continuation_prompt
            or "You previously extracted a knowledge graph from text, but missed some items.\nExtract ONLY the missing entities and relationships."
        )
        has_t, has_e = has_placeholder(base, "text"), has_placeholder(base, "existing")
        base = format_template(base, text=text, existing=existing)
        parts = [
            base,
            f"Allowed node types:\n{self._format_nodes(schema)}",
            f"Allowed relationship types:\n{self._format_relationships(schema)}",
            f"Allowed relationship patterns:\n{self._format_patterns(schema)}",
        ]
        if not has_e:
            parts.append(f"Already extracted (do NOT duplicate these):\n{existing}")
        parts.append(
            'Rules:\n1. Extract only NEW items not in the already-extracted list.\n'
            '2. Use the same ID format: "<label>:<normalized-name>".\n'
            '3. Every relationship endpoint must refer to a node (new or already extracted).\n'
            '4. Return valid JSON only. Do not include markdown.\n'
            '5. If there are no missing items, return {"nodes": [], "relationships": []}.'
        )
        parts.append(_JSON_FORMAT_SECTION)
        if not has_t:
            parts.append(f"Text:\n{text}")
        return "\n\n".join(parts)

    def _format_nodes(self, schema: GraphSchema) -> str:
        lines = []
        for n in schema.node_types:
            props = ", ".join(f"{p.name}: {p.type}" for p in n.properties) or "none"
            lines.append(f"- {n.label}: {n.description}\n  Identity property: {n.identity_property}\n  Properties: {props}")
        return "\n".join(lines)

    def _format_relationships(self, schema: GraphSchema) -> str:
        return "\n".join(f"- {r.label}: {r.description}" for r in schema.relationship_types)

    def _format_patterns(self, schema: GraphSchema) -> str:
        return "\n".join(f"- {s} -[{r}]-> {t}" for s, r, t in schema.patterns)

    @staticmethod
    def _format_existing(extraction: GraphExtraction) -> str:
        lines = []
        if extraction.nodes:
            lines.append("Entities:")
            for n in extraction.nodes:
                lines.append(f"  - {n.id} ({n.label}): {n.properties.get('name', n.id)}")
                if desc := n.properties.get("description", ""):
                    lines.append(f"    Description: {desc}")
        if extraction.relationships:
            lines.append("Relationships:")
            for r in extraction.relationships:
                lines.append(f"  - {r.source_id} -[{r.type}]-> {r.target_id}")
        return "\n".join(lines) if lines else "(none)"

    def build_claim_prompt(self, text: str, entity_ids: list[str]) -> str:
        """Build a prompt to extract claims and covariates about known entities."""
        base = self.claim_prompt or "You are extracting claims, assertions, and covariates about entities from text."
        has_t, has_ids = has_placeholder(base, "text"), has_placeholder(base, "entity_ids")
        base = format_template(base, text=text, entity_ids=", ".join(entity_ids))
        parts = [base]
        if not has_ids:
            parts.append("Known entities (use these exact IDs as subject_entity_id):\n" + "\n".join(f"  - {eid}" for eid in entity_ids))
        parts.append("""Rules:
1. Extract only claims explicitly supported by the text.
2. Each claim must have a subject_entity_id matching one of the known entities.
3. claim_type should be a short label ("role", "status", "opinion", "action", "attribute", "event").
4. description must be a nonempty string supported by the source. Do not invent placeholder claims.
5. status is "active" by default; use "resolved", "expired", or "rejected" only when indicated.
6. object_entity_id may reference another known entity involved in the claim.
7. source_text should be a short source excerpt supporting the claim.
8. Use null for unavailable dates, object IDs, excerpts, and text_unit_id.
9. Return valid JSON only: an object with a claims array. Do not include markdown.
10. If there are no valid claims, return {"claims": []}.""")
        parts.append("""JSON format:
{"claims": [{"subject_entity_id": "person:example", "claim_type": "role", "description": "Example held the position of CEO.",
  "status": "active", "start_date": null, "end_date": null, "object_entity_id": null, "source_text": "Example was appointed CEO.", "text_unit_id": null}]}""")
        if not has_t:
            parts.append(f"Text:\n{text}")
        return "\n\n".join(parts)
