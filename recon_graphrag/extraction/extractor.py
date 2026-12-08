"""LLM-based entity, relationship, and claim extraction from text chunks."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from recon_graphrag.extraction.parser import AssessmentParser, ClaimParser, GraphExtractionParser
from recon_graphrag.extraction.prompts import SchemaPromptBuilder
from recon_graphrag.extraction.schema import GraphSchema
from recon_graphrag.extraction.types import ExtractedClaim, GraphExtraction
from recon_graphrag.observability import token_stage

_CLAIM_PROPERTIES = {
    **{k: {"type": "string"} for k in ("subject_entity_id", "claim_type", "description", "status")},
    **{k: {"type": ["string", "null"]} for k in ("start_date", "end_date", "object_entity_id", "source_text", "text_unit_id")},
}

CLAIM_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "claims", "strict": True,
        "schema": {
            "type": "object", "additionalProperties": False, "required": ["claims"],
            "properties": {"claims": {
                "type": "array",
                "items": {
                    "type": "object", "additionalProperties": False,
                    "required": list(_CLAIM_PROPERTIES), "properties": _CLAIM_PROPERTIES,
                },
            }},
        },
    },
}


def _validate_claim_response(content: str) -> None:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        raise ValueError("claims: invalid structured JSON") from None
    if not isinstance(data, dict) or set(data) != {"claims"}:
        raise ValueError("claims: expected the structured object envelope")
    if not isinstance(data["claims"], list):
        raise ValueError("claims: expected an array")
    for item in data["claims"]:
        if not isinstance(item, dict) or set(item) != set(_CLAIM_PROPERTIES):
            raise ValueError("claims: invalid structured claim fields")
        for key, schema in _CLAIM_PROPERTIES.items():
            if not isinstance(item[key], str) and not (item[key] is None and "null" in schema["type"]):
                raise ValueError("claims: invalid structured claim field type")


class LLMGraphExtractor:
    """Extract entities, relationships, gleanings, and claims from text with an LLM."""

    def __init__(self, llm, prompt_builder: SchemaPromptBuilder | None = None):
        self.llm = llm
        self.prompt_builder = prompt_builder or SchemaPromptBuilder()
        self.parser = GraphExtractionParser()
        self.assessment_parser = AssessmentParser()
        self.claim_parser = ClaimParser()

    async def extract(self, text: str, schema: GraphSchema, max_gleanings: int = 0) -> GraphExtraction:
        """Extract entities and relationships from text with optional follow-up gleanings."""
        current = await self._single_extract(text, schema)
        for _ in range(max_gleanings):
            if not await self._assess(text, schema, current):
                break
            cont = await self._continue(text, schema, current)
            if not cont.nodes and not cont.relationships:
                break
            existing_ids = {n.id for n in current.nodes}
            existing_rels = {(r.source_id, r.type, r.target_id) for r in current.relationships}
            new_nodes = [n for n in cont.nodes if n.id not in existing_ids]
            new_rels = [r for r in cont.relationships if (r.source_id, r.type, r.target_id) not in existing_rels]
            if not new_nodes and not new_rels:
                break
            current.nodes.extend(new_nodes)
            current.relationships.extend(new_rels)
        return current

    def require_claim_output_support(self) -> None:
        """Raise ValueError when the configured LLM rejects structured JSON output."""
        if getattr(self.llm, "supports_structured_output", None) is False:
            raise ValueError("Claim extraction requires structured output support")

    async def extract_claims(
        self, text: str, entity_ids: list[str], text_unit_id: str | None = None,
    ) -> list[ExtractedClaim]:
        """Extract claims and covariates referencing entities extracted from text."""
        if not entity_ids:
            return []
        self.require_claim_output_support()
        prompt = self.prompt_builder.build_claim_prompt(text=text, entity_ids=entity_ids)
        with token_stage("construction.claims"):
            response = await self.llm.ainvoke(prompt, response_format=CLAIM_RESPONSE_FORMAT)
        reason = getattr(response, "finish_reason", None)
        if isinstance(reason, str) and reason not in {"stop", "end_turn"}:
            raise ValueError("claims: completion did not finish successfully")
        _validate_claim_response(response.content)
        return self.claim_parser.parse(
            response.content, valid_entity_ids=set(entity_ids),
            source_text=text[:300], text_unit_id=text_unit_id,
        )

    async def _invoke_and_parse_extraction(self, prompt: str, stage: str) -> GraphExtraction:
        with token_stage(stage):
            response = await self.llm.ainvoke(prompt)
        try:
            return self.parser.parse(response.content)
        except json.JSONDecodeError:
            repair = f'{prompt}\n\nYour previous response was not valid JSON. Return only a single valid JSON object with "nodes" and "relationships" arrays and no extra text.'
            with token_stage(stage):
                retry = await self.llm.ainvoke(repair)
            return self.parser.parse(retry.content)

    async def _single_extract(self, text: str, schema: GraphSchema) -> GraphExtraction:
        return await self._invoke_and_parse_extraction(self.prompt_builder.build_prompt(text=text, schema=schema), "construction.extract")

    async def _assess(self, text: str, schema: GraphSchema, current: GraphExtraction) -> bool:
        prompt = self.prompt_builder.build_assessment_prompt(text=text, schema=schema, current=current)
        with token_stage("construction.gleaning_assess"):
            response = await self.llm.ainvoke(prompt)
        return self.assessment_parser.parse(response.content)

    async def _continue(self, text: str, schema: GraphSchema, current: GraphExtraction) -> GraphExtraction:
        return await self._invoke_and_parse_extraction(
            self.prompt_builder.build_continuation_prompt(text=text, schema=schema, current=current),
            "construction.gleaning_continue",
        )

    async def extract_all(
        self, chunks: list[Any], schema: GraphSchema, *, max_gleanings: int = 0,
        extract_claims: bool = False, concurrency: int = 5,
    ) -> list[tuple[str, GraphExtraction, list[ExtractedClaim]]]:
        """Extract entities, relationships, and optional claims concurrently across chunks."""
        if extract_claims:
            self.require_claim_output_support()
        semaphore = asyncio.Semaphore(max(int(concurrency), 1))
        stopped = False

        def _chunk_id_and_text(chunk: Any) -> tuple[str, str]:
            if isinstance(chunk, dict):
                return str(chunk["id"]), str(chunk["text"])
            return str(getattr(chunk, "id", chunk)), str(getattr(chunk, "text", chunk))

        async def _extract_one(chunk: Any) -> tuple[str, GraphExtraction, list[ExtractedClaim]] | None:
            nonlocal stopped
            async with semaphore:
                if stopped:
                    return None
                try:
                    chunk_id, text = _chunk_id_and_text(chunk)
                    ext = await self.extract(text=text, schema=schema, max_gleanings=max_gleanings)
                    claims = (
                        await self.extract_claims(text=text, entity_ids=[n.id for n in ext.nodes], text_unit_id=chunk_id)
                        if extract_claims and ext.nodes else []
                    )
                    return chunk_id, ext, claims
                except BaseException:
                    stopped = True
                    raise

        tasks = [asyncio.create_task(_extract_one(chunk)) for chunk in chunks]
        try:
            results = await asyncio.gather(*tasks)
            completed: list[tuple[str, GraphExtraction, list[ExtractedClaim]]] = []
            for result in results:
                if result is None:
                    raise RuntimeError("Extraction aborted before all chunks completed")
                completed.append(result)
            return completed
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
