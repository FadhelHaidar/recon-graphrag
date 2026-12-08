"""Knowledge graph construction pipeline from text and structured sources."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from uuid import uuid4

from tqdm.asyncio import tqdm_asyncio

from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.extraction.assembler import GraphDocumentAssembler
from recon_graphrag.extraction.chunking import PageWindowBuilder, TextChunker, _page_text
from recon_graphrag.extraction.extractor import LLMGraphExtractor
from recon_graphrag.extraction.parser import _ExtractionValidationError
from recon_graphrag.extraction.prompts import SchemaPromptBuilder
from recon_graphrag.extraction.schema import GraphSchema
from recon_graphrag.extraction.structured import (
    RowMapping,
    _open_excel_worksheet,
    iter_csv,
    iter_sql,
    rows_to_chunks_and_extractions,
)
from recon_graphrag.extraction.types import ExtractedClaim, GraphExtraction
from recon_graphrag.extraction.validator import SchemaValidator
from recon_graphrag.graphdb.base import GraphStore, GraphWriter
from recon_graphrag.graphdb.writer import CypherGraphWriter
from recon_graphrag.llm.base import BaseLLM
from recon_graphrag.observability import run_scope, track_usage, usage_snapshot
from recon_graphrag.pipelines._pipeline_helpers import (
    _FileMetadata,
    attach_document_usage,
    build_assembly_schema,
    extraction_diagnostic,
    file_metadata,
    forget_document_usage,
    format_chunk_validation_error,
    format_finalize_summary,
    graph_store_name,
    hash_rows,
    hash_text,
    identity_properties,
    link_extracted_nodes_to_anchors,
    make_document_id,
    make_document_id_from_hash,
    require_concurrency,
    require_schema,
    validate_document_envelopes,
)
from recon_graphrag.pipelines.chunk_embedder import ChunkEmbedder
from recon_graphrag.pipelines.entity_embedder import EntityEmbedder
from recon_graphrag.pipelines.summarizer import DescriptionSummarizer
from recon_graphrag.resolution import BaseEntityResolver, create_entity_resolver
from recon_graphrag.utils.tokens import TiktokenTokenCounter, TokenCounter

logger = logging.getLogger(__name__)
_DEFAULT_CHUNK_ENCODING = "cl100k_base"


class GraphBuilderPipeline:
    """Build a knowledge graph from text (LLM extraction) or structured rows."""

    def __init__(
        self,
        graph_store: GraphStore,
        llm: BaseLLM,
        embedder: BaseEmbedder,
        graph_name: str = "entity-graph",
        graph_writer: GraphWriter | None = None,
        perform_entity_resolution: bool = True,
        entity_resolution_strategy: str = "normalized",
        entity_resolution_aliases: dict | None = None,
        entity_resolution_llm_guidance: str | None = None,
        entity_resolution_context_properties: dict[str, list[str]] | list[str] | None = None,
        entity_resolution_conflict_properties: dict[str, list[str]] | list[str] | None = None,
        entity_resolution_context_mode: str = "safe_defaults",
        allow_ai_auto_merge: bool = False,
        embed_entities: bool = True,
        embed_chunks: bool = False,
        summarize_descriptions: bool = True,
        summarization_concurrency: int = 5,
        summarization_limit: int = 500,
        fail_on_resolution_error: bool = False,
        fail_on_embedding_error: bool = False,
        extraction_prompt: str | None = None,
        assessment_prompt: str | None = None,
        continuation_prompt: str | None = None,
        claim_prompt: str | None = None,
        entity_summary_prompt: str | None = None,
        relationship_summary_prompt: str | None = None,
        track_token_usage: bool = True,
        entity_resolver: BaseEntityResolver | None = None,
    ):
        self.graph_store = graph_store
        self.llm = track_usage(llm) if track_token_usage else llm
        self.embedder = embedder
        self.graph_name = graph_name
        self.perform_entity_resolution = perform_entity_resolution
        self.entity_resolution_strategy = entity_resolution_strategy
        self.entity_resolution_aliases = entity_resolution_aliases
        self.entity_resolution_llm_guidance = entity_resolution_llm_guidance
        self.entity_resolution_context_properties = entity_resolution_context_properties
        self.entity_resolution_conflict_properties = entity_resolution_conflict_properties
        self.entity_resolution_context_mode = entity_resolution_context_mode
        self.allow_ai_auto_merge = allow_ai_auto_merge
        self.embed_entity_nodes = embed_entities
        self.embed_chunk_nodes = embed_chunks
        self.summarize_descriptions = summarize_descriptions
        self.summarization_concurrency = summarization_concurrency
        self.summarization_limit = summarization_limit
        self.fail_on_resolution_error = fail_on_resolution_error
        self.fail_on_embedding_error = fail_on_embedding_error

        self.prompt_builder = SchemaPromptBuilder(
            extraction_prompt=extraction_prompt,
            assessment_prompt=assessment_prompt,
            continuation_prompt=continuation_prompt,
            claim_prompt=claim_prompt,
            entity_summary_prompt=entity_summary_prompt,
            relationship_summary_prompt=relationship_summary_prompt,
        )
        self.extractor = LLMGraphExtractor(self.llm, prompt_builder=self.prompt_builder)
        self.validator = SchemaValidator()
        self.assembler = GraphDocumentAssembler()
        self.graph_writer = graph_writer or CypherGraphWriter(graph_store)
        self.entity_resolver = entity_resolver

    async def build_from_text(
        self,
        text: str,
        metadata: dict | None = None,
        *,
        schema: GraphSchema,
        extraction_concurrency: int = 5,
        max_gleanings: int = 1,
        extract_claims: bool = False,
        chunk_size: int = 1200,
        chunk_overlap: int = 100,
        chunk_unit: str = "tokens",
        token_counter: TokenCounter | None = None,
        token_encoding: str = _DEFAULT_CHUNK_ENCODING,
    ) -> dict:
        """Build a knowledge graph from raw text."""
        require_schema(schema)
        require_concurrency(extraction_concurrency)
        with run_scope():
            result = await self._ingest_text(
                text=text,
                metadata=metadata or {},
                schema=schema,
                extraction_concurrency=extraction_concurrency,
                max_gleanings=max_gleanings,
                extract_claims=extract_claims,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunk_unit=chunk_unit,
                token_counter=token_counter,
                token_encoding=token_encoding,
                finalize=True,
            )
            token_usage = usage_snapshot(self.llm)
            if token_usage is not None:
                result["token_usage"] = token_usage
            return result

    async def _ingest_text(
        self,
        text: str,
        metadata: dict,
        *,
        schema: GraphSchema,
        extraction_concurrency: int,
        max_gleanings: int,
        extract_claims: bool,
        chunk_size: int,
        chunk_overlap: int,
        chunk_unit: str,
        token_counter: TokenCounter | None,
        token_encoding: str,
        finalize: bool,
        batch_abort: asyncio.Event | None = None,
    ) -> dict:
        document_id = make_document_id(text=text, metadata=metadata)
        text_hash = hash_text(text)
        logger.info("graph build start: document_id=%s chars=%s", document_id, len(text))

        chunker = self._make_text_chunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_unit=chunk_unit,
            token_counter=token_counter,
            token_encoding=token_encoding,
        )
        chunks = chunker.chunk_text(text=text, document_id=document_id, metadata=metadata)
        result = await self._build_from_chunks(
            document_id=document_id,
            text_hash=text_hash,
            chunks=chunks,
            metadata=metadata,
            schema=schema,
            extraction_concurrency=extraction_concurrency,
            max_gleanings=max_gleanings,
            extract_claims=extract_claims,
            finalize=finalize,
            batch_abort=batch_abort,
        )
        logger.info("graph build complete: document_id=%s", document_id)
        return result

    async def build_from_documents(
        self,
        documents: list[dict],
        *,
        schema: GraphSchema,
        extraction_concurrency: int = 5,
        document_concurrency: int = 1,
        max_gleanings: int = 1,
        extract_claims: bool = False,
        chunk_size: int = 1200,
        chunk_overlap: int = 100,
        chunk_unit: str = "tokens",
        token_counter: TokenCounter | None = None,
        token_encoding: str = _DEFAULT_CHUNK_ENCODING,
        window_size: int = 2,
        window_overlap: int = 1,
    ) -> list[dict]:
        """Build knowledge graph from multiple ``text`` or ``pages`` document envelopes."""
        require_schema(schema)
        require_concurrency(extraction_concurrency, document_concurrency)
        validate_document_envelopes(documents)
        if extract_claims:
            self.extractor.require_claim_output_support()

        with run_scope() as batch_scope:
            batch_abort = asyncio.Event()

            async def _ingest_one(envelope: dict) -> dict:
                metadata = envelope.get("metadata") or {}
                doc_run_id = f"{batch_scope.id}:doc:{uuid4().hex}" if batch_scope.id else str(uuid4())
                try:
                    with run_scope(run_id=doc_run_id):
                        if "text" in envelope:
                            result = await self._ingest_text(
                                text=envelope["text"],
                                metadata=metadata,
                                schema=schema,
                                extraction_concurrency=extraction_concurrency,
                                max_gleanings=max_gleanings,
                                extract_claims=extract_claims,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                                chunk_unit=chunk_unit,
                                token_counter=token_counter,
                                token_encoding=token_encoding,
                                finalize=False,
                                batch_abort=batch_abort,
                            )
                        else:
                            result = await self._build_from_pages_envelope(
                                pages=envelope["pages"],
                                metadata=metadata,
                                schema=schema,
                                extraction_concurrency=extraction_concurrency,
                                max_gleanings=max_gleanings,
                                extract_claims=extract_claims,
                                window_size=window_size,
                                window_overlap=window_overlap,
                                finalize=False,
                                batch_abort=batch_abort,
                            )
                        attach_document_usage(self.llm, batch_scope.id, result)
                finally:
                    forget_document_usage(self.llm, doc_run_id)
                return result

            pending = iter(list(enumerate(documents)))
            results: list[dict | None] = [None] * len(documents)

            async def _document_worker() -> None:
                for position, envelope in pending:
                    if batch_abort.is_set():
                        return
                    try:
                        results[position] = await _ingest_one(envelope)
                    except BaseException:
                        batch_abort.set()
                        raise

            await self._run_workers(_document_worker, max(int(document_concurrency), 1))

            completed: list[dict] = []
            for result in results:
                if result is None:
                    raise RuntimeError("Document batch aborted before all documents completed")
                completed.append(result)
            validation = await self._finalize_graph()
            for result in completed:
                result["validation"] = validation
            return completed

    async def _build_from_pages_envelope(
        self,
        pages: list[str | dict],
        metadata: dict,
        *,
        schema: GraphSchema,
        extraction_concurrency: int,
        max_gleanings: int,
        extract_claims: bool,
        window_size: int,
        window_overlap: int,
        finalize: bool = True,
        batch_abort: asyncio.Event | None = None,
    ) -> dict:
        text = "\n\n".join(_page_text(page) for page in pages)
        document_id = make_document_id(text=text, metadata=metadata)
        text_hash = hash_text(text)
        logger.info(
            "graph build start from pages: document_id=%s pages=%s chars=%s window_size=%s window_overlap=%s",
            document_id, len(pages), len(text), window_size, window_overlap,
        )

        chunks = PageWindowBuilder(window_size=window_size, window_overlap=window_overlap).build_windows(
            pages=pages, document_id=document_id, metadata=metadata
        )
        if chunks:
            logger.info(
                "built page windows: document_id=%s chunks=%s first_page=%s last_page=%s",
                document_id, len(chunks), chunks[0].metadata.get("page_start"), chunks[-1].metadata.get("page_end"),
            )
        else:
            logger.info("built page windows: document_id=%s chunks=0", document_id)

        result = await self._build_from_chunks(
            document_id=document_id,
            text_hash=text_hash,
            chunks=chunks,
            metadata=metadata,
            schema=schema,
            extraction_concurrency=extraction_concurrency,
            max_gleanings=max_gleanings,
            extract_claims=extract_claims,
            finalize=finalize,
            batch_abort=batch_abort,
        )
        logger.info("graph build complete: document_id=%s", document_id)
        return result

    async def build_from_rows(
        self,
        rows: Iterable[dict],
        mapping: RowMapping,
        metadata: dict | None = None,
        *,
        extraction_schema: GraphSchema | None = None,
        extraction_concurrency: int = 5,
        max_gleanings: int = 1,
        finalize: bool = True,
    ) -> dict:
        """Build knowledge graph from structured rows (dicts) via a RowMapping."""
        require_concurrency(extraction_concurrency)
        mapping.validate()
        rows = [dict(row) for row in rows]
        file_doc_id = (
            metadata.default_document_id
            if isinstance(metadata, _FileMetadata) and not metadata.get("document_id")
            else None
        )
        metadata = metadata or {}
        mapping_schema = mapping.to_schema()
        llm_schema = extraction_schema or mapping_schema
        assembly_schema = build_assembly_schema(mapping_schema, llm_schema)

        with run_scope():
            text_hash = hash_rows(rows)
            document_id = file_doc_id or make_document_id_from_hash(text_hash=text_hash, metadata=metadata)
            logger.info("graph build start from rows: document_id=%s rows=%s", document_id, len(rows))

            chunks, extractions, llm_rows = rows_to_chunks_and_extractions(
                rows=rows, mapping=mapping, document_id=document_id
            )
            if llm_rows:
                await self._extract_text_columns(
                    chunks=chunks,
                    extractions=extractions,
                    llm_rows=llm_rows,
                    document_id=document_id,
                    schema=llm_schema,
                    extraction_concurrency=extraction_concurrency,
                    max_gleanings=max_gleanings,
                )

            extraction = await self._assemble_and_write(
                document_id=document_id,
                text_hash=text_hash,
                chunks=chunks,
                chunk_extractions=extractions,
                metadata=metadata,
                schema=assembly_schema,
                llm_rows_count=len(llm_rows),
            )
            result: dict[str, Any] = {"extraction": extraction}
            if finalize:
                result["validation"] = await self._finalize_graph()
            token_usage = usage_snapshot(self.llm)
            if token_usage is not None:
                result["token_usage"] = token_usage
            logger.info("graph build complete: document_id=%s", document_id)
            return result

    async def build_from_csv(
        self,
        path: str | Path,
        mapping: RowMapping,
        metadata: dict | None = None,
        *,
        encoding: str = "utf-8-sig",
        **row_kwargs: Any,
    ) -> dict:
        """Build knowledge graph from a CSV file via a RowMapping."""
        return await self.build_from_rows(
            iter_csv(path, encoding=encoding), mapping, file_metadata(path, metadata), **row_kwargs
        )

    async def build_from_excel(
        self,
        path: str | Path,
        mapping: RowMapping,
        metadata: dict | None = None,
        *,
        sheet: str | None = None,
        **row_kwargs: Any,
    ) -> dict:
        """Build knowledge graph from an Excel worksheet (requires openpyxl)."""
        with _open_excel_worksheet(path, sheet) as (worksheet_title, rows):
            materialized_rows = list(rows)
        return await self.build_from_rows(
            materialized_rows, mapping, file_metadata(path, metadata, worksheet_title), **row_kwargs
        )

    async def build_from_sql(
        self,
        connection: Any,
        query: str,
        mapping: RowMapping,
        metadata: dict | None = None,
        *,
        params: Any = None,
        **row_kwargs: Any,
    ) -> dict:
        """Build knowledge graph from a DB-API 2.0 query result via a RowMapping."""
        return await self.build_from_rows(
            iter_sql(connection, query, params=params), mapping, metadata, **row_kwargs
        )

    async def _extract_text_columns(
        self,
        chunks: list,
        extractions: dict,
        llm_rows: dict,
        *,
        document_id: str,
        schema: GraphSchema,
        extraction_concurrency: int,
        max_gleanings: int,
    ) -> None:
        pending_rows = [chunk for chunk in chunks if chunk.id in llm_rows]
        stopped = False
        row_source = iter(pending_rows)

        async def _extract_worker(bar) -> None:
            nonlocal stopped
            for chunk in row_source:
                if stopped:
                    return
                try:
                    validated, _ = await self._extract_chunk(chunk, document_id, schema, max_gleanings, False)
                except BaseException:
                    stopped = True
                    raise
                link_extracted_nodes_to_anchors(validated, extractions[chunk.id], llm_rows[chunk.id])
                bar.update(1)

        with tqdm_asyncio(total=len(pending_rows), desc="Extracting rows", disable=None) as bar:
            await self._run_workers(lambda: _extract_worker(bar), max(int(extraction_concurrency), 1))

    async def _extract_chunk(
        self, chunk, document_id: str, schema: GraphSchema, max_gleanings: int, extract_claims: bool
    ) -> tuple[GraphExtraction, list[ExtractedClaim]]:
        context = f"document={hash_text(document_id)[:16]} chunk={chunk.index + 1}"
        try:
            raw = await self.extractor.extract(text=chunk.text, schema=schema, max_gleanings=max_gleanings)
        except _ExtractionValidationError as error:
            raise ValueError(f"Validation failed ({context} field={error.path}: {error.reason})") from None
        except Exception as error:
            raise RuntimeError(f"Extraction failed ({context}): {extraction_diagnostic(error)}") from None

        try:
            validated = self.validator.validate(raw, schema)
        except ValueError as error:
            raise ValueError(format_chunk_validation_error(context, error)) from None
        except Exception:
            raise RuntimeError(f"Validation failed ({context})") from None

        claims = []
        if extract_claims and validated.nodes:
            try:
                claims = await self.extractor.extract_claims(
                    text=chunk.text, entity_ids=[node.id for node in validated.nodes], text_unit_id=chunk.id
                )
            except Exception as error:
                raise RuntimeError(
                    f"Claims extraction failed ({context}): {extraction_diagnostic(error)}"
                ) from None
        return validated, claims

    @staticmethod
    async def _run_workers(factory: Callable[[], Any], count: int) -> None:
        workers = [asyncio.create_task(factory()) for _ in range(count)]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    def _make_text_chunker(
        self,
        chunk_size: int,
        chunk_overlap: int,
        chunk_unit: str,
        token_counter: TokenCounter | None,
        token_encoding: str,
    ) -> TextChunker:
        if chunk_unit == "tokens" and token_counter is None:
            token_counter = TiktokenTokenCounter(model=token_encoding)
        return TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap, unit=chunk_unit, token_counter=token_counter)

    async def _build_from_chunks(
        self,
        document_id: str,
        text_hash: str,
        chunks: list,
        metadata: dict,
        *,
        schema: GraphSchema,
        extraction_concurrency: int,
        max_gleanings: int,
        extract_claims: bool,
        finalize: bool = True,
        batch_abort: asyncio.Event | None = None,
    ) -> dict:
        if extract_claims:
            self.extractor.require_claim_output_support()
        extraction = await self._extract_and_write_chunks(
            document_id=document_id,
            text_hash=text_hash,
            chunks=chunks,
            metadata=metadata,
            schema=schema,
            extraction_concurrency=extraction_concurrency,
            max_gleanings=max_gleanings,
            extract_claims=extract_claims,
            batch_abort=batch_abort,
        )
        result = {"extraction": extraction}
        if finalize:
            result["validation"] = await self._finalize_graph()
        return result

    async def _finalize_graph(self) -> dict:
        logger.info("backfilling missing entity descriptions")
        await self._backfill_descriptions()

        resolution = None
        if self.perform_entity_resolution:
            logger.info("resolving duplicate entities")
            resolution = await self._resolve_entities()

        if self.summarize_descriptions:
            summarizer = DescriptionSummarizer(
                self.llm,
                self.graph_store,
                self.graph_name,
                concurrency=self.summarization_concurrency,
                prompt_builder=self.prompt_builder,
            )
            await summarizer.summarize_entities(limit=self.summarization_limit)
            await summarizer.summarize_relationships(limit=self.summarization_limit)

        if self.embed_entity_nodes:
            await self._embed_entities()
        if self.embed_chunk_nodes:
            await self._embed_chunks()

        logger.info("validating graph build")
        validation = await self._validate_graph_build()
        tqdm_asyncio.write(format_finalize_summary(resolution, validation, usage_snapshot(self.llm)))
        return validation

    async def _assemble_and_write(
        self,
        *,
        document_id: str,
        text_hash: str,
        chunks: list,
        chunk_extractions: dict,
        metadata: dict,
        schema: GraphSchema,
        chunk_claims: dict | None = None,
        llm_rows_count: int | None = None,
    ) -> dict:
        graph_document = self.assembler.assemble(
            document_id=document_id,
            text_hash=text_hash,
            chunks=chunks,
            chunk_extractions=chunk_extractions,
            metadata=metadata,
            graph_name=self.graph_name,
            identity_properties=identity_properties(schema),
            schema=schema,
            conflict_properties=self.entity_resolution_conflict_properties,
            chunk_claims=chunk_claims or None,
        )
        write_stats = await asyncio.to_thread(self.graph_writer.write_graph_document, graph_document)
        store_label = graph_store_name(self.graph_store)
        if llm_rows_count is not None:
            logger.info(
                "write complete to %s: %s entities, %s relationships",
                store_label, write_stats.get("entities"), write_stats.get("relationships"),
            )
        else:
            logger.info(
                "write complete to %s: %s entities, %s relationships, %s claims",
                store_label, write_stats.get("entities"), write_stats.get("relationships"), write_stats.get("claims", 0),
            )
        summary: dict[str, Any] = {
            "document_id": document_id,
            "chunks": len(chunks),
            "write_stats": write_stats,
            "assembly_review_groups": graph_document.assembly_review_groups,
        }
        if llm_rows_count is not None:
            summary["llm_rows"] = llm_rows_count
        return summary

    async def _extract_and_write_chunks(
        self,
        document_id: str,
        text_hash: str,
        chunks: list,
        metadata: dict,
        *,
        schema: GraphSchema,
        extraction_concurrency: int,
        max_gleanings: int,
        extract_claims: bool,
        batch_abort: asyncio.Event | None = None,
    ) -> dict:
        chunk_extractions = {}
        chunk_claims = {}
        total = len(chunks)
        logger.info("extraction start: document_id=%s chunks=%s concurrency=%s", document_id, total, extraction_concurrency)

        stopped = False
        node_total = rel_total = 0
        pending = iter(chunks)

        async def _extract_worker(bar) -> None:
            nonlocal stopped, node_total, rel_total
            for chunk in pending:
                if stopped:
                    return
                try:
                    validated, claims = await self._extract_chunk(chunk, document_id, schema, max_gleanings, extract_claims)
                except BaseException:
                    stopped = True
                    if batch_abort is not None:
                        batch_abort.set()
                    raise
                chunk_extractions[chunk.id] = validated
                node_total += len(validated.nodes)
                rel_total += len(validated.relationships)
                if claims:
                    chunk_claims[chunk.id] = claims
                bar.set_postfix(entities=node_total, relationships=rel_total)
                bar.update(1)

        with tqdm_asyncio(total=total, desc="Extracting", disable=None) as bar:
            await self._run_workers(lambda: _extract_worker(bar), max(int(extraction_concurrency), 1))

        tqdm_asyncio.write(
            f"extraction complete: {len(chunk_extractions)}/{total} succeeded, 0/{total} failed "
            f"({node_total} entities, {rel_total} relationships extracted)"
        )
        total_claims = sum(len(c) for c in chunk_claims.values())
        if total_claims:
            logger.info("total claims extracted: %s", total_claims)

        return await self._assemble_and_write(
            document_id=document_id,
            text_hash=text_hash,
            chunks=chunks,
            chunk_extractions=chunk_extractions,
            metadata=metadata,
            schema=schema,
            chunk_claims=chunk_claims,
        )

    async def _backfill_descriptions(self) -> None:
        await asyncio.to_thread(self.graph_store.backfill_descriptions, self.graph_name)

    async def _resolve_entities(self) -> dict | None:
        try:
            resolver = self.entity_resolver or create_entity_resolver(self.graph_store)
            result = await resolver.resolve(
                graph_name=self.graph_name,
                strategy=self.entity_resolution_strategy,
                aliases=self.entity_resolution_aliases,
                embedder=self.embedder,
                llm=self.llm,
                llm_guidance=self.entity_resolution_llm_guidance,
                allow_ai_auto_merge=self.allow_ai_auto_merge,
                context_properties=self.entity_resolution_context_properties,
                conflict_properties=self.entity_resolution_conflict_properties,
                context_mode=self.entity_resolution_context_mode,
            )
            if isinstance(result, dict) and not result.get("skipped"):
                for rg in result.get("review_groups", []):
                    logger.debug(
                        "review group: names=%s scores=%s decision=%s",
                        rg.get("names"), rg.get("scores"), rg.get("decision"),
                    )
            return result if isinstance(result, dict) else None
        except Exception as error:
            logger.error("entity resolution failed: %s", error)
            if self.fail_on_resolution_error:
                raise
            return None

    async def _embed_entities(self, *, require_complete: bool = False) -> None:
        embedder = EntityEmbedder(self.graph_store, self.embedder, graph_name=self.graph_name)
        strict = require_complete or self.fail_on_embedding_error
        try:
            await embedder.embed_entities()
            if strict and await asyncio.to_thread(
                self.graph_store.get_unembedded_entities,
                graph_name=self.graph_name,
                limit=1,
                model_fingerprint=embedder.model_fingerprint,
            ):
                raise RuntimeError("Entity embedding incomplete: unembedded entities remain in the configured graph.")
        except Exception as error:
            logger.error("entity embedding failed: %s", error)
            if strict:
                raise

    async def _embed_chunks(self) -> None:
        embedder = ChunkEmbedder(self.graph_store, self.embedder, graph_name=self.graph_name)
        try:
            await embedder.embed_chunks()
        except Exception as error:
            logger.error("chunk embedding failed: %s", error)

    async def complete_embeddings(self) -> None:
        """Generate missing or stale entity vectors in ``self.graph_name`` and fail if incomplete."""
        await self._embed_entities(require_complete=True)

    async def _validate_graph_build(self) -> dict:
        return await asyncio.to_thread(self.graph_store.validate_graph_build, self.graph_name)
