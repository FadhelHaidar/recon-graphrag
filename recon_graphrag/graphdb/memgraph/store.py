"""Memgraph graph store backend."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, LiteralString, Optional, cast

if TYPE_CHECKING:
    import neo4j

from recon_graphrag.entity_text import entity_embedding_fingerprint, text_fingerprint
from recon_graphrag.extraction.types import GraphDocument
from recon_graphrag.graphdb.cypher import (
    cypher_string_literal,
    escape_cypher_identifier,
)
from recon_graphrag.graphdb.memgraph.index_manager import IndexManager
from recon_graphrag.graphdb.store_base import (
    _COMMUNITY_REPORT_SEARCH_EXPANSION_CAP,
    _ENTITY_SEARCH_EXPANSION_CAP,
    _SEARCH_RETRY_ERRORS,
    BaseGraphStore,
    TransactionExecutor,
    _dedupe_search_rows,
    _should_expand_search,
    _unique_search_row_count,
)
from recon_graphrag.models.types import IndexConfig
from recon_graphrag.pipelines.writer import CypherGraphWriter

logger = logging.getLogger(__name__)


def _is_missing_text_search(error: Exception) -> bool:
    message = str(error).lower()
    return "text_search.search" in message or "tantivy error" in message


def _escape_tantivy_term(value: str) -> str:
    return re.sub(r'([+\-&|!(){}\[\]^"~*?:\\/])', r"\\\1", value)


def _format_tantivy_query(query_text: str) -> str:
    """Format user text as a Tantivy query for Memgraph text indexes."""
    phrases = [
        match.replace("\\", "\\\\").replace('"', '\\"').strip()
        for match in re.findall(r'"([^"]+)"', query_text)
        if match.strip()
    ]
    without_phrases = re.sub(r'"[^"]+"', " ", query_text)
    tokens = [
        _escape_tantivy_term(token)
        for token in re.findall(r"[A-Za-z0-9_]+", without_phrases)
    ]

    parts = [f'"{phrase}"' for phrase in phrases]
    parts.extend(f'"{token}"' for token in tokens)
    if parts:
        return " OR ".join(parts)

    escaped = query_text.replace("\\", "\\\\").replace('"', '\\"').strip()
    return f'"{escaped}"'


class MemgraphGraphStore(BaseGraphStore):
    """Memgraph backend backed by a Bolt-compatible driver (e.g., neo4j.Driver)."""

    def __init__(
        self,
        driver: neo4j.Driver,
        database: Optional[str] = None,  # noqa: UP045 - public signature compatibility
    ):
        self._driver = driver
        self._database = database

    @property
    def driver(self) -> neo4j.Driver:
        """Return the underlying driver for advanced Memgraph integrations.

        This is NOT part of the GraphStore protocol; it is Memgraph-specific.
        """
        return self._driver

    def execute_query(
        self, query: str, parameters: Optional[dict] = None  # noqa: UP045 - public signature compatibility
    ) -> list[dict]:
        with self._driver.session(
            database=self._database,
        ) as session:
            # Driver typing narrows to LiteralString; built queries are
            # parameterized with escaped identifiers only (trusted code).
            result = session.run(cast(LiteralString, query), parameters or {})
            return [dict(record) for record in result]

    @contextmanager
    def _transaction(self) -> Iterator[TransactionExecutor]:
        """Yield an executor on one transaction: commit, or roll back on error."""
        with self._driver.session(database=self._database) as session:
            transaction = session.begin_transaction()
            try:
                yield TransactionExecutor(transaction)
            except BaseException:
                transaction.rollback()
                raise
            else:
                transaction.commit()

    def write_graph_document(self, graph_document: GraphDocument) -> dict:
        writer = CypherGraphWriter(self)
        return writer.write_graph_document(graph_document)

    def create_indexes(
        self, config: Optional[IndexConfig] = None, embedding_dim: int = 1536  # noqa: UP045 - public signature compatibility
    ) -> None:
        mgr = IndexManager(self, embedding_dim=embedding_dim, index_config=config)
        mgr.create_indexes()

    def drop_indexes(self, config: Optional[IndexConfig] = None) -> None:  # noqa: UP045 - public signature compatibility
        mgr = IndexManager(self, index_config=config)
        mgr._drop_indexes()

    async def resolve_entities_exact(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
    ) -> dict:
        from recon_graphrag.graphdb.memgraph.entity_resolution import (
            _MemgraphEntityResolver,
        )

        resolver = _MemgraphEntityResolver(self)
        return await resolver.resolve_exact(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
        )

    async def resolve_entities_normalized(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
        *,
        conflict_properties: dict[str, list[str]] | list[str] | None = None,
    ) -> dict:
        from recon_graphrag.graphdb.memgraph.entity_resolution import (
            _MemgraphEntityResolver,
        )

        resolver = _MemgraphEntityResolver(self)
        return await resolver.resolve_normalized(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
            conflict_properties=conflict_properties,
        )

    async def resolve_entities_fuzzy(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
        merge_threshold: float = 95.0,
        review_threshold: float = 85.0,
        max_candidates_per_entity: int = 20,
    ) -> dict:
        from recon_graphrag.graphdb.memgraph.entity_resolution import (
            _MemgraphEntityResolver,
        )

        resolver = _MemgraphEntityResolver(self)
        return await resolver.resolve_fuzzy(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
            merge_threshold=merge_threshold,
            review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity,
        )

    async def resolve_entities_hybrid(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
        merge_threshold: float = 95.0,
        review_threshold: float = 85.0,
        max_candidates_per_entity: int = 20,
        aliases: Optional[dict] = None,  # noqa: UP045 - public signature compatibility
        embedder=None,
        llm=None,
        llm_guidance: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        allow_ai_auto_merge: bool = False,
        context_properties: Optional[dict[str, list[str]] | list[str]] = None,  # noqa: UP045 - public signature compatibility
        conflict_properties: Optional[dict[str, list[str]] | list[str]] = None,  # noqa: UP045 - public signature compatibility
        context_mode: str = "safe_defaults",
    ) -> dict:
        from recon_graphrag.graphdb.memgraph.entity_resolution import (
            _MemgraphEntityResolver,
        )

        resolver = _MemgraphEntityResolver(self)
        return await resolver.resolve_hybrid(
            graph_name=graph_name,
            resolve_property=resolve_property,
            dry_run=dry_run,
            merge_threshold=merge_threshold,
            review_threshold=review_threshold,
            max_candidates_per_entity=max_candidates_per_entity,
            aliases=aliases,
            embedder=embedder,
            llm=llm,
            llm_guidance=llm_guidance,
            allow_ai_auto_merge=allow_ai_auto_merge,
            context_properties=context_properties,
            conflict_properties=conflict_properties,
            context_mode=context_mode,
        )

    def create_vector_index(
        self,
        name: str,
        label: str,
        embedding_property: str,
        dimensions: int,
        similarity_fn: str = "cosine",
    ) -> None:
        metric = "cos" if similarity_fn == "cosine" else similarity_fn
        query = f"""
        CREATE VECTOR INDEX {escape_cypher_identifier(name)}
        ON :{escape_cypher_identifier(label)}({escape_cypher_identifier(embedding_property)})
        WITH CONFIG {{
          dimension: {int(dimensions)},
          capacity: 10000,
          metric: {cypher_string_literal(metric)}
        }}
        """
        try:
            self.execute_query(query)
        except Exception as exc:
            if "already exists" not in str(exc).lower():
                raise

    def create_fulltext_index(
        self,
        name: str,
        label: str,
        node_properties: list[str],
    ) -> None:
        if node_properties:
            props = ", ".join(
                escape_cypher_identifier(prop) for prop in node_properties
            )
            query = f"""
            CREATE TEXT INDEX {escape_cypher_identifier(name)}
            ON :{escape_cypher_identifier(label)}({props})
            """
        else:
            query = f"""
            CREATE TEXT INDEX {escape_cypher_identifier(name)}
            ON :{escape_cypher_identifier(label)}
            """
        try:
            self.execute_query(query)
        except Exception as exc:
            if "already exists" not in str(exc).lower():
                raise

    def upsert_vectors(
        self,
        node_ids: list[str],
        embedding_property: str,
        vectors: list[list[float]],
        *,
        content_fingerprints: list[str] | None = None,
        model_fingerprint: str | None = None,
    ) -> None:
        """Batch upsert vector embeddings onto nodes matched by id()."""
        if len(node_ids) != len(vectors):
            raise ValueError("node_ids and vectors must have the same length")
        if content_fingerprints is not None and len(content_fingerprints) != len(node_ids):
            raise ValueError("node_ids and content_fingerprints must have the same length")
        if not node_ids:
            return

        rows = [
            {
                "id": node_id,
                "vector": vector,
                "content_fingerprint": fingerprint,
            }
            for node_id, vector, fingerprint in zip(
                node_ids,
                vectors,
                content_fingerprints or [None] * len(node_ids),
            )
        ]
        # NULL expected input also occurs after summarization; validate its text
        # and compare the snapshot again in the write, not just in this read.
        if content_fingerprints is not None:
            legacy_inputs = self.execute_query(
                """
                MATCH (n)
                WHERE id(n) IN [nid IN $node_ids | toInteger(nid)]
                  AND n.embedding_input_fingerprint IS NULL
                RETURN id(n) AS id, labels(n) AS labels,
                       n.name AS name, n.description AS description,
                       n.text AS text, n.type AS type
                """,
                {"node_ids": node_ids},
            )
            snapshots = {node["id"]: node for node in legacy_inputs}
            for row in rows:
                snapshot = snapshots.get(row["id"])
                if snapshot is None and isinstance(row["id"], str):
                    try:
                        snapshot = snapshots.get(int(row["id"]))
                    except ValueError:
                        snapshot = None
                if snapshot is None:
                    continue
                # Chunks carry text, not an entity name/description pair: certify
                # a legacy chunk vector against the text it was built from. The
                # label decides, because an entity may keep its own ``text``.
                if "Chunk" in snapshot["labels"]:
                    legacy_text = snapshot.get("text")
                    if legacy_text is not None and (
                        text_fingerprint(legacy_text) == row["content_fingerprint"]
                    ):
                        row["legacy_chunk_text"] = legacy_text
                    continue
                if entity_embedding_fingerprint(
                    labels=snapshot["labels"],
                    name=snapshot["name"],
                    description=snapshot["description"],
                    entity_type=snapshot.get("type"),
                ) == row["content_fingerprint"]:
                    row["legacy_input"] = snapshot

        self.execute_query(
            f"""
            UNWIND $rows AS row
            MATCH (n)
            WHERE id(n) = toInteger(row.id)
              AND (row.content_fingerprint IS NULL
                   OR n.embedding_input_fingerprint = row.content_fingerprint
                   OR (n.embedding_input_fingerprint IS NULL
                       AND row.legacy_input IS NOT NULL
                       AND labels(n) = row.legacy_input.labels
                       AND (n.type = row.legacy_input.type
                            OR (n.type IS NULL AND row.legacy_input.type IS NULL))
                       AND (n.name = row.legacy_input.name
                            OR (n.name IS NULL AND row.legacy_input.name IS NULL))
                       AND (n.description = row.legacy_input.description
                            OR (n.description IS NULL AND row.legacy_input.description IS NULL)))
                   OR (n.embedding_input_fingerprint IS NULL
                       AND row.legacy_chunk_text IS NOT NULL
                       AND n.text = row.legacy_chunk_text))
            SET n.{escape_cypher_identifier(embedding_property)} = row.vector,
                n.embedding_content_fingerprint = row.content_fingerprint,
                n.embedding_input_fingerprint = coalesce(n.embedding_input_fingerprint, row.content_fingerprint),
                n.embedding_model_fingerprint = $model_fingerprint
            RETURN count(n) AS updated_count
            """,
            {"rows": rows, "model_fingerprint": model_fingerprint},
        )

    def vector_search(
        self,
        index_name: str,
        query_vector: list[float],
        k: int,
        label: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        filters: Optional[dict] = None,  # noqa: UP045 - public signature compatibility
    ) -> list[dict]:
        filters = filters or {}
        overfetch_k = max(k * 5, k) if label or filters.get("graph_name") else k
        conditions: list[str] = []
        if label:
            conditions.append(f"node:{escape_cypher_identifier(label)}")
        if filters.get("graph_name") is not None:
            conditions.append("node.graph_name = $graph_name")
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
        CALL vector_search.search({cypher_string_literal(index_name)}, $k, $query_vector)
        YIELD node, similarity
        {where_clause}
        RETURN id(node) AS id, similarity AS score
        ORDER BY similarity DESC
        LIMIT $top_k
        """
        params = {
            "k": overfetch_k,
            "top_k": k,
            "query_vector": query_vector,
            "graph_name": filters.get("graph_name"),
        }
        first_rows = self.execute_query(query, params)
        if not _should_expand_search(
            first_rows,
            target=k,
            initial_width=overfetch_k,
            cap=_ENTITY_SEARCH_EXPANSION_CAP,
            key_fields=("id",),
            graph_scoped=filters.get("graph_name") is not None,
        ):
            return first_rows

        logger.debug(
            "Memgraph entity vector search expanding index=%s target=%d "
            "initial_width=%d scoped_matches=%d",
            index_name,
            k,
            overfetch_k,
            _unique_search_row_count(first_rows, ("id",)),
        )
        try:
            wider_rows = self.execute_query(
                query,
                {
                    **params,
                    "k": _ENTITY_SEARCH_EXPANSION_CAP,
                    "top_k": _ENTITY_SEARCH_EXPANSION_CAP,
                },
            )
        except _SEARCH_RETRY_ERRORS:
            if first_rows:
                logger.warning(
                    "Memgraph entity vector search retry failed index=%s; "
                    "returning %d first-round rows",
                    index_name,
                    len(first_rows),
                    exc_info=True,
                )
                return first_rows
            raise

        ranked = _dedupe_search_rows(wider_rows, ("id",))
        logger.debug(
            "Memgraph entity vector search expanded index=%s scoped_matches=%d",
            index_name,
            len(ranked),
        )
        return ranked[:k]

    def keyword_search(
        self,
        index_name: str,
        query_text: str,
        k: int,
        label: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        filters: Optional[dict] = None,  # noqa: UP045 - public signature compatibility
    ) -> list[dict]:
        formatted_query = _format_tantivy_query(query_text)
        filters = filters or {}
        overfetch_k = max(k * 5, k) if label or filters.get("graph_name") else k
        conditions: list[str] = []
        if label:
            conditions.append(f"node:{escape_cypher_identifier(label)}")
        if filters.get("graph_name") is not None:
            conditions.append("node.graph_name = $graph_name")
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
        CALL text_search.search({cypher_string_literal(index_name)}, $query_text, $k)
        YIELD node, score
        {where_clause}
        RETURN id(node) AS id, score
        ORDER BY score DESC
        LIMIT $top_k
        """
        params = {
            "query_text": formatted_query,
            "k": overfetch_k,
            "top_k": k,
            "graph_name": filters.get("graph_name"),
        }
        try:
            first_rows = self.execute_query(query, params)
        except Exception as exc:
            if _is_missing_text_search(exc):
                return []
            raise

        if not _should_expand_search(
            first_rows,
            target=k,
            initial_width=overfetch_k,
            cap=_ENTITY_SEARCH_EXPANSION_CAP,
            key_fields=("id",),
            graph_scoped=filters.get("graph_name") is not None,
        ):
            return first_rows

        logger.debug(
            "Memgraph entity keyword search expanding index=%s target=%d "
            "initial_width=%d scoped_matches=%d",
            index_name,
            k,
            overfetch_k,
            _unique_search_row_count(first_rows, ("id",)),
        )
        try:
            wider_rows = self.execute_query(
                query,
                {
                    **params,
                    "k": _ENTITY_SEARCH_EXPANSION_CAP,
                    "top_k": _ENTITY_SEARCH_EXPANSION_CAP,
                },
            )
        except _SEARCH_RETRY_ERRORS as exc:
            if first_rows:
                logger.warning(
                    "Memgraph entity keyword search retry failed index=%s; "
                    "returning %d first-round rows",
                    index_name,
                    len(first_rows),
                    exc_info=True,
                )
                return first_rows
            if _is_missing_text_search(exc):
                return []
            raise

        ranked = _dedupe_search_rows(wider_rows, ("id",))
        logger.debug(
            "Memgraph entity keyword search expanded index=%s scoped_matches=%d",
            index_name,
            len(ranked),
        )
        return ranked[:k]

    def fetch_entity_context(
        self,
        matches: list[dict],
        retrieval_query: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        query_params: Optional[dict] = None,  # noqa: UP045 - public signature compatibility
        mode: str = "local",
        graph_name: str | None = None,
    ) -> list[dict]:
        from recon_graphrag.retrieval._queries import set_retrieval_limit_defaults
        from recon_graphrag.retrieval.memgraph.queries import (
            DEFAULT_DRIFT_RETRIEVAL_QUERY,
            DEFAULT_LOCAL_RETRIEVAL_QUERY,
            DRIFT_RETRIEVAL_QUERY_RANKED_SOURCES,
            LOCAL_RETRIEVAL_QUERY_RANKED_SOURCES,
        )

        # A query vector switches source-chunk selection from id order to
        # relevance ranking; without one the previous behavior is unchanged.
        rank_sources = bool((query_params or {}).get("query_vector"))

        if retrieval_query is None:
            if mode == "drift":
                retrieval_query = (
                    DRIFT_RETRIEVAL_QUERY_RANKED_SOURCES
                    if rank_sources
                    else DEFAULT_DRIFT_RETRIEVAL_QUERY
                )
            elif mode == "local":
                retrieval_query = (
                    LOCAL_RETRIEVAL_QUERY_RANKED_SOURCES
                    if rank_sources
                    else DEFAULT_LOCAL_RETRIEVAL_QUERY
                )
            else:
                raise ValueError(f"mode must be 'local' or 'drift', got {mode!r}")

        query = f"""
        UNWIND $matches AS match
        MATCH (node)
        WHERE id(node) = toInteger(match.id)
          AND ($graph_name IS NULL OR node.graph_name = $graph_name)
        WITH node, match.score AS score
        {retrieval_query}
        """
        parameters = {"matches": matches, "graph_name": graph_name}
        if query_params:
            for key, value in query_params.items():
                parameters.setdefault(key, value)
        set_retrieval_limit_defaults(parameters)
        return self.execute_query(query, parameters)

    def vector_search_community_reports(
        self,
        query_vector: list[float],
        graph_name: str,
        top_k: int = 3,
        level: int | None = None,
    ) -> list[dict]:
        """Search Memgraph report vectors with graph/level filtering."""
        index_name = cypher_string_literal("community-report-embeddings")
        query = f"""
        CALL vector_search.search({index_name}, $candidate_k, $query_vector)
        YIELD node AS c, similarity
        WHERE c:Community
          AND c.graph_name = $graph_name
          AND ($level IS NULL OR c.level = $level)
        RETURN c.id AS id,
               c.level AS level,
               c.report_text AS report_text,
               coalesce(c.report_json, '') AS report_json,
               c.rating AS rating,
               similarity AS score
        ORDER BY similarity DESC
        LIMIT $top_k
        """
        initial_width = max(top_k * 5, top_k)
        params = {
            "candidate_k": initial_width,
            "top_k": top_k,
            "query_vector": query_vector,
            "graph_name": graph_name,
            "level": level,
        }
        first_rows = self.execute_query(query, params)
        if not _should_expand_search(
            first_rows,
            target=top_k,
            initial_width=initial_width,
            cap=_COMMUNITY_REPORT_SEARCH_EXPANSION_CAP,
            key_fields=("id", "level"),
            graph_scoped=graph_name is not None,
        ):
            return first_rows

        logger.debug(
            "Memgraph community report search expanding graph=%s level=%s "
            "target=%d initial_width=%d scoped_matches=%d",
            graph_name,
            level,
            top_k,
            initial_width,
            _unique_search_row_count(first_rows, ("id", "level")),
        )
        try:
            wider_rows = self.execute_query(
                query,
                {
                    **params,
                    "candidate_k": _COMMUNITY_REPORT_SEARCH_EXPANSION_CAP,
                    "top_k": _COMMUNITY_REPORT_SEARCH_EXPANSION_CAP,
                },
            )
        except _SEARCH_RETRY_ERRORS:
            if first_rows:
                logger.warning(
                    "Memgraph community report search retry failed graph=%s "
                    "level=%s; returning %d first-round rows",
                    graph_name,
                    level,
                    len(first_rows),
                    exc_info=True,
                )
                return first_rows
            raise

        ranked = _dedupe_search_rows(wider_rows, ("id", "level"))
        logger.debug(
            "Memgraph community report search expanded graph=%s level=%s "
            "scoped_matches=%d",
            graph_name,
            level,
            len(ranked),
        )
        return ranked[:top_k]

    def detect_communities(
        self,
        graph_name: str = "entity-graph",
        relationship_types: Optional[list[str]] = None,  # noqa: UP045 - public signature compatibility
        max_levels: int = 3,
        gamma: float = 1.0,
        theta: float = 0.01,
        tolerance: float = 1e-4,
        relationship_weight_property: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        random_seed: Optional[int] = 42,  # noqa: UP045 - public signature compatibility
        entity_label: str = "__Entity__",
        community_label: str = "Community",
    ) -> list[dict]:
        stats, _ = self._detect_communities_with_generation(
            graph_name=graph_name,
            relationship_types=relationship_types,
            max_levels=max_levels,
            gamma=gamma,
            theta=theta,
            tolerance=tolerance,
            relationship_weight_property=relationship_weight_property,
            random_seed=random_seed,
            entity_label=entity_label,
            community_label=community_label,
        )
        return stats

    def _detect_communities_with_generation(
        self,
        graph_name: str = "entity-graph",
        relationship_types: Optional[list[str]] = None,  # noqa: UP045 - public signature compatibility
        max_levels: int = 3,
        gamma: float = 1.0,
        theta: float = 0.01,
        tolerance: float = 1e-4,
        relationship_weight_property: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        random_seed: Optional[int] = 42,  # noqa: UP045 - public signature compatibility
        entity_label: str = "__Entity__",
        community_label: str = "Community",
    ) -> tuple[list[dict], str]:
        """Detect communities and return the stats with this invocation's token."""
        from recon_graphrag.communities.memgraph.detection import CommunityDetector

        detector = CommunityDetector(
            self,
            relationship_types=relationship_types,
            max_levels=max_levels,
            gamma=gamma,
            theta=theta,
            tolerance=tolerance,
            graph_name=graph_name,
            relationship_weight_property=relationship_weight_property,
            random_seed=random_seed,
            entity_label=entity_label,
            community_label=community_label,
        )
        return detector._detect_with_generation()

    def get_unembedded_entities(
        self, graph_name: str, limit: int = 500, model_fingerprint: str | None = None,
        *, exclude_ids: list[str | int] | None = None,
    ) -> list[dict]:
        query = """
        MATCH (e:__Entity__ {graph_name: $graph_name})
        WHERE NOT (id(e) IN $exclude_ids)
          AND (e.embedding IS NULL
           OR coalesce(e.embedding_content_fingerprint, '')
              <> coalesce(e.embedding_input_fingerprint, '')
           OR ($model_fingerprint IS NOT NULL
               AND coalesce(e.embedding_model_fingerprint, '') <> $model_fingerprint))
        RETURN id(e) AS id, labels(e) AS labels,
               e.type AS type,
               e.name AS name,
               CASE WHEN e.description IS NOT NULL THEN e.description ELSE '' END AS description,
               e.embedding_content_fingerprint AS embedding_content_fingerprint,
               e.embedding_model_fingerprint AS embedding_model_fingerprint
        LIMIT $limit
        """
        return self.execute_query(
            query,
            {
                "graph_name": graph_name,
                "limit": limit,
                "model_fingerprint": model_fingerprint,
                "exclude_ids": exclude_ids or [],
            },
        )

    def get_unembedded_chunks(
        self, graph_name: str, limit: int = 500, model_fingerprint: str | None = None
    ) -> list[dict]:
        query = """
        MATCH (c:Chunk {graph_name: $graph_name})
        WHERE c.text IS NOT NULL
          AND (c.embedding IS NULL
               OR ($model_fingerprint IS NOT NULL
                   AND coalesce(c.embedding_model_fingerprint, '') <> $model_fingerprint)
               OR c.embedding_content_fingerprint IS NULL
               OR (c.embedding_input_fingerprint IS NOT NULL
                   AND c.embedding_content_fingerprint <> c.embedding_input_fingerprint))
        RETURN id(c) AS id,
               c.id AS chunk_id,
               c.text AS text
        LIMIT $limit
        """
        return self.execute_query(
            query,
            {
                "graph_name": graph_name,
                "limit": limit,
                "model_fingerprint": model_fingerprint,
            },
        )

    def _get_unembedded_chunks_excluding(
        self,
        graph_name: str,
        limit: int = 500,
        model_fingerprint: str | None = None,
        *,
        exclude_ids: list[str | int] | None = None,
    ) -> list[dict]:
        query = """
        MATCH (c:Chunk {graph_name: $graph_name})
        WHERE NOT (id(c) IN $exclude_ids)
          AND c.text IS NOT NULL
          AND (c.embedding IS NULL
               OR ($model_fingerprint IS NOT NULL
                   AND coalesce(c.embedding_model_fingerprint, '') <> $model_fingerprint)
               OR c.embedding_content_fingerprint IS NULL
               OR (c.embedding_input_fingerprint IS NOT NULL
                   AND c.embedding_content_fingerprint <> c.embedding_input_fingerprint))
        RETURN id(c) AS id,
               c.id AS chunk_id,
               c.text AS text
        LIMIT $limit
        """
        return self.execute_query(
            query,
            {
                "graph_name": graph_name,
                "limit": limit,
                "model_fingerprint": model_fingerprint,
                "exclude_ids": exclude_ids or [],
            },
        )

    def get_entities_needing_summary(
        self, graph_name: str, limit: int = 500
    ) -> list[dict]:
        query = """
        MATCH (e:__Entity__ {graph_name: $graph_name})
        WHERE coalesce(e.description_summary_status, '') <> 'success'
          AND size(coalesce(e.descriptions, [])) > 0
        RETURN id(e) AS id,
               e.id AS entity_id,
               coalesce(e.name, e.title, e.id) AS name,
               coalesce(e.type, head([l IN labels(e) WHERE l <> '__Entity__']), 'Entity') AS type,
               e.descriptions AS descriptions,
               properties(e) AS props
        LIMIT $limit
        """
        return self.execute_query(query, {"graph_name": graph_name, "limit": limit})

    def get_relationships_needing_summary(
        self, graph_name: str, limit: int = 500
    ) -> list[dict]:
        query = """
        MATCH (source:__Entity__)-[r]->(target:__Entity__)
        WHERE r.graph_name = $graph_name
          AND coalesce(r.description_summary_status, '') <> 'success'
          AND size(coalesce(r.descriptions, [])) > 0
        RETURN id(r) AS id,
               r.id AS rel_id,
               coalesce(source.human_readable_id, source.canonical_key, source.id) AS source_id,
               coalesce(target.human_readable_id, target.canonical_key, target.id) AS target_id,
               type(r) AS type,
               r.descriptions AS descriptions
        LIMIT $limit
        """
        return self.execute_query(query, {"graph_name": graph_name, "limit": limit})

    def persist_entity_summaries(
        self, graph_name: str, summaries: list[dict]
    ) -> None:
        if not summaries:
            return
        query = """
        UNWIND $summaries AS row
        MATCH (e:__Entity__ {graph_name: $graph_name})
        WHERE id(e) = row.id
        SET e.descriptions = row.descriptions,
            e.description_summary_status = row.description_summary_status,
            e.description_input_fingerprint = row.description_input_fingerprint,
            e.description_summary_updated = row.description_summary_updated,
            e.description_summary_error = row.description_summary_error,
            e.description = CASE
                WHEN row.description IS NULL THEN e.description
                ELSE row.description
            END,
            e.embedding = CASE
                WHEN row.description IS NULL THEN e.embedding
                ELSE NULL
            END,
            e.embedding_content_fingerprint = CASE
                WHEN row.description IS NULL THEN e.embedding_content_fingerprint
                ELSE NULL
            END,
            e.embedding_input_fingerprint = CASE
                WHEN row.description IS NULL THEN e.embedding_input_fingerprint
                ELSE NULL
            END
        """
        self.execute_query(query, {"graph_name": graph_name, "summaries": summaries})

    def persist_relationship_summaries(
        self, graph_name: str, summaries: list[dict]
    ) -> None:
        if not summaries:
            return
        query = """
        UNWIND $summaries AS row
        MATCH ()-[r]->()
        WHERE r.graph_name = $graph_name AND id(r) = row.id
        SET r.descriptions = row.descriptions,
            r.description_summary_status = row.description_summary_status,
            r.description_input_fingerprint = row.description_input_fingerprint,
            r.description_summary_updated = row.description_summary_updated,
            r.description_summary_error = row.description_summary_error,
            r.description = CASE
                WHEN row.description IS NULL THEN r.description
                ELSE row.description
            END
        """
        self.execute_query(query, {"graph_name": graph_name, "summaries": summaries})

    def get_community_ranked_context(
        self,
        graph_name: str,
        community_id: str,
        level: int = 0,
    ) -> list[dict]:
        from recon_graphrag.retrieval.memgraph.queries import (
            COMMUNITY_RANKED_CONTEXT_QUERY,
        )

        return self.execute_query(
            COMMUNITY_RANKED_CONTEXT_QUERY,
            {"graph_name": graph_name, "cid": community_id, "level": level},
        )

    def fetch_community_member_graph(
        self,
        graph_name: str,
        community_id: str,
        level: int,
        member_limit: int = 25,
    ) -> list[dict]:
        from recon_graphrag.retrieval.memgraph.queries import (
            COMMUNITY_MEMBER_GRAPH_QUERY,
        )

        return self.execute_query(
            COMMUNITY_MEMBER_GRAPH_QUERY,
            {
                "graph_name": graph_name,
                "community_id": community_id,
                "level": level,
                "member_limit": member_limit,
            },
        )

    def get_child_community_reports(
        self,
        graph_name: str,
        community_id: str,
        level: int,
        child_level: int,
    ) -> list[dict]:
        from recon_graphrag.retrieval.memgraph.queries import (
            COMMUNITY_CHILD_REPORT_QUERY,
        )

        return self.execute_query(
            COMMUNITY_CHILD_REPORT_QUERY,
            {
                "graph_name": graph_name,
                "cid": community_id,
                "level": level,
                "child_level": child_level,
            },
        )

    def get_community_reports_by_keys(
        self,
        graph_name: str,
        keys: list[dict],
        top_k: int,
    ) -> list[dict]:
        from recon_graphrag.retrieval.memgraph.queries import (
            COMMUNITY_REPORTS_BY_KEY_QUERY,
        )

        return self.execute_query(
            COMMUNITY_REPORTS_BY_KEY_QUERY,
            {"keys": keys, "graph_name": graph_name, "top_k": top_k},
        )

    def backfill_descriptions(self) -> None:
        self.execute_query(
            "MATCH (e:__Entity__) WHERE e.description IS NULL SET e.description = ''"
        )

    def _extra_validation_count_queries(self) -> dict[str, str]:
        return {
            "community_count": "MATCH (c:Community) RETURN count(c) AS cnt",
            "community_report_count": (
                "MATCH (c:Community) "
                "WHERE c.report_text IS NOT NULL "
                "RETURN count(c) AS cnt"
            ),
            "entity_self_loop_count": (
                "MATCH (e:__Entity__)-[r]-(e) "
                "WHERE type(r) <> 'IN_COMMUNITY' "
                "RETURN count(DISTINCT r) AS cnt"
            ),
        }

    def _extra_validation_count_queries_for_graph(self) -> dict[str, str]:
        return {
            "community_count": (
                "MATCH (c:Community {graph_name: $graph_name}) RETURN count(c) AS cnt"
            ),
            "community_report_count": (
                "MATCH (c:Community {graph_name: $graph_name}) "
                "WHERE c.report_text IS NOT NULL "
                "RETURN count(c) AS cnt"
            ),
            "entity_self_loop_count": (
                "MATCH (e:__Entity__ {graph_name: $graph_name})-[r]->(e) "
                "WHERE type(r) <> 'IN_COMMUNITY' "
                "RETURN count(DISTINCT r) AS cnt"
            ),
        }
