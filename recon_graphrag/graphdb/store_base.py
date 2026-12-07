"""Shared graph store helpers.

Concrete backends keep their own packages and dialect-specific operations.
This base only contains backend-neutral Cypher-shaped helpers whose return
shape is part of the shared GraphStore contract.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, LiteralString, Optional, Protocol, cast

import neo4j

from recon_graphrag.entity_text import entity_embedding_fingerprint, text_fingerprint
from recon_graphrag.extraction.types import GraphDocument
from recon_graphrag.graphdb._store_community_reports import (
    _COMMUNITY_SNAPSHOT_MATCH_CLAUSES,
    _GENERATION_UNGUARDED,
    _affected_count,
    _bound_generation,
    _CommunityReportStoreMixin,
)
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.models.types import IndexConfig

logger = logging.getLogger(__name__)

# A failed write runs in its own transaction, so a deadlock or serialization
# abort rolls back cleanly and the same write can be retried. Bounded, because
# a persistent abort must surface.
WRITE_RETRY_ATTEMPTS = 3
WRITE_RETRY_DELAY_SECONDS = 0.05

# A graph-scoped filtered search retries once at these widths when the first
# read returns fewer distinct matches than the store target. The retry reads
# the full cap so duplicate identities cannot hide later scoped matches; the
# caller trims the deduplicated result to its target. The retry never widens a
# read that already used the cap.
_ENTITY_SEARCH_EXPANSION_CAP = 1000
_COMMUNITY_REPORT_SEARCH_EXPANSION_CAP = 500

# A wider search read can fall back to its first-round rows only when the
# database or driver reports the failure. Other errors report a defect and
# must propagate. Both backends use the Neo4j driver over Bolt.
_SEARCH_RETRY_ERRORS = (
    neo4j.exceptions.Neo4jError,
    neo4j.exceptions.DriverError,
)

_VECTOR_FRESHNESS_CONDITION = """(row.content_fingerprint IS NULL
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
                       AND n.text = row.legacy_chunk_text))"""


def _unique_search_row_count(
    rows: list[dict], key_fields: tuple[str, ...]
) -> int:
    """Count distinct row identities after the store applied its scope."""
    return len({tuple(row.get(field) for field in key_fields) for row in rows})


def _should_expand_search(
    rows: list[dict],
    *,
    target: int,
    initial_width: int,
    cap: int,
    key_fields: tuple[str, ...],
    graph_scoped: bool,
) -> bool:
    """Return True when one graph-scoped wider read can meet the target."""
    if not graph_scoped or not 0 < initial_width < cap:
        return False
    return _unique_search_row_count(rows, key_fields) < target


def _dedupe_search_rows(
    rows: list[dict], key_fields: tuple[str, ...]
) -> list[dict]:
    """Keep the best native score per identity and order by score.

    Equal scores use identity order, so ties do not depend on database row order.
    """
    best: dict[tuple, dict] = {}
    for row in rows:
        key = tuple(row.get(field) for field in key_fields)
        current = best.get(key)
        if current is None or _search_row_score(row) > _search_row_score(current):
            best[key] = row
    return sorted(
        best.values(),
        key=lambda row: (
            -_search_row_score(row),
            tuple(row.get(field) for field in key_fields),
        ),
    )


def _search_row_score(row: dict) -> float:
    return float(row.get("score") or 0.0)


def is_retryable_write_error(error: BaseException) -> bool:
    """Return True for an abort where retrying the same write can succeed.

    A unique-constraint failure on ``uid`` is included: two concurrent writers
    MERGE the same entity that does not exist yet, both create it, and the
    loser's rollback leaves the winner's node in place for the retry to match.
    """
    code = str(getattr(error, "code", "") or "")
    if "DeadlockDetected" in code or "SerializationError" in code:
        return True
    if "ConstraintValidationFailed" in code:
        return True
    if "unique constraint violation" in str(error).lower():
        return True
    return type(error).__name__ in {
        "DeadlockDetected",
        "TransientError",
        "SerializationError",
        "TransientTransactionError",
    }


class TransactionExecutor:
    """Run ``execute_query`` on one open driver transaction.

    The writer and entity resolver only need ``execute_query``, so this can
    stand in for the store for the duration of one transaction; the owning
    ``_transaction`` context commits or rolls it back.
    """

    def __init__(self, transaction) -> None:
        self._transaction = transaction

    def execute_query(
        self, query: str, parameters: dict | None = None
    ) -> list[dict]:
        # Driver typing narrows to LiteralString; queries are built from escaped
        # identifiers in trusted code, exactly as in the store's execute_query.
        result = self._transaction.run(cast(LiteralString, query), parameters or {})
        return [dict(record) for record in result]


class QueryExecutor(Protocol):
    """Minimal write surface shared by a graph store and one transaction."""

    def execute_query(
        self, query: str, parameters: dict | None = None
    ) -> list[dict]: ...


@contextmanager
def replacement_transaction(store: Any) -> Iterator[QueryExecutor]:
    """Run a set of writes as one unit so a failure leaves prior state intact.

    Stores must provide an explicit transaction; never degrade replacement to
    separately committed deletion and creation.
    """
    transaction = getattr(store, "_transaction", None)
    if not callable(transaction):
        raise RuntimeError(
            "Community replacement requires a store with _transaction() support; "
            "existing communities were left untouched."
        )
    factory = cast(Callable[[], AbstractContextManager[QueryExecutor]], transaction)
    with factory() as executor:
        yield executor


class BaseGraphStore(_CommunityReportStoreMixin):
    """Mixin for graph-store methods that are identical across backends."""

    _backend_name: str = "GraphStore"
    _node_id_fn: str = "elementId"

    def __init__(
        self,
        driver: neo4j.Driver,
        database: Optional[str] = None,  # noqa: UP045 - public signature compatibility
    ):
        self._driver = driver
        self._database = database

    @property
    def driver(self) -> neo4j.Driver:
        """Return the underlying driver for advanced backend integrations.

        This is NOT part of the GraphStore protocol; it is backend-specific.
        """
        return self._driver

    def _session_kwargs(self) -> dict[str, object]:
        return {"database": self._database}

    def _node_id_match(self, alias: str, value_expr: str) -> str:
        return f"{self._node_id_fn}({alias}) = {value_expr}"

    def _node_id_in(self, alias: str, list_expr: str) -> str:
        return f"{self._node_id_fn}({alias}) IN {list_expr}"

    def _index_manager_cls(self) -> Any:
        raise NotImplementedError

    def _entity_resolver_cls(self) -> Any:
        raise NotImplementedError

    def _community_detector_cls(self) -> Any:
        raise NotImplementedError

    def _retrieval_queries_module(self) -> Any:
        raise NotImplementedError

    def _lookup_legacy_snapshot(
        self, snapshots: dict[Any, dict], row_id: Any
    ) -> dict | None:
        return snapshots.get(row_id)

    def _execute_vector_upsert(
        self,
        rows: list[dict],
        embedding_property: str,
        model_fingerprint: str | None,
    ) -> None:
        raise NotImplementedError

    def execute_query(
        self, query: str, parameters: Optional[dict] = None  # noqa: UP045 - public signature compatibility
    ) -> list[dict]:
        with self._driver.session(**self._session_kwargs()) as session:
            # Driver typing narrows to LiteralString; built queries are
            # parameterized with escaped identifiers only (trusted code).
            result = session.run(cast(LiteralString, query), parameters or {})
            return [dict(record) for record in result]

    @contextmanager
    def _transaction(self) -> Iterator[TransactionExecutor]:
        """Yield an executor on one transaction: commit, or roll back on error."""
        with self._driver.session(**self._session_kwargs()) as session:
            transaction = session.begin_transaction()
            try:
                yield TransactionExecutor(transaction)
            except BaseException:
                transaction.rollback()
                raise
            else:
                transaction.commit()

    def write_graph_document(self, graph_document: GraphDocument) -> dict:
        from recon_graphrag.pipelines.writer import CypherGraphWriter

        writer = CypherGraphWriter(cast(Any, self))
        return writer.write_graph_document(graph_document)

    def create_indexes(
        self, config: Optional[IndexConfig] = None, embedding_dim: int = 1536  # noqa: UP045 - public signature compatibility
    ) -> None:
        mgr = self._index_manager_cls()(
            self, embedding_dim=embedding_dim, index_config=config
        )
        mgr.create_indexes()

    def drop_indexes(self, config: Optional[IndexConfig] = None) -> None:  # noqa: UP045 - public signature compatibility
        mgr = self._index_manager_cls()(self, index_config=config)
        mgr._drop_indexes()

    async def resolve_entities_exact(
        self,
        graph_name: str = "entity-graph",
        resolve_property: str = "name",
        dry_run: bool = False,
    ) -> dict:
        resolver = self._entity_resolver_cls()(self)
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
        resolver = self._entity_resolver_cls()(self)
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
        resolver = self._entity_resolver_cls()(self)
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
        resolver = self._entity_resolver_cls()(self)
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

    def upsert_vectors(
        self,
        node_ids: list[str],
        embedding_property: str,
        vectors: list[list[float]],
        *,
        content_fingerprints: list[str] | None = None,
        model_fingerprint: str | None = None,
    ) -> None:
        """Batch upsert vector embeddings onto nodes matched by store node ID."""
        self._upsert_vectors_internal(
            node_ids,
            embedding_property,
            vectors,
            content_fingerprints=content_fingerprints,
            model_fingerprint=model_fingerprint,
            check_legacy=True,
        )

    def _upsert_vectors_internal(
        self,
        node_ids: list[str],
        embedding_property: str,
        vectors: list[list[float]],
        *,
        content_fingerprints: list[str] | None = None,
        model_fingerprint: str | None = None,
        check_legacy: bool = True,
    ) -> None:
        """Upsert vectors, optionally skipping the legacy snapshot read."""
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
                strict=True,
            )
        ]
        # NULL expected input also occurs after summarization; validate its text
        # and compare the snapshot again in the write, not just in this read.
        if check_legacy and content_fingerprints is not None:
            legacy_inputs = self.execute_query(
                f"""
                MATCH (n)
                WHERE {self._node_id_in("n", "$node_ids")}
                  AND n.embedding_input_fingerprint IS NULL
                RETURN {self._node_id_fn}(n) AS id, labels(n) AS labels,
                       n.name AS name, n.description AS description,
                       n.text AS text, n.type AS type
                """,
                {"node_ids": node_ids},
            )
            snapshots = {node["id"]: node for node in legacy_inputs}
            for row in rows:
                snapshot = self._lookup_legacy_snapshot(snapshots, row["id"])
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

        self._execute_vector_upsert(rows, embedding_property, model_fingerprint)

    @staticmethod
    def _entity_search_scope(
        label: str | None, filters: dict | None
    ) -> tuple[dict, str, str | None]:
        filters = filters or {}
        graph_name = filters.get("graph_name")
        conditions: list[str] = []
        if label:
            conditions.append(f"node:{escape_cypher_identifier(label)}")
        if graph_name is not None:
            conditions.append("node.graph_name = $graph_name")
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        return filters, where_clause, graph_name

    def _execute_expanded_search(
        self,
        query: str,
        params: dict[str, Any],
        *,
        target: int,
        initial_width: int,
        cap: int,
        width_param: str,
        key_fields: tuple[str, ...],
        graph_scoped: bool,
        log_label: str,
        log_context: str,
        first_rows: list[dict] | None = None,
        on_empty_retry_error: Callable[[Exception], list[dict] | None] | None = None,
    ) -> list[dict]:
        """Run a bounded search and retry once at ``cap`` when scoped rows fall short."""
        if first_rows is None:
            first_rows = self.execute_query(query, params)
        if not _should_expand_search(
            first_rows,
            target=target,
            initial_width=initial_width,
            cap=cap,
            key_fields=key_fields,
            graph_scoped=graph_scoped,
        ):
            return first_rows

        logger.debug(
            "%s expanding %s target=%d initial_width=%d scoped_matches=%d",
            log_label,
            log_context,
            target,
            initial_width,
            _unique_search_row_count(first_rows, key_fields),
        )
        try:
            wider_rows = self.execute_query(
                query,
                {**params, width_param: cap, "top_k": cap},
            )
        except _SEARCH_RETRY_ERRORS as exc:
            if first_rows:
                logger.warning(
                    "%s retry failed %s; returning %d first-round rows",
                    log_label,
                    log_context,
                    len(first_rows),
                    exc_info=True,
                )
                return first_rows
            if on_empty_retry_error is not None:
                fallback = on_empty_retry_error(exc)
                if fallback is not None:
                    return fallback
            raise

        ranked = _dedupe_search_rows(wider_rows, key_fields)
        logger.debug(
            "%s expanded %s scoped_matches=%d",
            log_label,
            log_context,
            len(ranked),
        )
        return ranked[:target]

    def fetch_entity_context(
        self,
        matches: list[dict],
        retrieval_query: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        query_params: Optional[dict] = None,  # noqa: UP045 - public signature compatibility
        mode: str = "local",
        graph_name: str | None = None,
    ) -> list[dict]:
        from recon_graphrag.retrieval._queries import set_retrieval_limit_defaults

        queries = self._retrieval_queries_module()
        # A query vector switches source-chunk selection from id order to
        # relevance ranking; without one the previous behavior is unchanged.
        rank_sources = bool((query_params or {}).get("query_vector"))

        if retrieval_query is None:
            if mode == "drift":
                retrieval_query = (
                    queries.DRIFT_RETRIEVAL_QUERY_RANKED_SOURCES
                    if rank_sources
                    else queries.DEFAULT_DRIFT_RETRIEVAL_QUERY
                )
            elif mode == "local":
                retrieval_query = (
                    queries.LOCAL_RETRIEVAL_QUERY_RANKED_SOURCES
                    if rank_sources
                    else queries.DEFAULT_LOCAL_RETRIEVAL_QUERY
                )
            else:
                raise ValueError(f"mode must be 'local' or 'drift', got {mode!r}")

        query = f"""
        UNWIND $matches AS match
        MATCH (node)
        WHERE {self._node_id_match("node", "match.id")}
          AND ($graph_name IS NULL OR node.graph_name = $graph_name)
        WITH node, match.score AS score
        {retrieval_query}
        """
        parameters: dict[str, Any] = {"matches": matches, "graph_name": graph_name}
        if query_params:
            for key, value in query_params.items():
                parameters.setdefault(key, value)
        set_retrieval_limit_defaults(parameters)
        return self.execute_query(query, parameters)

    def _run_community_detection(
        self,
        *,
        graph_name: str,
        relationship_types: Optional[list[str]],
        max_levels: int,
        gamma: float,
        theta: float,
        tolerance: float,
        relationship_weight_property: Optional[str],
        random_seed: Optional[int],
        entity_label: str,
        community_label: str,
    ) -> tuple[list[dict], str]:
        detector = self._community_detector_cls()(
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

    def detect_communities(
        self,
        graph_name: str,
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
        graph_name: str,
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
        return self._run_community_detection(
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

    def get_unembedded_entities(
        self,
        graph_name: str,
        limit: int = 500,
        model_fingerprint: str | None = None,
        *,
        exclude_ids: list[str | int] | None = None,
    ) -> list[dict]:
        query = f"""
        MATCH (e:__Entity__ {{graph_name: $graph_name}})
        WHERE NOT ({self._node_id_fn}(e) IN $exclude_ids)
          AND (e.embedding IS NULL
           OR coalesce(e.embedding_content_fingerprint, '')
              <> coalesce(e.embedding_input_fingerprint, '')
           OR ($model_fingerprint IS NOT NULL
               AND coalesce(e.embedding_model_fingerprint, '') <> $model_fingerprint))
        RETURN {self._node_id_fn}(e) AS id, labels(e) AS labels,
               e.type AS type,
               e.name AS name,
               CASE WHEN e.description IS NOT NULL THEN e.description ELSE '' END AS description,
               e.embedding_content_fingerprint AS embedding_content_fingerprint,
               e.embedding_model_fingerprint AS embedding_model_fingerprint,
               e.embedding_input_fingerprint IS NOT NULL AS has_input_fingerprint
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

    def _query_unembedded_chunks(
        self,
        graph_name: str,
        limit: int,
        model_fingerprint: str | None,
        exclude_ids: list[str | int] | None,
    ) -> list[dict]:
        params: dict[str, Any] = {
            "graph_name": graph_name,
            "limit": limit,
            "model_fingerprint": model_fingerprint,
        }
        exclude_clause = ""
        if exclude_ids is not None:
            exclude_clause = f"NOT ({self._node_id_fn}(c) IN $exclude_ids)\n          AND "
            params["exclude_ids"] = exclude_ids
        query = f"""
        MATCH (c:Chunk {{graph_name: $graph_name}})
        WHERE {exclude_clause}c.text IS NOT NULL
          AND (c.embedding IS NULL
               OR ($model_fingerprint IS NOT NULL
                   AND coalesce(c.embedding_model_fingerprint, '') <> $model_fingerprint)
               OR c.embedding_content_fingerprint IS NULL
               OR (c.embedding_input_fingerprint IS NOT NULL
                   AND c.embedding_content_fingerprint <> c.embedding_input_fingerprint))
        RETURN {self._node_id_fn}(c) AS id,
               c.id AS chunk_id,
               c.text AS text,
               c.embedding_input_fingerprint IS NOT NULL AS has_input_fingerprint
        LIMIT $limit
        """
        return self.execute_query(query, params)

    def get_unembedded_chunks(
        self, graph_name: str, limit: int = 500, model_fingerprint: str | None = None
    ) -> list[dict]:
        return self._query_unembedded_chunks(graph_name, limit, model_fingerprint, None)

    def _get_unembedded_chunks_excluding(
        self,
        graph_name: str,
        limit: int = 500,
        model_fingerprint: str | None = None,
        *,
        exclude_ids: list[str | int] | None = None,
    ) -> list[dict]:
        return self._query_unembedded_chunks(
            graph_name, limit, model_fingerprint, exclude_ids or []
        )

    def get_entities_needing_summary(
        self, graph_name: str, limit: int = 500
    ) -> list[dict]:
        query = f"""
        MATCH (e:__Entity__ {{graph_name: $graph_name}})
        WHERE coalesce(e.description_summary_status, '') <> 'success'
          AND size(coalesce(e.descriptions, [])) > 0
        RETURN {self._node_id_fn}(e) AS id,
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
        query = f"""
        MATCH (source:__Entity__)-[r]->(target:__Entity__)
        WHERE r.graph_name = $graph_name
          AND coalesce(r.description_summary_status, '') <> 'success'
          AND size(coalesce(r.descriptions, [])) > 0
        RETURN {self._node_id_fn}(r) AS id,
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
        query = f"""
        UNWIND $summaries AS row
        MATCH (e:__Entity__ {{graph_name: $graph_name}})
        WHERE {self._node_id_fn}(e) = row.id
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
        query = f"""
        UNWIND $summaries AS row
        MATCH ()-[r]->()
        WHERE r.graph_name = $graph_name AND {self._node_id_fn}(r) = row.id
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
        from recon_graphrag.retrieval._queries import ranked_context_query

        return self.execute_query(
            ranked_context_query(),
            {"graph_name": graph_name, "cid": community_id, "level": level},
        )

    def fetch_community_member_graph(
        self,
        graph_name: str,
        community_id: str,
        level: int,
        member_limit: int = 25,
    ) -> list[dict]:
        from recon_graphrag.retrieval._queries import COMMUNITY_MEMBER_GRAPH_QUERY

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
        from recon_graphrag.retrieval._queries import COMMUNITY_CHILD_REPORT_QUERY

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
        from recon_graphrag.retrieval._queries import COMMUNITY_REPORTS_BY_KEY_QUERY

        return self.execute_query(
            COMMUNITY_REPORTS_BY_KEY_QUERY,
            {"keys": keys, "graph_name": graph_name, "top_k": top_k},
        )

    def get_entity_count(self) -> int:
        return self._count("MATCH (e:__Entity__) RETURN count(e) AS cnt")

    def get_chunk_count(self) -> int:
        return self._count("MATCH (c:Chunk) RETURN count(c) AS cnt")

    def get_evidence_link_count(self) -> int:
        return self._count(
            "MATCH (:Chunk)-[r:FROM_CHUNK]->(:__Entity__) RETURN count(r) AS cnt"
        )

    def get_relationship_count(self) -> int:
        # Directed traversal: an undirected pattern returns each stored
        # relationship once per direction, so it counts self-loops twice.
        return self._count(
            "MATCH (:__Entity__)-[r]->(:__Entity__) RETURN count(r) AS cnt"
        )

    def backfill_descriptions(self) -> None:
        self.execute_query(
            "MATCH (e:__Entity__) WHERE e.description IS NULL SET e.description = ''"
        )

    def validate_graph_build(self) -> dict:
        counts = {
            "entity_count": self.get_entity_count(),
            "chunk_count": self.get_chunk_count(),
            "evidence_link_count": self.get_evidence_link_count(),
            "entity_relationship_count": self.get_relationship_count(),
        }

        for key, query in self._extra_validation_count_queries().items():
            counts[key] = self._count(query)
        return counts

    def _backfill_descriptions_for_graph(self, graph_name: str) -> None:
        self.execute_query(
            """
            MATCH (e:__Entity__ {graph_name: $graph_name})
            WHERE e.description IS NULL
            SET e.description = ''
            """,
            {"graph_name": graph_name},
        )

    def _validate_graph_build_for_graph(self, graph_name: str) -> dict:
        params = {"graph_name": graph_name}
        counts = {
            "entity_count": self._count(
                "MATCH (e:__Entity__ {graph_name: $graph_name}) RETURN count(e) AS cnt",
                params,
            ),
            "chunk_count": self._count(
                "MATCH (c:Chunk {graph_name: $graph_name}) RETURN count(c) AS cnt",
                params,
            ),
            "evidence_link_count": self._count(
                "MATCH (:Chunk {graph_name: $graph_name})-[r:FROM_CHUNK]->"
                "(:__Entity__ {graph_name: $graph_name}) RETURN count(r) AS cnt",
                params,
            ),
            "entity_relationship_count": self._count(
                "MATCH (:__Entity__ {graph_name: $graph_name})-[r]->"
                "(:__Entity__ {graph_name: $graph_name}) "
                "WHERE r.graph_name IS NULL OR r.graph_name = $graph_name "
                "RETURN count(r) AS cnt",
                params,
            ),
        }

        for key, query in self._extra_validation_count_queries_for_graph().items():
            counts[key] = self._count(query, params)
        return counts

    def _extra_validation_count_queries(self) -> dict[str, str]:
        return {}

    def _extra_validation_count_queries_for_graph(self) -> dict[str, str]:
        return {}

    def _count(self, query: str, params: dict | None = None) -> int:
        result = self.execute_query(query, params) if params else self.execute_query(query)
        return result[0]["cnt"] if result else 0

    def get_claims_for_entities(
        self,
        graph_name: str,
        entity_ids: list[str],
    ) -> list[dict]:
        if not entity_ids:
            return []
        query = """
        UNWIND $entity_ids AS eid
        MATCH (c:Claim {graph_name: $graph_name})-[:SUBJECT_OF]->
              (e:__Entity__ {graph_name: $graph_name})
        WHERE e.id = eid OR e.canonical_key = eid OR e.human_readable_id = eid
        OPTIONAL MATCH (c)-[:SOURCED_FROM]->(ch:Chunk {graph_name: $graph_name})
        RETURN DISTINCT c.id AS claim_id,
               e.id AS entity_uid,
               coalesce(e.human_readable_id, e.canonical_key, e.id) AS entity_id,
               c.claim_type AS claim_type,
               c.description AS description,
               c.status AS status,
               c.start_date AS start_date,
               c.end_date AS end_date,
               c.object_entity_id AS object_entity_id,
               c.source_text AS source_text,
               c.text_unit_id AS text_unit_id,
               ch.id AS chunk_id
        ORDER BY c.claim_type, c.id
        """
        return self.execute_query(
            query,
            {"graph_name": graph_name, "entity_ids": entity_ids},
        )

    def resolve_chunk_citations(
        self,
        graph_name: str,
        chunk_ids: list[str],
    ) -> list[dict]:
        if not chunk_ids:
            return []
        query = """
        UNWIND $chunk_ids AS cid
        MATCH (c:Chunk {id: cid, graph_name: $graph_name})
        OPTIONAL MATCH (c)-[:PART_OF]->(d:Document {graph_name: $graph_name})
        RETURN c.id AS chunk_id,
               d.id AS document_id,
               coalesce(d.title, d.source, d.filename) AS document_name,
               c.page_start AS page_start,
               c.page_end AS page_end,
               properties(c) AS chunk_metadata,
               properties(d) AS document_metadata,
               substring(c.text, 0, 200) AS excerpt
        """
        return self.execute_query(
            query,
            {"graph_name": graph_name, "chunk_ids": chunk_ids},
        )
