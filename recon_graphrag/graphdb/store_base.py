"""Shared Cypher GraphStore implementation base, transactions, and query helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Any, LiteralString, Optional, Protocol, cast
from uuid import uuid4

if TYPE_CHECKING:
    import neo4j

from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.queries import (
    COMMUNITY_CHILD_REPORT_QUERY, COMMUNITY_MEMBER_GRAPH_QUERY,
    COMMUNITY_REPORTS_BY_KEY_QUERY, ranked_context_query,
    set_retrieval_limit_defaults,
)
from recon_graphrag.models.artifacts import CommunityReport, report_to_json, report_to_text
from recon_graphrag.models.text import (
    entity_embedding_fingerprint,
    report_embedding_fingerprint,
    text_fingerprint,
)
from recon_graphrag.models.types import IndexConfig

logger = logging.getLogger(__name__)

WRITE_RETRY_ATTEMPTS = 3
WRITE_RETRY_DELAY_SECONDS = 0.05
_ENTITY_SEARCH_EXPANSION_CAP = 1000
_COMMUNITY_REPORT_SEARCH_EXPANSION_CAP = 500


def _search_retry_errors() -> tuple[type[BaseException], ...]:
    import neo4j.exceptions

    return (neo4j.exceptions.Neo4jError, neo4j.exceptions.DriverError)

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

_COMMUNITY_SNAPSHOT_MATCH_CLAUSES = """coalesce(
                 (pair.generation IS NULL AND c.generation IS NULL)
                 OR (pair.generation IS NOT NULL AND c.generation = pair.generation),
                 false
             ) AS generation_matches,
             coalesce(
                 (pair.embedding_revision IS NULL AND c.report_embedding_revision IS NULL)
                 OR (pair.embedding_revision IS NOT NULL AND c.report_embedding_revision = pair.embedding_revision),
                 false
             ) AS revision_matches,
             coalesce(
                 coalesce(c.title, '') = coalesce(pair.title, '')
                 AND coalesce(c.report_text, '') = coalesce(pair.report_text, ''),
                 false
             ) AS text_matches,
             coalesce(
                 c.report_embedding_input_fingerprint IS NULL
                 OR c.report_embedding_input_fingerprint = pair.content_fingerprint,
                 false
             ) AS input_matches"""


def _affected_count(rows: list[dict], key: str) -> int:
    return int(rows[0].get(key) or 0) if rows else 0


def _unique_search_row_count(rows: list[dict], key_fields: tuple[str, ...]) -> int:
    return len({tuple(row.get(f) for f in key_fields) for row in rows})


def _extract_raw_hits_and_clean(
    rows: list[dict], key_fields: tuple[str, ...],
) -> tuple[list[dict], int | None]:
    raw_hits: int | None = None
    cleaned: list[dict] = []
    for row in rows:
        if raw_hits is None and "raw_hits" in row and row["raw_hits"] is not None:
            raw_hits = int(row["raw_hits"])
        if all(row.get(f) is None for f in key_fields):
            continue
        if "raw_hits" in row:
            cleaned.append({k: v for k, v in row.items() if k != "raw_hits"})
        else:
            cleaned.append(row)
    return cleaned, raw_hits


def _should_expand_search(
    rows: list[dict], *, target: int, initial_width: int, cap: int,
    key_fields: tuple[str, ...], graph_scoped: bool, raw_hits: int | None = None,
) -> bool:
    if not (graph_scoped and 0 < initial_width < cap and _unique_search_row_count(rows, key_fields) < target):
        return False
    return raw_hits is None or raw_hits >= initial_width


def _dedupe_search_rows(rows: list[dict], key_fields: tuple[str, ...]) -> list[dict]:
    best: dict[tuple, dict] = {}
    for row in rows:
        key = tuple(row.get(f) for f in key_fields)
        if (cur := best.get(key)) is None or float(row.get("score") or 0.0) > float(cur.get("score") or 0.0):
            best[key] = row
    return sorted(best.values(), key=lambda r: (-float(r.get("score") or 0.0), tuple(r.get(f) for f in key_fields)))


def is_retryable_write_error(error: BaseException) -> bool:
    """Return True when rolling back and retrying the write can resolve a transient abort."""
    code = str(getattr(error, "code", "") or "")
    if any(tok in code for tok in ("DeadlockDetected", "SerializationError", "ConstraintValidationFailed")):
        return True
    if "unique constraint violation" in str(error).lower():
        return True
    return type(error).__name__ in {"DeadlockDetected", "TransientError", "SerializationError", "TransientTransactionError"}


class TransactionExecutor:
    """Run execute_query calls inside one open driver transaction."""

    def __init__(self, transaction: Any) -> None:
        self._transaction = transaction

    def execute_query(self, query: str, parameters: dict | None = None) -> list[dict]:
        result = self._transaction.run(cast(LiteralString, query), parameters or {})
        return [dict(record) for record in result]


class QueryExecutor(Protocol):
    """Minimal query surface shared by stores and transaction executors."""

    def execute_query(self, query: str, parameters: dict | None = None) -> list[dict]: ...


@contextmanager
def replacement_transaction(store: Any) -> Iterator[QueryExecutor]:
    """Execute a multi-statement replacement inside one atomic transaction."""
    transaction = getattr(store, "_transaction", None)
    if not callable(transaction):
        raise RuntimeError("Community replacement requires a store with _transaction() support; existing communities left untouched.")
    with cast(Callable[[], AbstractContextManager[QueryExecutor]], transaction)() as executor:
        yield executor


class BaseGraphStore:
    """Shared Cypher GraphStore methods common to Neo4j and Memgraph backends."""

    backend_name: str = "unknown"
    _node_id_fn: str = "elementId"

    def __init__(self, driver: neo4j.Driver, database: Optional[str] = None):
        self._driver = driver
        self._database = database

    @property
    def driver(self) -> neo4j.Driver:
        """Return the underlying Bolt driver (backend-specific, outside GraphStore)."""
        return self._driver

    def _session_kwargs(self) -> dict[str, object]:
        return {"database": self._database}

    def _node_id_match(self, alias: str, value_expr: str) -> str:
        return f"{self._node_id_fn}({alias}) = {value_expr}"

    def _node_id_in(self, alias: str, list_expr: str) -> str:
        return f"{self._node_id_fn}({alias}) IN {list_expr}"

    def _index_manager_cls(self) -> Any:
        raise NotImplementedError

    def _retrieval_queries_module(self) -> Any:
        raise NotImplementedError

    def _lookup_legacy_snapshot(self, snapshots: dict[Any, dict], row_id: Any) -> dict | None:
        return snapshots.get(row_id)

    def _execute_vector_upsert(
        self, rows: list[dict], embedding_property: str, model_fingerprint: str | None,
    ) -> None:
        raise NotImplementedError

    def execute_query(self, query: str, parameters: Optional[dict] = None) -> list[dict]:
        with self._driver.session(**self._session_kwargs()) as session:
            result = session.run(cast(LiteralString, query), parameters or {})
            return [dict(record) for record in result]

    @contextmanager
    def _transaction(self) -> Iterator[TransactionExecutor]:
        """Yield a TransactionExecutor that commits on exit or rolls back on error."""
        with self._driver.session(**self._session_kwargs()) as session:
            tx = session.begin_transaction()
            try:
                yield TransactionExecutor(tx)
            except BaseException:
                tx.rollback()
                raise
            else:
                tx.commit()

    def create_indexes(self, config: Optional[IndexConfig] = None, embedding_dim: int = 1536) -> None:
        self._index_manager_cls()(self, embedding_dim=embedding_dim, index_config=config).create_indexes()

    def drop_indexes(self, config: Optional[IndexConfig] = None) -> None:
        self._index_manager_cls()(self, index_config=config)._drop_indexes()

    def upsert_vectors(
        self, node_ids: list[str], embedding_property: str, vectors: list[list[float]],
        *, content_fingerprints: list[str] | None = None, model_fingerprint: str | None = None,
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
        self, node_ids: list[str], embedding_property: str, vectors: list[list[float]],
        *, content_fingerprints: list[str] | None = None, model_fingerprint: str | None = None,
        check_legacy: bool = True,
    ) -> None:
        """Upsert vectors, optionally skipping the legacy NULL-fingerprint snapshot read."""
        if len(node_ids) != len(vectors):
            raise ValueError("node_ids and vectors must have the same length")
        if content_fingerprints is not None and len(content_fingerprints) != len(node_ids):
            raise ValueError("node_ids and content_fingerprints must have the same length")
        if not node_ids:
            return
        rows: list[dict[str, Any]] = [
            {"id": nid, "vector": vec, "content_fingerprint": fp}
            for nid, vec, fp in zip(node_ids, vectors, content_fingerprints or [None] * len(node_ids), strict=True)
        ]
        # Certify NULL expected-input snapshots before write; SQL/Cypher predicate re-checks in-transaction.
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
                if "Chunk" in snapshot["labels"]:
                    legacy_text = snapshot.get("text")
                    if legacy_text is not None and text_fingerprint(legacy_text) == row["content_fingerprint"]:
                        row["legacy_chunk_text"] = legacy_text
                    continue
                if (
                    entity_embedding_fingerprint(
                        labels=snapshot["labels"],
                        name=snapshot["name"],
                        description=snapshot["description"],
                        entity_type=snapshot.get("type"),
                    )
                    == row["content_fingerprint"]
                ):
                    row["legacy_input"] = snapshot
        self._execute_vector_upsert(rows, embedding_property, model_fingerprint)

    @staticmethod
    def _entity_search_scope(label: str | None, filters: dict | None) -> tuple[dict, str, str | None]:
        filters = filters or {}
        graph_name = filters.get("graph_name")
        conditions = ([f"node:{escape_cypher_identifier(label)}"] if label else []) + (
            ["node.graph_name = $graph_name"] if graph_name is not None else []
        )
        return filters, (f"WHERE {' AND '.join(conditions)}" if conditions else ""), graph_name

    def _execute_expanded_search(
        self, query: str, params: dict[str, Any], *, target: int, initial_width: int, cap: int,
        width_param: str, key_fields: tuple[str, ...], graph_scoped: bool, log_label: str,
        log_context: str, first_rows: list[dict] | None = None,
        on_empty_retry_error: Callable[[Exception], list[dict] | None] | None = None,
    ) -> list[dict]:
        """Run a bounded search and widen once to cap when graph filtering under-fills target."""
        if first_rows is None:
            first_rows = self.execute_query(query, params)
        cleaned_first, raw_hits = _extract_raw_hits_and_clean(first_rows, key_fields)
        if not _should_expand_search(
            cleaned_first,
            target=target,
            initial_width=initial_width,
            cap=cap,
            key_fields=key_fields,
            graph_scoped=graph_scoped,
            raw_hits=raw_hits,
        ):
            return cleaned_first
        logger.debug("%s expanding %s target=%d initial_width=%d scoped_matches=%d", log_label, log_context, target, initial_width, _unique_search_row_count(cleaned_first, key_fields))
        try:
            wider_raw = self.execute_query(query, {**params, width_param: cap, "top_k": cap})
        except _search_retry_errors() as exc:
            if cleaned_first:
                logger.warning("%s retry failed %s; returning %d first-round rows", log_label, log_context, len(cleaned_first), exc_info=True)
                return cleaned_first
            if on_empty_retry_error is not None and (fallback := on_empty_retry_error(exc)) is not None:
                return fallback
            raise
        wider, _ = _extract_raw_hits_and_clean(wider_raw, key_fields)
        ranked = _dedupe_search_rows(wider, key_fields)
        logger.debug("%s expanded %s scoped_matches=%d", log_label, log_context, len(ranked))
        return ranked[:target]

    def fetch_entity_context(
        self, matches: list[dict], retrieval_query: Optional[str] = None,
        query_params: Optional[dict] = None, mode: str = "local", graph_name: str | None = None,
    ) -> list[dict]:
        queries = self._retrieval_queries_module()
        rank_sources = bool((query_params or {}).get("query_vector"))
        if retrieval_query is None:
            if mode == "drift":
                retrieval_query = queries.DRIFT_RETRIEVAL_QUERY_RANKED_SOURCES if rank_sources else queries.DEFAULT_DRIFT_RETRIEVAL_QUERY
            elif mode == "local":
                retrieval_query = queries.LOCAL_RETRIEVAL_QUERY_RANKED_SOURCES if rank_sources else queries.DEFAULT_LOCAL_RETRIEVAL_QUERY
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
        for key, value in (query_params or {}).items():
            parameters.setdefault(key, value)
        set_retrieval_limit_defaults(parameters)
        return self.execute_query(query, parameters)

    # -- Community queries & generation-certified report persistence ---------

    def get_community_stats(self, graph_name: str) -> list[dict]:
        return self.execute_query(
            """
            MATCH (c:Community {graph_name: $graph_name})
            OPTIONAL MATCH (c)<-[:IN_COMMUNITY]-(e:__Entity__)
            WITH c, count(DISTINCT e) AS entity_count
            OPTIONAL MATCH (c)<-[:PARENT_COMMUNITY]-(child:Community)
            WITH c, entity_count, count(DISTINCT child) AS child_community_count
            RETURN c.id AS community_id, c.level AS level, entity_count, child_community_count
            ORDER BY c.level, entity_count DESC
            """,
            {"graph_name": graph_name},
        )

    def get_communities(self, graph_name: str, level: int | None = None) -> list[dict]:
        lbl = escape_cypher_identifier("Community")
        params: dict[str, Any] = {"graph_name": graph_name}
        if level is not None:
            match_clause, order_clause, params["level"] = f"MATCH (c:{lbl} {{graph_name: $graph_name, level: $level}})", "ORDER BY entity_count DESC, id", level
        else:
            match_clause, order_clause = f"MATCH (c:{lbl} {{graph_name: $graph_name}})", "ORDER BY c.level, entity_count DESC, id"
        return self.execute_query(
            f"""
            {match_clause}
            OPTIONAL MATCH (c)<-[:IN_COMMUNITY]-(e:__Entity__)
            WITH c, count(DISTINCT e) AS entity_count
            OPTIONAL MATCH (c)<-[:PARENT_COMMUNITY]-(child:Community)
            WITH c, entity_count, count(DISTINCT child) AS child_community_count
            RETURN c.id AS id, c.level AS level, entity_count, child_community_count
            {order_clause}
            """,
            params,
        )

    def get_community_generations(self, graph_name: str, level: int) -> list[str | None]:
        rows = self.execute_query(
            "MATCH (c:Community {graph_name: $graph_name, level: $level}) RETURN DISTINCT c.generation AS generation ORDER BY generation",
            {"graph_name": graph_name, "level": level},
        )
        return [row.get("generation") for row in rows]

    def store_community_report(
        self, report: CommunityReport, graph_name: str, *, expected_generation: str | None = None,
    ) -> bool:
        """Persist one report when expected_generation is None or matches c.generation."""
        report_text = report_to_text(report)
        text_fp = report_embedding_fingerprint(report.title, report_text)
        rows = self.execute_query(
            """
            MATCH (c:Community {graph_name: $graph_name, id: $cid, level: $level})
            SET c.`__recon_community_write_lock` = $lock_token
            WITH c,
                 c.report_embedding AS previous_vector,
                 c.report_embedding_content_fingerprint AS previous_content,
                 c.report_embedding_model_fingerprint AS previous_model,
                 c.report_embedding_error AS previous_error,
                 coalesce(
                     c.report_embedding_input_fingerprint = $report_text_fingerprint
                     OR (c.report_embedding_input_fingerprint IS NULL AND c.report_text = $report_text
                         AND coalesce(c.title, '') = coalesce($title, '')),
                     false
                 ) AS same_text,
                 coalesce($expected_generation IS NULL OR c.generation = $expected_generation, false) AS accepted
            SET c.`__recon_community_write_lock` = NULL
            FOREACH (_ IN CASE WHEN accepted THEN [1] ELSE [] END |
                SET c.report_json = $report_json, c.report_text = $report_text, c.title = $title,
                    c.summary = $summary,
                    c.rating = $rating, c.rating_explanation = $rating_explanation,
                    c.report_status = 'success', c.report_error = NULL,
                    c.schema_version = $schema_version, c.prompt_version = $prompt_version,
                    c.context_tokens_used = $context_tokens_used, c.context_truncated = $context_truncated,
                    c.input_fingerprint = $input_fingerprint, c.report_embedding_input_fingerprint = $report_text_fingerprint,
                    c.report_embedding = CASE WHEN same_text THEN previous_vector ELSE NULL END,
                    c.report_embedding_content_fingerprint = CASE WHEN same_text THEN previous_content ELSE NULL END,
                    c.report_embedding_model_fingerprint = CASE WHEN same_text THEN previous_model ELSE NULL END,
                    c.report_embedding_error = CASE WHEN same_text THEN previous_error ELSE NULL END,
                    c.updated = timestamp()
            )
            RETURN sum(CASE WHEN accepted THEN 1 ELSE 0 END) AS written
            """,
            {
                "graph_name": graph_name, "cid": report.community_id, "level": report.level,
                "report_json": report_to_json(report), "report_text": report_text,
                "report_text_fingerprint": text_fp, "title": report.title, "summary": report.summary,
                "rating": report.rating, "rating_explanation": report.rating_explanation,
                "schema_version": report.version.schema_version, "prompt_version": report.version.prompt_version,
                "input_fingerprint": report.version.input_fingerprint,
                "context_tokens_used": report.context_tokens_used, "context_truncated": report.context_truncated,
                "expected_generation": expected_generation, "lock_token": uuid4().hex,
            },
        )
        return _affected_count(rows, "written") > 0

    def mark_community_report_failed(
        self, graph_name: str, community_id: str, level: int, error: str, *, expected_generation: str | None = None,
    ) -> bool:
        """Record a report failure when expected_generation is None or matches c.generation."""
        rows = self.execute_query(
            """
            MATCH (c:Community {graph_name: $graph_name, id: $cid, level: $level})
            SET c.`__recon_community_write_lock` = $lock_token
            WITH c, coalesce($expected_generation IS NULL OR c.generation = $expected_generation, false) AS accepted
            SET c.`__recon_community_write_lock` = NULL
            FOREACH (_ IN CASE WHEN accepted THEN [1] ELSE [] END |
                SET c.report_status = 'failed', c.report_error = $error, c.updated = timestamp()
            )
            RETURN sum(CASE WHEN accepted THEN 1 ELSE 0 END) AS written
            """,
            {
                "graph_name": graph_name, "cid": community_id, "level": level,
                "error": error, "expected_generation": expected_generation, "lock_token": uuid4().hex,
            },
        )
        return _affected_count(rows, "written") > 0

    def count_communities_with_reports(self, graph_name: str) -> int:
        return self._count(
            "MATCH (c:Community {graph_name: $graph_name}) WHERE coalesce(c.report_text, '') <> '' RETURN count(c) AS cnt",
            {"graph_name": graph_name},
        )

    def get_unembedded_community_reports(
        self, graph_name: str, limit: int = 500, *, model_fingerprint: str | None = None,
        exclude_keys: list[dict] | None = None, expected_generation: str | None = None,
    ) -> list[dict]:
        """Select pending or stale community reports for embedding."""
        return self.execute_query(
            """
            MATCH (c:Community {graph_name: $graph_name})
            WHERE coalesce(c.report_text, '') <> ''
              AND ($expected_generation IS NULL OR c.generation = $expected_generation)
              AND NOT ((toString(c.level) + ':' + c.id) IN $exclude_key_strings)
              AND (c.report_embedding IS NULL
                   OR c.report_embedding_input_fingerprint IS NULL
                   OR c.report_embedding_content_fingerprint IS NULL
                   OR c.report_embedding_content_fingerprint <> c.report_embedding_input_fingerprint
                   OR ($model_fingerprint IS NOT NULL AND coalesce(c.report_embedding_model_fingerprint, '') <> $model_fingerprint))
            RETURN c.id AS id, c.level AS level, coalesce(c.title, '') AS title,
                   c.report_text AS report_text, c.generation AS generation,
                   c.report_embedding_revision AS embedding_revision
            ORDER BY c.level, c.id
            LIMIT $limit
            """,
            {
                "graph_name": graph_name, "limit": limit, "model_fingerprint": model_fingerprint,
                "exclude_key_strings": [f"{k['level']}:{k['id']}" for k in (exclude_keys or [])],
                "expected_generation": expected_generation,
            },
        )

    def upsert_community_report_vectors(
        self, graph_name: str, pairs: list[dict], *, model_fingerprint: str | None = None,
    ) -> int:
        """Certify and write report vectors whose snapshot still matches the graph."""
        if not pairs:
            return 0
        for pair in pairs:
            if pair.get("content_fingerprint") != report_embedding_fingerprint(pair.get("title"), pair.get("report_text")):
                raise ValueError("content_fingerprint must match the pair title and report_text")
        rows = self.execute_query(
            f"""
            UNWIND $pairs AS pair
            MATCH (c:Community {{graph_name: $graph_name, id: pair.id, level: pair.level}})
            SET c.`__recon_community_write_lock` = $lock_token
            WITH c, pair, {_COMMUNITY_SNAPSHOT_MATCH_CLAUSES},
                 pair.vector IS NOT NULL AS vector_present,
                 pair.content_fingerprint IS NOT NULL AS content_certified,
                 coalesce(pair.new_embedding_revision IS NOT NULL
                          AND (pair.embedding_revision IS NULL OR pair.new_embedding_revision <> pair.embedding_revision), false) AS revision_advanced
            SET c.`__recon_community_write_lock` = NULL
            WITH c, pair,
                 (generation_matches AND revision_matches AND text_matches AND input_matches
                  AND vector_present AND content_certified AND revision_advanced) AS ok
            FOREACH (_ IN CASE WHEN ok THEN [1] ELSE [] END |
                SET c.report_embedding = pair.vector,
                    c.report_embedding_content_fingerprint = pair.content_fingerprint,
                    c.report_embedding_input_fingerprint = coalesce(c.report_embedding_input_fingerprint, pair.content_fingerprint),
                    c.report_embedding_model_fingerprint = $model_fingerprint,
                    c.report_embedding_revision = pair.new_embedding_revision,
                    c.report_embedding_error = NULL
            )
            RETURN sum(CASE WHEN ok THEN 1 ELSE 0 END) AS updated_count
            """,
            {"graph_name": graph_name, "pairs": pairs, "model_fingerprint": model_fingerprint, "lock_token": uuid4().hex},
        )
        return _affected_count(rows, "updated_count")

    def mark_community_report_embeddings_failed(self, graph_name: str, pairs: list[dict]) -> int:
        """Record embedding failure markers for matching community report snapshots."""
        if not pairs:
            return 0
        rows = self.execute_query(
            f"""
            UNWIND $pairs AS pair
            MATCH (c:Community {{graph_name: $graph_name, id: pair.id, level: pair.level}})
            SET c.`__recon_community_write_lock` = $lock_token
            WITH c, pair, {_COMMUNITY_SNAPSHOT_MATCH_CLAUSES}
            SET c.`__recon_community_write_lock` = NULL
            WITH c, pair, (generation_matches AND revision_matches AND text_matches AND input_matches) AS ok
            FOREACH (_ IN CASE WHEN ok THEN [1] ELSE [] END | SET c.report_embedding_error = pair.error)
            RETURN sum(CASE WHEN ok THEN 1 ELSE 0 END) AS written
            """,
            {"graph_name": graph_name, "pairs": pairs, "lock_token": uuid4().hex},
        )
        return _affected_count(rows, "written")

    # -- Embedding maintenance & summary queries ----------------------------

    def get_unembedded_entities(
        self, graph_name: str, limit: int = 500, model_fingerprint: str | None = None,
        *, exclude_ids: list[str | int] | None = None,
    ) -> list[dict]:
        return self.execute_query(
            f"""
            MATCH (e:__Entity__ {{graph_name: $graph_name}})
            WHERE NOT ({self._node_id_fn}(e) IN $exclude_ids)
              AND (e.embedding IS NULL
                   OR coalesce(e.embedding_content_fingerprint, '') <> coalesce(e.embedding_input_fingerprint, '')
                   OR ($model_fingerprint IS NOT NULL AND coalesce(e.embedding_model_fingerprint, '') <> $model_fingerprint))
            RETURN {self._node_id_fn}(e) AS id, labels(e) AS labels, e.type AS type, e.name AS name,
                   CASE WHEN e.description IS NOT NULL THEN e.description ELSE '' END AS description,
                   e.embedding_content_fingerprint AS embedding_content_fingerprint,
                   e.embedding_model_fingerprint AS embedding_model_fingerprint,
                   e.embedding_input_fingerprint IS NOT NULL AS has_input_fingerprint
            LIMIT $limit
            """,
            {"graph_name": graph_name, "limit": limit, "model_fingerprint": model_fingerprint, "exclude_ids": exclude_ids or []},
        )

    def get_unembedded_chunks(
        self, graph_name: str, limit: int = 500, model_fingerprint: str | None = None,
        *, exclude_ids: list[str | int] | None = None,
    ) -> list[dict]:
        return self.execute_query(
            f"""
            MATCH (c:Chunk {{graph_name: $graph_name}})
            WHERE NOT ({self._node_id_fn}(c) IN $exclude_ids)
              AND c.text IS NOT NULL
              AND (c.embedding IS NULL
                   OR ($model_fingerprint IS NOT NULL AND coalesce(c.embedding_model_fingerprint, '') <> $model_fingerprint)
                   OR c.embedding_content_fingerprint IS NULL
                   OR (c.embedding_input_fingerprint IS NOT NULL
                       AND c.embedding_content_fingerprint <> c.embedding_input_fingerprint))
            RETURN {self._node_id_fn}(c) AS id, c.id AS chunk_id, c.text AS text,
                   c.embedding_input_fingerprint IS NOT NULL AS has_input_fingerprint
            LIMIT $limit
            """,
            {"graph_name": graph_name, "limit": limit, "model_fingerprint": model_fingerprint, "exclude_ids": exclude_ids or []},
        )

    def get_entities_needing_summary(self, graph_name: str, limit: int = 500) -> list[dict]:
        return self.execute_query(
            f"""
            MATCH (e:__Entity__ {{graph_name: $graph_name}})
            WHERE coalesce(e.description_summary_status, '') <> 'success'
              AND size(coalesce(e.descriptions, [])) > 0
            RETURN {self._node_id_fn}(e) AS id, e.id AS entity_id,
                   coalesce(e.name, e.title, e.id) AS name,
                   coalesce(e.type, head([l IN labels(e) WHERE l <> '__Entity__']), 'Entity') AS type,
                   labels(e) AS labels, e.descriptions AS descriptions, properties(e) AS props
            LIMIT $limit
            """,
            {"graph_name": graph_name, "limit": limit},
        )

    def get_relationships_needing_summary(self, graph_name: str, limit: int = 500) -> list[dict]:
        return self.execute_query(
            f"""
            MATCH (source:__Entity__)-[r]->(target:__Entity__)
            WHERE r.graph_name = $graph_name
              AND coalesce(r.description_summary_status, '') <> 'success'
              AND size(coalesce(r.descriptions, [])) > 0
            RETURN {self._node_id_fn}(r) AS id, r.id AS rel_id,
                   coalesce(source.human_readable_id, source.canonical_key, source.id) AS source_id,
                   coalesce(target.human_readable_id, target.canonical_key, target.id) AS target_id,
                   type(r) AS type, r.descriptions AS descriptions
            LIMIT $limit
            """,
            {"graph_name": graph_name, "limit": limit},
        )

    def persist_entity_summaries(self, graph_name: str, summaries: list[dict]) -> None:
        if not summaries:
            return
        self.execute_query(
            f"""
            UNWIND $summaries AS row
            MATCH (e:__Entity__ {{graph_name: $graph_name}})
            WHERE {self._node_id_fn}(e) = row.id
            SET e.descriptions = row.descriptions,
                e.description_summary_status = row.description_summary_status,
                e.description_input_fingerprint = row.description_input_fingerprint,
                e.description_summary_updated = row.description_summary_updated,
                e.description_summary_error = row.description_summary_error,
                e.description = CASE WHEN row.description IS NULL THEN e.description ELSE row.description END,
                e.embedding = CASE WHEN row.description IS NULL THEN e.embedding ELSE NULL END,
                e.embedding_content_fingerprint = CASE WHEN row.description IS NULL THEN e.embedding_content_fingerprint ELSE NULL END,
                e.embedding_input_fingerprint = CASE WHEN row.description IS NULL THEN e.embedding_input_fingerprint ELSE row.embedding_input_fingerprint END
            """,
            {"graph_name": graph_name, "summaries": summaries},
        )

    def persist_relationship_summaries(self, graph_name: str, summaries: list[dict]) -> None:
        if not summaries:
            return
        self.execute_query(
            f"""
            UNWIND $summaries AS row
            MATCH ()-[r]->()
            WHERE r.graph_name = $graph_name AND {self._node_id_fn}(r) = row.id
            SET r.descriptions = row.descriptions,
                r.description_summary_status = row.description_summary_status,
                r.description_input_fingerprint = row.description_input_fingerprint,
                r.description_summary_updated = row.description_summary_updated,
                r.description_summary_error = row.description_summary_error,
                r.description = CASE WHEN row.description IS NULL THEN r.description ELSE row.description END
            """,
            {"graph_name": graph_name, "summaries": summaries},
        )

    # -- Retrieval context, counts & citations ------------------------------

    def get_community_ranked_context(self, graph_name: str, community_id: str, level: int = 0) -> list[dict]:
        return self.execute_query(ranked_context_query(), {"graph_name": graph_name, "cid": community_id, "level": level})

    def fetch_community_member_graph(
        self, graph_name: str, community_id: str, level: int, member_limit: int = 25,
    ) -> list[dict]:
        return self.execute_query(
            COMMUNITY_MEMBER_GRAPH_QUERY,
            {"graph_name": graph_name, "community_id": community_id, "level": level, "member_limit": member_limit},
        )

    def get_child_community_reports(self, graph_name: str, community_id: str, level: int, child_level: int) -> list[dict]:
        return self.execute_query(
            COMMUNITY_CHILD_REPORT_QUERY,
            {"graph_name": graph_name, "cid": community_id, "level": level, "child_level": child_level},
        )

    def get_community_reports_by_keys(self, graph_name: str, keys: list[dict], top_k: int) -> list[dict]:
        return self.execute_query(COMMUNITY_REPORTS_BY_KEY_QUERY, {"keys": keys, "graph_name": graph_name, "top_k": top_k})

    def _scope(self, graph_name: str | None) -> tuple[str, dict[str, Any] | None]:
        return (" {graph_name: $graph_name}", {"graph_name": graph_name}) if graph_name is not None else ("", None)

    def get_entity_count(self, graph_name: str | None = None) -> int:
        filt, params = self._scope(graph_name)
        return self._count(f"MATCH (e:__Entity__{filt}) RETURN count(e) AS cnt", params)

    def get_chunk_count(self, graph_name: str | None = None) -> int:
        filt, params = self._scope(graph_name)
        return self._count(f"MATCH (c:Chunk{filt}) RETURN count(c) AS cnt", params)

    def get_evidence_link_count(self, graph_name: str | None = None) -> int:
        filt, params = self._scope(graph_name)
        return self._count(f"MATCH (:Chunk{filt})-[r:FROM_CHUNK]->(:__Entity__{filt}) RETURN count(r) AS cnt", params)

    def get_relationship_count(self, graph_name: str | None = None) -> int:
        # Directed match prevents counting self-loops twice.
        if graph_name is None:
            return self._count("MATCH (:__Entity__)-[r]->(:__Entity__) RETURN count(r) AS cnt")
        return self._count(
            "MATCH (:__Entity__ {graph_name: $graph_name})-[r]->(:__Entity__ {graph_name: $graph_name}) "
            "WHERE r.graph_name IS NULL OR r.graph_name = $graph_name RETURN count(r) AS cnt",
            {"graph_name": graph_name},
        )

    def backfill_descriptions(self, graph_name: str | None = None) -> None:
        filt, params = self._scope(graph_name)
        self.execute_query(f"MATCH (e:__Entity__{filt}) WHERE e.description IS NULL SET e.description = ''", params)

    def validate_graph_build(self, graph_name: str | None = None) -> dict:
        params = {"graph_name": graph_name} if graph_name is not None else None
        counts = {
            "entity_count": self.get_entity_count(graph_name),
            "chunk_count": self.get_chunk_count(graph_name),
            "evidence_link_count": self.get_evidence_link_count(graph_name),
            "entity_relationship_count": self.get_relationship_count(graph_name),
        }
        for key, query in self._extra_validation_count_queries(graph_name).items():
            counts[key] = self._count(query, params)
        return counts

    def _extra_validation_count_queries(self, graph_name: str | None = None) -> dict[str, str]:
        del graph_name
        return {}

    def _count(self, query: str, params: dict | None = None) -> int:
        result = self.execute_query(query, params) if params else self.execute_query(query)
        return result[0]["cnt"] if result else 0

    def get_claims_for_entities(self, graph_name: str, entity_ids: list[str]) -> list[dict]:
        if not entity_ids:
            return []
        return self.execute_query(
            """
            UNWIND $entity_ids AS eid
            MATCH (c:Claim {graph_name: $graph_name})-[:SUBJECT_OF]->(e:__Entity__ {graph_name: $graph_name})
            WHERE e.id = eid OR e.canonical_key = eid OR e.human_readable_id = eid
            OPTIONAL MATCH (c)-[:SOURCED_FROM]->(ch:Chunk {graph_name: $graph_name})
            RETURN DISTINCT c.id AS claim_id, e.id AS entity_uid,
                   coalesce(e.human_readable_id, e.canonical_key, e.id) AS entity_id,
                   c.claim_type AS claim_type, c.description AS description, c.status AS status,
                   c.start_date AS start_date, c.end_date AS end_date,
                   c.object_entity_id AS object_entity_id, c.source_text AS source_text,
                   c.text_unit_id AS text_unit_id, ch.id AS chunk_id
            ORDER BY c.claim_type, c.id
            """,
            {"graph_name": graph_name, "entity_ids": entity_ids},
        )

    def resolve_chunk_citations(self, graph_name: str, chunk_ids: list[str]) -> list[dict]:
        if not chunk_ids:
            return []
        return self.execute_query(
            """
            UNWIND $chunk_ids AS cid
            MATCH (c:Chunk {id: cid, graph_name: $graph_name})
            OPTIONAL MATCH (c)-[:PART_OF]->(d:Document {graph_name: $graph_name})
            RETURN c.id AS chunk_id, d.id AS document_id,
                   coalesce(d.title, d.source, d.filename) AS document_name,
                   c.page_start AS page_start, c.page_end AS page_end,
                   properties(c) AS chunk_metadata, properties(d) AS document_metadata,
                   substring(c.text, 0, 200) AS excerpt
            """,
            {"graph_name": graph_name, "chunk_ids": chunk_ids},
        )
