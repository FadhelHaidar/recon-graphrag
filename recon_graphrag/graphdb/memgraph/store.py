"""Memgraph graph store backend."""

from __future__ import annotations

import re
from typing import Optional

from recon_graphrag.graphdb.cypher import (
    cypher_string_literal,
    escape_cypher_identifier,
)
from recon_graphrag.graphdb.memgraph.index_manager import IndexManager
from recon_graphrag.graphdb.store_base import (
    _COMMUNITY_REPORT_SEARCH_EXPANSION_CAP,
    _ENTITY_SEARCH_EXPANSION_CAP,
    _VECTOR_FRESHNESS_CONDITION,
    BaseGraphStore,
)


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

    _backend_name = "Memgraph"
    _node_id_fn = "id"

    def _node_id_match(self, alias: str, value_expr: str) -> str:
        return f"id({alias}) = toInteger({value_expr})"

    def _node_id_in(self, alias: str, list_expr: str) -> str:
        return f"id({alias}) IN [nid IN {list_expr} | toInteger(nid)]"

    def _lookup_legacy_snapshot(
        self, snapshots: dict[object, dict], row_id: object
    ) -> dict | None:
        snapshot = snapshots.get(row_id)
        if snapshot is None and isinstance(row_id, str):
            try:
                snapshot = snapshots.get(int(row_id))
            except ValueError:
                snapshot = None
        return snapshot

    def _index_manager_cls(self):
        return IndexManager

    def _entity_resolver_cls(self):
        from recon_graphrag.graphdb.memgraph.entity_resolution import (
            _MemgraphEntityResolver,
        )

        return _MemgraphEntityResolver

    def _community_detector_cls(self):
        from recon_graphrag.communities.memgraph.detection import CommunityDetector

        return CommunityDetector

    def _retrieval_queries_module(self):
        from recon_graphrag.retrieval.memgraph import queries

        return queries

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

    def _execute_vector_upsert(
        self,
        rows: list[dict],
        embedding_property: str,
        model_fingerprint: str | None,
    ) -> None:
        self.execute_query(
            f"""
            UNWIND $rows AS row
            MATCH (n)
            WHERE id(n) = toInteger(row.id)
              AND {_VECTOR_FRESHNESS_CONDITION}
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
        filters, where_clause, graph_name = self._entity_search_scope(label, filters)
        overfetch_k = max(k * 5, k) if label or graph_name else k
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
            "graph_name": graph_name,
        }
        return self._execute_expanded_search(
            query,
            params,
            target=k,
            initial_width=overfetch_k,
            cap=_ENTITY_SEARCH_EXPANSION_CAP,
            width_param="k",
            key_fields=("id",),
            graph_scoped=graph_name is not None,
            log_label="Memgraph entity vector search",
            log_context=f"index={index_name}",
        )

    def keyword_search(
        self,
        index_name: str,
        query_text: str,
        k: int,
        label: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        filters: Optional[dict] = None,  # noqa: UP045 - public signature compatibility
    ) -> list[dict]:
        formatted_query = _format_tantivy_query(query_text)
        filters, where_clause, graph_name = self._entity_search_scope(label, filters)
        overfetch_k = max(k * 5, k) if label or graph_name else k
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
            "graph_name": graph_name,
        }
        try:
            first_rows = self.execute_query(query, params)
        except Exception as exc:
            if _is_missing_text_search(exc):
                return []
            raise

        return self._execute_expanded_search(
            query,
            params,
            target=k,
            initial_width=overfetch_k,
            cap=_ENTITY_SEARCH_EXPANSION_CAP,
            width_param="k",
            key_fields=("id",),
            graph_scoped=graph_name is not None,
            log_label="Memgraph entity keyword search",
            log_context=f"index={index_name}",
            first_rows=first_rows,
            on_empty_retry_error=lambda exc: [] if _is_missing_text_search(exc) else None,
        )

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
        return self._execute_expanded_search(
            query,
            params,
            target=top_k,
            initial_width=initial_width,
            cap=_COMMUNITY_REPORT_SEARCH_EXPANSION_CAP,
            width_param="candidate_k",
            key_fields=("id", "level"),
            graph_scoped=graph_name is not None,
            log_label="Memgraph community report search",
            log_context=f"graph={graph_name} level={level}",
        )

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
