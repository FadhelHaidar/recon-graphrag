"""Neo4j graph store backend."""

from __future__ import annotations

from typing import Optional

import neo4j

from recon_graphrag.graphdb.cypher import cypher_string_literal, escape_cypher_identifier
from recon_graphrag.graphdb.neo4j.index_manager import IndexManager
from recon_graphrag.graphdb.store_base import (
    _COMMUNITY_REPORT_SEARCH_EXPANSION_CAP, _ENTITY_SEARCH_EXPANSION_CAP,
    _VECTOR_FRESHNESS_CONDITION, BaseGraphStore,
)

_QUIET_NOTIFICATIONS = ["DEPRECATION", "UNRECOGNIZED", "HINT"]


def _session_config(database: str | None) -> dict[str, object]:
    version = getattr(neo4j, "__version__", "")
    major = int(part) if isinstance(version, str) and (part := version.split(".", 1)[0]).isdigit() else 5
    key = "notifications_disabled_classifications" if major >= 6 else "notifications_disabled_categories"
    return {"database": database, key: list(_QUIET_NOTIFICATIONS)}


class Neo4jGraphStore(BaseGraphStore):
    """Neo4j backend backed by the official Neo4j driver."""

    backend_name = "neo4j"
    _node_id_fn = "elementId"

    def _session_kwargs(self) -> dict[str, object]:
        return _session_config(self._database)

    def _index_manager_cls(self):
        return IndexManager

    def _retrieval_queries_module(self):
        from recon_graphrag.graphdb.neo4j import queries

        return queries

    def create_vector_index(
        self, name: str, label: str, embedding_property: str, dimensions: int, similarity_fn: str = "cosine",
    ) -> None:
        self.execute_query(
            f"""
            CREATE VECTOR INDEX {escape_cypher_identifier(name)} IF NOT EXISTS
            FOR (n:{escape_cypher_identifier(label)}) ON (n.{escape_cypher_identifier(embedding_property)})
            OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dimensions)}, `vector.similarity_function`: {cypher_string_literal(similarity_fn)}}}}}
            """
        )

    def create_fulltext_index(self, name: str, label: str, node_properties: list[str]) -> None:
        props = ", ".join(f"n.{escape_cypher_identifier(prop)}" for prop in node_properties)
        self.execute_query(
            f"CREATE FULLTEXT INDEX {escape_cypher_identifier(name)} IF NOT EXISTS "
            f"FOR (n:{escape_cypher_identifier(label)}) ON EACH [{props}]"
        )

    def _execute_vector_upsert(
        self, rows: list[dict], embedding_property: str, model_fingerprint: str | None,
    ) -> None:
        self.execute_query(
            f"""
            UNWIND $rows AS row
            MATCH (n)
            WHERE elementId(n) = row.id
            SET n.__recon_embedding_write_lock = true
            REMOVE n.__recon_embedding_write_lock
            WITH n, row
            WHERE {_VECTOR_FRESHNESS_CONDITION}
            SET n.embedding_content_fingerprint = row.content_fingerprint,
                n.embedding_input_fingerprint = coalesce(n.embedding_input_fingerprint, row.content_fingerprint),
                n.embedding_model_fingerprint = $model_fingerprint
            WITH n, row
            CALL db.create.setNodeVectorProperty(n, $embedding_property, row.vector)
            RETURN count(n) AS updated_count
            """,
            {"rows": rows, "embedding_property": embedding_property, "model_fingerprint": model_fingerprint},
        )

    def vector_search(
        self, index_name: str, query_vector: list[float], k: int,
        label: Optional[str] = None, filters: Optional[dict] = None,
    ) -> list[dict]:
        filters, where_clause, graph_name = self._entity_search_scope(label, filters)
        overfetch_k = max(k * 5, k) if label or graph_name else k
        if graph_name is not None:
            predicate = " AND ".join(
                ([f"node:{escape_cypher_identifier(label)}"] if label else []) + ["node.graph_name = $graph_name"]
            )
            query = (
                "CALL db.index.vector.queryNodes($index_name, $k, $query_vector) YIELD node, score\n"
                f"WITH node, score, ({predicate}) AS matched\n"
                "WITH count(*) AS raw_hits,\n"
                "     [r IN collect(CASE WHEN matched THEN {node: node, score: score} ELSE null END) WHERE r IS NOT NULL] AS filtered\n"
                "UNWIND CASE WHEN size(filtered) > 0 THEN filtered ELSE [null] END AS row\n"
                "RETURN CASE WHEN row IS NULL THEN null ELSE elementId(row.node) END AS id,\n"
                "       CASE WHEN row IS NULL THEN null ELSE row.score END AS score,\n"
                "       raw_hits\n"
                "ORDER BY score DESC\nLIMIT $top_k"
            )
        else:
            query = (
                "CALL db.index.vector.queryNodes($index_name, $k, $query_vector) YIELD node, score\n"
                f"{where_clause}\nRETURN elementId(node) AS id, score\nORDER BY score DESC\nLIMIT $top_k"
            )
        return self._execute_expanded_search(
            query, {"index_name": index_name, "k": overfetch_k, "top_k": k, "query_vector": query_vector, "graph_name": graph_name},
            target=k, initial_width=overfetch_k, cap=_ENTITY_SEARCH_EXPANSION_CAP, width_param="k",
            key_fields=("id",), graph_scoped=graph_name is not None,
            log_label="Neo4j entity vector search", log_context=f"index={index_name}",
        )

    def keyword_search(
        self, index_name: str, query_text: str, k: int,
        label: Optional[str] = None, filters: Optional[dict] = None,
    ) -> list[dict]:
        filters, where_clause, graph_name = self._entity_search_scope(label, filters)
        overfetch_k = max(k * 5, k) if label or graph_name else k
        if graph_name is not None:
            predicate = " AND ".join(
                ([f"node:{escape_cypher_identifier(label)}"] if label else []) + ["node.graph_name = $graph_name"]
            )
            query = (
                "CALL db.index.fulltext.queryNodes($index_name, $query_text, {limit: $k}) YIELD node, score\n"
                f"WITH node, score, ({predicate}) AS matched\n"
                "WITH count(*) AS raw_hits,\n"
                "     [r IN collect(CASE WHEN matched THEN {node: node, score: score} ELSE null END) WHERE r IS NOT NULL] AS filtered\n"
                "UNWIND CASE WHEN size(filtered) > 0 THEN filtered ELSE [null] END AS row\n"
                "RETURN CASE WHEN row IS NULL THEN null ELSE elementId(row.node) END AS id,\n"
                "       CASE WHEN row IS NULL THEN null ELSE row.score END AS score,\n"
                "       raw_hits\n"
                "ORDER BY score DESC\nLIMIT $top_k"
            )
        else:
            query = (
                "CALL db.index.fulltext.queryNodes($index_name, $query_text, {limit: $k}) YIELD node, score\n"
                f"{where_clause}\nRETURN elementId(node) AS id, score\nORDER BY score DESC\nLIMIT $top_k"
            )
        return self._execute_expanded_search(
            query, {"index_name": index_name, "query_text": query_text, "k": overfetch_k, "top_k": k, "graph_name": graph_name},
            target=k, initial_width=overfetch_k, cap=_ENTITY_SEARCH_EXPANSION_CAP, width_param="k",
            key_fields=("id",), graph_scoped=graph_name is not None,
            log_label="Neo4j entity keyword search", log_context=f"index={index_name}",
        )

    def vector_search_community_reports(
        self, query_vector: list[float], graph_name: str, top_k: int = 3, level: int | None = None,
    ) -> list[dict]:
        """Search community report vectors filtered by graph_name and optional level."""
        query = """
        CALL db.index.vector.queryNodes($index_name, $candidate_k, $query_vector) YIELD node AS c, score
        WITH c, score, (c:Community AND c.graph_name = $graph_name AND ($level IS NULL OR c.level = $level)) AS matched
        WITH count(*) AS raw_hits,
             [r IN collect(CASE WHEN matched THEN {c: c, score: score} ELSE null END) WHERE r IS NOT NULL] AS filtered
        UNWIND CASE WHEN size(filtered) > 0 THEN filtered ELSE [null] END AS row
        RETURN CASE WHEN row IS NULL THEN null ELSE row.c.id END AS id,
               CASE WHEN row IS NULL THEN null ELSE row.c.level END AS level,
               CASE WHEN row IS NULL THEN null ELSE row.c.report_text END AS report_text,
               CASE WHEN row IS NULL THEN '' ELSE coalesce(row.c.report_json, '') END AS report_json,
               CASE WHEN row IS NULL THEN null ELSE row.c.rating END AS rating,
               CASE WHEN row IS NULL THEN null ELSE row.score END AS score,
               raw_hits
        ORDER BY score DESC
        LIMIT $top_k
        """
        initial_width = max(top_k * 5, top_k)
        return self._execute_expanded_search(
            query,
            {
                "index_name": "community-report-embeddings", "candidate_k": initial_width,
                "top_k": top_k, "query_vector": query_vector, "graph_name": graph_name, "level": level,
            },
            target=top_k, initial_width=initial_width, cap=_COMMUNITY_REPORT_SEARCH_EXPANSION_CAP,
            width_param="candidate_k", key_fields=("id", "level"), graph_scoped=graph_name is not None,
            log_label="Neo4j community report search", log_context=f"graph={graph_name} level={level}",
        )
