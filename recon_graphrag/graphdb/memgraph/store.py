"""Memgraph graph store backend."""

from __future__ import annotations

import re
from typing import Any, Optional

from recon_graphrag.graphdb.cypher import cypher_string_literal, escape_cypher_identifier
from recon_graphrag.graphdb.memgraph.index_manager import IndexManager
from recon_graphrag.graphdb.store_base import (
    _COMMUNITY_REPORT_SEARCH_EXPANSION_CAP, _ENTITY_SEARCH_EXPANSION_CAP,
    _VECTOR_FRESHNESS_CONDITION, BaseGraphStore,
)


def _is_missing_text_search(error: Exception) -> bool:
    msg = str(error).lower()
    return "text_search.search" in msg or "tantivy error" in msg


def _format_tantivy_query(query_text: str) -> str:
    """Format user text as a Tantivy query string for Memgraph text indexes."""
    phrases = [m.replace("\\", "\\\\").replace('"', '\\"').strip() for m in re.findall(r'"([^"]+)"', query_text) if m.strip()]
    without_phrases = re.sub(r'"[^"]+"', " ", query_text)
    tokens = [re.sub(r'([+\-&|!(){}\[\]^"~*?:\\/])', r"\\\1", t) for t in re.findall(r"[A-Za-z0-9_]+", without_phrases)]
    if parts := [f'"{p}"' for p in phrases] + [f'"{t}"' for t in tokens]:
        return " OR ".join(parts)
    return f'"{query_text.replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34)).strip()}"'


class MemgraphGraphStore(BaseGraphStore):
    """Memgraph backend backed by a Bolt-compatible driver."""

    backend_name = "memgraph"
    _node_id_fn = "id"

    def _node_id_match(self, alias: str, value_expr: str) -> str:
        return f"id({alias}) = toInteger({value_expr})"

    def _node_id_in(self, alias: str, list_expr: str) -> str:
        return f"id({alias}) IN [nid IN {list_expr} | toInteger(nid)]"

    def _lookup_legacy_snapshot(self, snapshots: dict[Any, dict], row_id: Any) -> dict | None:
        snapshot = snapshots.get(row_id)
        if snapshot is None and isinstance(row_id, str):
            try:
                snapshot = snapshots.get(int(row_id))
            except ValueError:
                snapshot = None
        return snapshot

    def _index_manager_cls(self):
        return IndexManager

    def _retrieval_queries_module(self):
        from recon_graphrag.graphdb.memgraph import queries

        return queries

    def create_vector_index(
        self, name: str, label: str, embedding_property: str, dimensions: int, similarity_fn: str = "cosine",
    ) -> None:
        metric = "cos" if similarity_fn == "cosine" else similarity_fn
        query = (
            f"CREATE VECTOR INDEX {escape_cypher_identifier(name)} "
            f"ON :{escape_cypher_identifier(label)}({escape_cypher_identifier(embedding_property)}) "
            f"WITH CONFIG {{dimension: {int(dimensions)}, capacity: 10000, metric: {cypher_string_literal(metric)}}}"
        )
        try:
            self.execute_query(query)
        except Exception as exc:
            if "already exists" not in str(exc).lower():
                raise

    def create_fulltext_index(self, name: str, label: str, node_properties: list[str]) -> None:
        target = f":{escape_cypher_identifier(label)}"
        if node_properties:
            target += f"({', '.join(escape_cypher_identifier(p) for p in node_properties)})"
        try:
            self.execute_query(f"CREATE TEXT INDEX {escape_cypher_identifier(name)} ON {target}")
        except Exception as exc:
            if "already exists" not in str(exc).lower():
                raise

    def _execute_vector_upsert(
        self, rows: list[dict], embedding_property: str, model_fingerprint: str | None,
    ) -> None:
        self.execute_query(
            f"""
            UNWIND $rows AS row
            MATCH (n)
            WHERE id(n) = toInteger(row.id) AND {_VECTOR_FRESHNESS_CONDITION}
            SET n.{escape_cypher_identifier(embedding_property)} = row.vector,
                n.embedding_content_fingerprint = row.content_fingerprint,
                n.embedding_input_fingerprint = coalesce(n.embedding_input_fingerprint, row.content_fingerprint),
                n.embedding_model_fingerprint = $model_fingerprint
            RETURN count(n) AS updated_count
            """,
            {"rows": rows, "model_fingerprint": model_fingerprint},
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
                f"CALL vector_search.search({cypher_string_literal(index_name)}, $k, $query_vector) YIELD node, similarity\n"
                f"WITH node, similarity, ({predicate}) AS matched\n"
                "WITH count(*) AS raw_hits,\n"
                "     [r IN collect(CASE WHEN matched THEN {node: node, score: similarity} ELSE null END) WHERE r IS NOT NULL] AS filtered\n"
                "UNWIND CASE WHEN size(filtered) > 0 THEN filtered ELSE [null] END AS row\n"
                "RETURN CASE WHEN row IS NULL THEN null ELSE id(row.node) END AS id,\n"
                "       CASE WHEN row IS NULL THEN null ELSE row.score END AS score,\n"
                "       raw_hits\n"
                "ORDER BY score DESC\nLIMIT $top_k"
            )
        else:
            query = (
                f"CALL vector_search.search({cypher_string_literal(index_name)}, $k, $query_vector) YIELD node, similarity\n"
                f"{where_clause}\nRETURN id(node) AS id, similarity AS score\nORDER BY similarity DESC\nLIMIT $top_k"
            )
        return self._execute_expanded_search(
            query, {"k": overfetch_k, "top_k": k, "query_vector": query_vector, "graph_name": graph_name},
            target=k, initial_width=overfetch_k, cap=_ENTITY_SEARCH_EXPANSION_CAP, width_param="k",
            key_fields=("id",), graph_scoped=graph_name is not None,
            log_label="Memgraph entity vector search", log_context=f"index={index_name}",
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
                f"CALL text_search.search({cypher_string_literal(index_name)}, $query_text, $k) YIELD node, score\n"
                f"WITH node, score, ({predicate}) AS matched\n"
                "WITH count(*) AS raw_hits,\n"
                "     [r IN collect(CASE WHEN matched THEN {node: node, score: score} ELSE null END) WHERE r IS NOT NULL] AS filtered\n"
                "UNWIND CASE WHEN size(filtered) > 0 THEN filtered ELSE [null] END AS row\n"
                "RETURN CASE WHEN row IS NULL THEN null ELSE id(row.node) END AS id,\n"
                "       CASE WHEN row IS NULL THEN null ELSE row.score END AS score,\n"
                "       raw_hits\n"
                "ORDER BY score DESC\nLIMIT $top_k"
            )
        else:
            query = (
                f"CALL text_search.search({cypher_string_literal(index_name)}, $query_text, $k) YIELD node, score\n"
                f"{where_clause}\nRETURN id(node) AS id, score\nORDER BY score DESC\nLIMIT $top_k"
            )
        params = {"query_text": _format_tantivy_query(query_text), "k": overfetch_k, "top_k": k, "graph_name": graph_name}
        try:
            first_rows = self.execute_query(query, params)
        except Exception as exc:
            if _is_missing_text_search(exc):
                return []
            raise
        return self._execute_expanded_search(
            query, params, target=k, initial_width=overfetch_k, cap=_ENTITY_SEARCH_EXPANSION_CAP,
            width_param="k", key_fields=("id",), graph_scoped=graph_name is not None,
            log_label="Memgraph entity keyword search", log_context=f"index={index_name}",
            first_rows=first_rows, on_empty_retry_error=lambda exc: [] if _is_missing_text_search(exc) else None,
        )

    def vector_search_community_reports(
        self, query_vector: list[float], graph_name: str, top_k: int = 3, level: int | None = None,
    ) -> list[dict]:
        """Search Memgraph community report vectors filtered by graph_name and optional level."""
        query = f"""
        CALL vector_search.search({cypher_string_literal("community-report-embeddings")}, $candidate_k, $query_vector)
        YIELD node AS c, similarity
        WITH c, similarity, (c:Community AND c.graph_name = $graph_name AND ($level IS NULL OR c.level = $level)) AS matched
        WITH count(*) AS raw_hits,
             [r IN collect(CASE WHEN matched THEN {{c: c, score: similarity}} ELSE null END) WHERE r IS NOT NULL] AS filtered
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
            query, {"candidate_k": initial_width, "top_k": top_k, "query_vector": query_vector, "graph_name": graph_name, "level": level},
            target=top_k, initial_width=initial_width, cap=_COMMUNITY_REPORT_SEARCH_EXPANSION_CAP,
            width_param="candidate_k", key_fields=("id", "level"), graph_scoped=graph_name is not None,
            log_label="Memgraph community report search", log_context=f"graph={graph_name} level={level}",
        )

    def _extra_validation_count_queries(self, graph_name: str | None = None) -> dict[str, str]:
        filt, _ = self._scope(graph_name)
        arrow = "->" if graph_name is not None else "-"
        return {
            "community_count": f"MATCH (c:Community{filt}) RETURN count(c) AS cnt",
            "community_report_count": f"MATCH (c:Community{filt}) WHERE c.report_text IS NOT NULL RETURN count(c) AS cnt",
            "entity_self_loop_count": f"MATCH (e:__Entity__{filt})-[r]{arrow}(e) WHERE type(r) <> 'IN_COMMUNITY' RETURN count(DISTINCT r) AS cnt",
        }
