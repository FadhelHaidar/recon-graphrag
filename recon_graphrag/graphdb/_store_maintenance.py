"""Embedding lookup and summary persistence mixin for BaseGraphStore."""

from __future__ import annotations

from typing import Any


class _StoreMaintenanceMixin:
    """Backend-neutral Cypher queries for embeddings and entity/relationship summaries."""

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
