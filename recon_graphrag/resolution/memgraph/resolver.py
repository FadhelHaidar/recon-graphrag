"""Memgraph-specific entity resolution implementation without APOC."""

from __future__ import annotations

import logging
from copy import copy
from dataclasses import replace

from recon_graphrag.graphdb._provenance import build_uid, property_list, raw_descriptions
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.store_base import QueryExecutor
from recon_graphrag.resolution.base import BaseEntityResolver, preflight_merge_ownership
from recon_graphrag.resolution.candidates import _EntityRecord, _first_property_value, _normalize_name

logger = logging.getLogger(__name__)
_STRUCTURAL_REL_TYPES = frozenset({"FROM_CHUNK", "SUBJECT_OF", "IN_COMMUNITY"})
_SCALAR_BOOKKEEPING_KEYS = ("title", "created", "updated")


class MemgraphEntityResolver(BaseEntityResolver):
    """Merge duplicate Memgraph __Entity__ nodes inside pure Cypher transactions."""

    _node_id_fn = "id"
    _default_node_id = 0
    _merge_log_prefix = "merge group"

    def _prepare_merge_group(self, group: list[_EntityRecord]) -> list[_EntityRecord] | None:
        sorted_group = sorted(group, key=lambda e: len(e.resolve_value) if e.resolve_value else 0, reverse=True)
        return None if len(sorted_group) < 2 else sorted_group

    def _merge_group_in_tx(self, group: list[_EntityRecord], resolve_property: str, executor: QueryExecutor) -> bool:
        scoped = copy(self)
        scoped.graph_store = executor
        return scoped._merge_group_once(group, resolve_property)

    def _merge_group_once(self, group: list[_EntityRecord], resolve_property: str) -> bool:
        rows = self.graph_store.execute_query(
            "MATCH (n:__Entity__) WHERE id(n) IN $node_ids AND n.graph_name = $graph_name "
            "RETURN id(n) AS node_id, properties(n) AS props",
            {"node_ids": [e.node_id for e in group], "graph_name": group[0].graph_name},
        )
        if (fresh_group := self._fresh_group(group, rows, resolve_property)) is None:
            return False
        preflight_merge_ownership(self.graph_store, [fresh_group], "id")
        self._merge_group_records(fresh_group, resolve_property)
        return True

    def _fresh_group(self, group: list[_EntityRecord], rows: list[dict], resolve_property: str) -> list[_EntityRecord] | None:
        expected = {e.node_id: e for e in group}
        rows_by_id = {r.get("node_id"): r.get("props") or {} for r in rows}
        if missing := sorted(set(expected) - set(rows_by_id), key=str):
            logger.warning("skipping stale merge group: graph_name=%s canonical_entity_id=%s missing_node_ids=%s", group[0].graph_name, group[0].entity_id, missing)
            return None
        if unexpected := sorted(set(rows_by_id) - set(expected), key=str):
            logger.warning("skipping stale merge group: graph_name=%s canonical_entity_id=%s unexpected_node_ids=%s", group[0].graph_name, group[0].entity_id, unexpected)
            return None
        fresh_group = []
        for entity in group:
            props = rows_by_id[entity.node_id]
            if props.get("id") != entity.entity_id or props.get("graph_name") != entity.graph_name:
                logger.warning("skipping stale merge group: graph_name=%s canonical_entity_id=%s node_id=%s", group[0].graph_name, group[0].entity_id, entity.node_id)
                return None
            raw_val = _first_property_value(props.get(resolve_property))
            val = "" if raw_val is None else str(raw_val)
            fresh_group.append(replace(entity, resolve_value=val, normalized_value=_normalize_name(val), properties=props))
        return fresh_group

    def _merge_group_records(self, sorted_group: list[_EntityRecord], resolve_property: str) -> None:
        node_ids = [e.node_id for e in sorted_group]
        canonical = sorted_group[0]
        canonical_eid, canonical_name = canonical.entity_id, canonical.resolve_value
        aliases = list({e.resolve_value for e in sorted_group if e.resolve_value and e.resolve_value != canonical_name})
        canonical_id, other_ids = node_ids[0], node_ids[1:]
        if not other_ids:
            return

        combined = self._combine_property_rows([e.properties for e in sorted_group])
        for key in _SCALAR_BOOKKEEPING_KEYS:
            if key in combined:
                cval = _first_property_value(canonical.properties.get(key))
                combined[key] = cval if cval is not None else _first_property_value(combined[key])
        combined.update({
            "id": canonical_eid, "graph_name": canonical.graph_name,
            "uid": build_uid(canonical.graph_name, canonical_eid),
            "description_sources": property_list(combined.get("description_sources")),
            "embedding": None, "embedding_input_fingerprint": None,
            "embedding_content_fingerprint": None, "embedding_model_fingerprint": None,
            resolve_property: canonical_name,
        })
        if ckey := _first_property_value(canonical.properties.get("canonical_key")):
            combined["canonical_key"] = ckey
        if crid := _first_property_value(canonical.properties.get("human_readable_id")):
            combined["human_readable_id"] = crid
        if summary := self._merge_summaries.get(canonical_eid):
            combined.update(summary)
            combined["descriptions"] = list(dict.fromkeys(t for e in sorted_group for t in raw_descriptions(e.properties) if t))
            combined["observation_count"] = len(combined["descriptions"])
        combined.update({
            "description_summary_status": None, "description_input_fingerprint": None,
            "description_summary_error": None, "description_summary_updated": None,
        })
        if aliases:
            existing = combined.get("aliases", [])
            combined["aliases"] = list(dict.fromkeys((existing if isinstance(existing, list) else [existing]) + aliases))

        written = self.graph_store.execute_query(
            "MATCH (n) WHERE id(n) = $canonical_id SET n += $props RETURN id(n) AS merged_id",
            {"canonical_id": canonical_id, "props": combined},
        )
        if len(written) != 1:
            raise RuntimeError(
                f"Merge invariant violated: canonical entity {canonical_eid!r} in graph {canonical.graph_name!r} was not updated."
            )

        self._rewire_relationships(canonical_id, other_ids)
        self.graph_store.execute_query(
            "MATCH (c:Claim {graph_name: $graph_name}) WHERE c.object_entity_id IN $losing_entity_ids "
            "SET c.object_entity_id = $canonical_entity_id",
            {"graph_name": canonical.graph_name, "losing_entity_ids": [e.entity_id for e in sorted_group[1:]], "canonical_entity_id": canonical_eid},
        )
        self._delete_losers(canonical.graph_name, other_ids)

    def _delete_losers(self, graph_name: str, other_ids: list[int]) -> None:
        rows = self.graph_store.execute_query(
            "MATCH (n) WHERE id(n) IN $other_ids OPTIONAL MATCH (n)-[r]-() WITH n, count(r) AS degree WHERE degree = 0 DELETE n RETURN count(*) AS deleted",
            {"other_ids": other_ids},
        )
        deleted = rows[0].get("deleted", 0) if rows else 0
        if deleted != len(other_ids):
            raise RuntimeError(
                f"Merge invariant violated: expected to delete {len(other_ids)} merged entities in graph {graph_name!r}, deleted {deleted}."
            )

    def _combine_properties(self, node_ids: list[int]) -> dict:
        rows = self.graph_store.execute_query("MATCH (n) WHERE id(n) IN $node_ids RETURN id(n) AS node_id, properties(n) AS props", {"node_ids": node_ids})
        return self._combine_property_rows([row.get("props", {}) or {} for row in rows])

    @staticmethod
    def _combine_property_rows(rows: list[dict]) -> dict:
        combined: dict = {}
        for props in rows:
            for key, value in props.items():
                if key not in combined:
                    combined[key] = list(value) if isinstance(value, list) else value
                elif isinstance(combined[key], list) and isinstance(value, list):
                    combined[key].extend(v for v in value if v not in combined[key])
                elif isinstance(combined[key], list):
                    if value not in combined[key]:
                        combined[key].append(value)
                elif isinstance(value, list):
                    combined[key] = [combined[key]] + [i for i in value if i != combined[key]]
                elif combined[key] != value:
                    combined[key] = [combined[key], value]
        return combined

    def _rewire_relationships(self, canonical_id: int, other_ids: list[int]) -> None:
        merged_ids = [canonical_id] + other_ids
        type_rows = self.graph_store.execute_query(
            "MATCH (n)-[r]-(other) WHERE id(n) IN $other_ids RETURN DISTINCT type(r) AS rel_type, id(n) AS node_id",
            {"other_ids": other_ids},
        )
        types_by_node: dict = {}
        for row in type_rows:
            if row.get("rel_type") and row.get("node_id") is not None:
                types_by_node.setdefault(row["node_id"], []).append(row["rel_type"])
        for node_id, rel_types in types_by_node.items():
            for rel_type in set(rel_types):
                escaped = escape_cypher_identifier(rel_type)
                structural = rel_type in _STRUCTURAL_REL_TYPES
                for incoming in (False, True):
                    self._rewire_edges(
                        node_id=node_id, canonical_id=canonical_id, merged_ids=merged_ids,
                        escaped_rel=escaped, incoming=incoming, structural=structural,
                    )

    def _rewire_edges(
        self, *, node_id: int, canonical_id: int, merged_ids: list[int],
        escaped_rel: str, incoming: bool, structural: bool,
    ) -> None:
        """Retarget external edges in one direction to canonical_id and delete self-edges."""
        bound_var, other_var = ("target", "source") if incoming else ("source", "target")
        merge_pattern = f"(source)-[new_r:{escaped_rel}]->(canonical)" if incoming else f"(canonical)-[new_r:{escaped_rel}]->(target)"
        params = {"node_id": node_id, "canonical_id": canonical_id, "merged_ids": merged_ids}
        if structural:
            self.graph_store.execute_query(
                f"""
                MATCH (source)-[r:{escaped_rel}]->(target)
                WHERE id({bound_var}) = $node_id
                WITH r, {other_var}, properties(r) AS rel_props
                MATCH (canonical) WHERE id(canonical) = $canonical_id
                WITH r, {other_var}, canonical, rel_props
                WHERE NOT id({other_var}) IN $merged_ids
                MERGE {merge_pattern}
                SET new_r += rel_props
                DELETE r
                """,
                params,
            )
        else:
            self.graph_store.execute_query(
                f"""
                MATCH (source)-[r:{escaped_rel}]->(target)
                WHERE id({bound_var}) = $node_id
                WITH r, {other_var}, properties(r) AS rel_props
                MATCH (canonical) WHERE id(canonical) = $canonical_id
                WITH r, {other_var}, canonical, rel_props
                WHERE NOT id({other_var}) IN $merged_ids
                MERGE {merge_pattern}
                WITH r, new_r, rel_props,
                     new_r.id AS existing_id, new_r.created AS existing_created,
                     new_r.canonical_key AS existing_canonical_key,
                     coalesce(new_r.source_chunk_ids, []) AS existing_chunks,
                     coalesce(new_r.descriptions, CASE WHEN new_r.description IS NULL THEN [] ELSE [new_r.description] END) AS existing_descriptions,
                     coalesce(new_r.description_sources, []) AS existing_description_sources,
                     coalesce(new_r.strength_sources, []) AS existing_strength_sources,
                     new_r.strength AS existing_strength
                SET new_r += rel_props
                WITH r, new_r, rel_props, existing_id, existing_created, existing_canonical_key,
                     existing_strength, existing_description_sources, existing_strength_sources,
                     reduce(acc = [], item IN existing_chunks + coalesce(rel_props.source_chunk_ids, []) |
                       CASE WHEN item IN acc THEN acc ELSE acc + [item] END) AS merged_chunks,
                     reduce(acc = [], item IN existing_descriptions +
                       coalesce(rel_props.descriptions, CASE WHEN rel_props.description IS NULL THEN [] ELSE [rel_props.description] END) |
                       CASE WHEN item IS NULL OR trim(toString(item)) = '' OR item IN acc THEN acc ELSE acc + [item] END) AS merged_descriptions
                SET new_r.description_sources = reduce(acc = [], item IN existing_description_sources + coalesce(rel_props.description_sources, []) |
                      CASE WHEN item IN acc THEN acc ELSE acc + [item] END),
                    new_r.strength_sources = reduce(acc = [], item IN existing_strength_sources + coalesce(rel_props.strength_sources, []) |
                      CASE WHEN item IN acc THEN acc ELSE acc + [item] END),
                    new_r.id = coalesce(existing_id, rel_props.id),
                    new_r.created = coalesce(existing_created, rel_props.created),
                    new_r.canonical_key = coalesce(existing_canonical_key, rel_props.canonical_key),
                    new_r.source_chunk_ids = merged_chunks,
                    new_r.observation_count = size(merged_chunks),
                    new_r.weight = toFloat(size(merged_chunks)),
                    new_r.descriptions = merged_descriptions,
                    new_r.description = reduce(text = '', item IN merged_descriptions | text + CASE WHEN text = '' THEN '' ELSE '\n' END + item),
                    new_r.description_summary_status = null, new_r.description_input_fingerprint = null,
                    new_r.description_summary_error = null, new_r.description_summary_updated = null,
                    new_r.description_summary_fallback = true,
                    new_r.strength = CASE WHEN existing_strength IS NULL THEN rel_props.strength
                      WHEN rel_props.strength IS NULL THEN existing_strength
                      WHEN existing_strength >= rel_props.strength THEN existing_strength ELSE rel_props.strength END
                DELETE r
                """,
                params,
            )
        self.graph_store.execute_query(
            f"MATCH (source)-[r:{escaped_rel}]->(target) WHERE id({bound_var}) = $node_id AND id({other_var}) IN $merged_ids DELETE r",
            {"node_id": node_id, "merged_ids": merged_ids},
        )
