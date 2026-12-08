"""Shared Cypher query templates for retrieval and community context."""

from __future__ import annotations

_ORDER_BY_SCORE = "ORDER BY score DESC, title\n"
DEFAULT_RETRIEVAL_LIMIT = 2**31 - 1

_REL_WEIGHT = "coalesce(r.weight, r.observation_count, r.strength, 1.0)"
_REL_ORDER = f"{_REL_WEIGHT} DESC, type(r) ASC, coalesce(neighbor.human_readable_id, neighbor.canonical_key, neighbor.id) ASC"

_TYPE_LABEL_EXPR = lambda var: (  # noqa: E731 - local expression template
    f"coalesce(CASE WHEN {var}.type <> '' THEN {var}.type ELSE null END, "
    f"head([label IN labels({var}) WHERE label <> '__Entity__']), 'Entity')"
)

_SOURCE_SELECT_UNRANKED = "    WITH DISTINCT chunk\n    ORDER BY chunk.id ASC\n"
_SOURCE_SELECT_RANKED = """    WITH DISTINCT chunk
    WITH chunk,
         CASE WHEN $query_vector IS NULL
                   OR chunk.embedding IS NULL
                   OR size(chunk.embedding) <> size($query_vector)
                   OR (chunk.embedding_input_fingerprint IS NOT NULL
                       AND chunk.embedding_content_fingerprint IS NOT NULL
                       AND chunk.embedding_input_fingerprint
                           <> chunk.embedding_content_fingerprint)
              THEN 0.0
              ELSE reduce(d = 0.0, i IN range(0, size($query_vector) - 1)
                          | d + $query_vector[i] * chunk.embedding[i])
         END AS source_score
    ORDER BY source_score DESC, chunk.id ASC
"""


def _edge_branch(direction: str) -> str:
    arrow = "-[r]->" if direction == "out" else "<-[r]-"
    src, tgt = ("node", "neighbor") if direction == "out" else ("neighbor", "node")
    return f"""    OPTIONAL MATCH (node){arrow}(neighbor)
    WHERE NOT neighbor:Chunk AND NOT neighbor:Document AND NOT neighbor:Community
      AND neighbor.graph_name = node.graph_name
      AND r.graph_name = node.graph_name
    WITH node, r, neighbor
    ORDER BY WEIGHT_PLACEHOLDER
    LIMIT $rel_limit
    RETURN collect(DISTINCT {{
        source_id: coalesce({src}.human_readable_id, {src}.canonical_key, {src}.id),
        source_name: coalesce({src}.name, {src}.description, {src}.id),
        target_id: coalesce({tgt}.human_readable_id, {tgt}.canonical_key, {tgt}.id),
        target_name: coalesce({tgt}.name, {tgt}.description, {tgt}.id),
        entity: {_TYPE_LABEL_EXPR('node')} + ': ' + coalesce(node.name, node.description, ''),
        rel: type(r),
        neighbor: {_TYPE_LABEL_EXPR('neighbor')} + ': ' + coalesce(neighbor.name, neighbor.description, ''),
        description: coalesce(r.description, ''),
        weight: coalesce(r.weight, r.observation_count, r.strength, 1.0),
        dir: '{direction}'
    }}) AS connections"""


_RETRIEVAL_EXPAND_CORE = f"""
CALL (node) {{
{_edge_branch('out')}
    UNION
{_edge_branch('in')}
}}
WITH node, score, connections
CALL (node) {{
    OPTIONAL MATCH (node)<-[source_rel:FROM_CHUNK]-(chunk:Chunk)
    WHERE chunk.graph_name = node.graph_name
      AND (source_rel.graph_name IS NULL OR source_rel.graph_name = node.graph_name)
{_SOURCE_SELECT_UNRANKED}    LIMIT $source_limit
    RETURN collect(chunk) AS selected_chunks
}}
"""


def _return_projection(*extra_columns: str) -> str:
    extra = "".join(f"       {col},\n" for col in extra_columns)
    return f"""RETURN node.name + ' (' + {_TYPE_LABEL_EXPR('node')} + ')' AS title,
       coalesce(node.human_readable_id, node.canonical_key, node.id) AS entity_id,
       coalesce(node.name, node.id) AS entity_name,
       labels(node) AS entity_labels,
       coalesce(node.description, '') AS entity_description,
       [c IN connections WHERE c.rel IS NOT NULL | c] AS relationship_records,
       [c IN connections WHERE c.rel IS NOT NULL |
           CASE c.dir
             WHEN 'out' THEN c.entity + ' -[' + c.rel + ']-> ' + c.neighbor
             ELSE c.neighbor + ' -[' + c.rel + ']-> ' + c.entity
           END] AS relationships,
       [s IN selected_chunks | s.text] AS source_text,
       [s IN selected_chunks | s.id] AS source_chunk_ids,
{extra}       score
"""


_LOCAL_CORE = _RETRIEVAL_EXPAND_CORE + _return_projection()

_DRIFT_CORE = (
    _RETRIEVAL_EXPAND_CORE
    + """OPTIONAL MATCH (node)-[community_rel:IN_COMMUNITY]->(c:Community)
WHERE c.graph_name = node.graph_name
  AND (community_rel.graph_name IS NULL OR community_rel.graph_name = node.graph_name)
WITH node, score, connections, selected_chunks,
     collect(DISTINCT {id: c.id, level: c.level, graph_name: c.graph_name, report_text: c.report_text}) AS communities
"""
    + _return_projection("communities")
)

COMMUNITY_CHILD_REPORT_QUERY = """
MATCH (child:Community)-[parent_rel:PARENT_COMMUNITY]->(c:Community {
    graph_name: $graph_name, id: $cid, level: $level
})
WHERE (parent_rel.graph_name IS NULL OR parent_rel.graph_name = $graph_name)
  AND child.graph_name = $graph_name AND child.level = $child_level AND child.report_text IS NOT NULL
RETURN child.id AS id, child.report_text AS report_text, child.level AS level,
       child.input_fingerprint AS input_fingerprint,
       coalesce(child.context_tokens_used, 0) AS context_tokens_used
ORDER BY context_tokens_used DESC, child.id
"""

COMMUNITY_REPORTS_BY_KEY_QUERY = """
UNWIND $keys AS key
MATCH (c:Community {graph_name: $graph_name, id: key.id, level: key.level})
WHERE c.report_text IS NOT NULL
RETURN c.id AS id, c.report_text AS report_text, c.level AS level, c.input_fingerprint AS input_fingerprint
ORDER BY c.level ASC
LIMIT $top_k
"""

_RANKED_CONTEXT_CORE = """
MATCH (c:Community {graph_name: $graph_name, id: $cid, level: $level})<-[membership:IN_COMMUNITY]-(e:__Entity__)
WHERE e.graph_name = $graph_name
  AND (membership.graph_name IS NULL OR membership.graph_name = $graph_name)
OPTIONAL MATCH (e)-[r]->(other:__Entity__)
WHERE e.graph_name = $graph_name AND other.graph_name = $graph_name AND r.graph_name = $graph_name
  AND size([(other)-[m:IN_COMMUNITY]->(c) WHERE m.graph_name IS NULL OR m.graph_name = $graph_name | m]) > 0
WITH e, r, other,
     SIZE([(e)-[r1]-(dn1) WHERE r1.graph_name = $graph_name AND dn1.graph_name = $graph_name
       AND NOT type(r1) IN ['IN_COMMUNITY', 'FROM_CHUNK', 'SOURCED_FROM'] | r1]) AS e_degree,
     SIZE([(other)-[r2]-(dn2) WHERE r2.graph_name = $graph_name AND dn2.graph_name = $graph_name
       AND NOT type(r2) IN ['IN_COMMUNITY', 'FROM_CHUNK', 'SOURCED_FROM'] | r2]) AS other_degree
RETURN e.id AS e_uid, coalesce(e.human_readable_id, e.canonical_key, e.id) AS e_id,
       coalesce(e.name, e.id) AS e_name, coalesce(e.description, '') AS e_description,
       labels(e) AS e_labels, e_degree, type(r) AS rel_type,
       coalesce(r.description, '') AS rel_description, coalesce(r.observation_count, 1) AS observation_count,
       e_degree + other_degree AS combined_degree, other.id AS other_uid,
       coalesce(other.human_readable_id, other.canonical_key, other.id) AS other_id,
       coalesce(other.name, other.id) AS other_name, coalesce(other.description, '') AS other_description,
       labels(other) AS other_labels, other_degree
ORDER BY combined_degree DESC, observation_count DESC, type(r) ASC
"""

COMMUNITY_MEMBER_GRAPH_QUERY = """
MATCH (c:Community {graph_name: $graph_name, id: $community_id, level: $level})<-[membership:IN_COMMUNITY]-(e:__Entity__)
WHERE e.graph_name = $graph_name AND (membership.graph_name IS NULL OR membership.graph_name = $graph_name)
WITH e, SIZE([(e)-[r1]-(dn) WHERE r1.graph_name = $graph_name AND dn.graph_name = $graph_name
       AND NOT type(r1) IN ['IN_COMMUNITY', 'FROM_CHUNK', 'SOURCED_FROM'] | r1]) AS degree
ORDER BY degree DESC, coalesce(e.human_readable_id, e.canonical_key, e.id) ASC
LIMIT $member_limit
WITH collect({node: e, degree: degree}) AS member_rows
WITH member_rows, [row IN member_rows | coalesce(row.node.human_readable_id, row.node.canonical_key, row.node.id)] AS member_ids
WITH member_rows, member_ids, [row IN member_rows | {
    id: coalesce(row.node.human_readable_id, row.node.canonical_key, row.node.id),
    name: coalesce(row.node.name, row.node.description, row.node.id),
    labels: labels(row.node), description: coalesce(row.node.description, ''), degree: row.degree
}] AS members
UNWIND member_rows AS member_row
WITH members, member_ids, member_row.node AS member
OPTIONAL MATCH (member)-[r]->(neighbor:__Entity__)
WHERE neighbor.graph_name = $graph_name AND r.graph_name = $graph_name
  AND coalesce(neighbor.human_readable_id, neighbor.canonical_key, neighbor.id) IN member_ids
  AND NOT neighbor:Community AND NOT neighbor:Chunk AND NOT neighbor:Document
RETURN members, size(members) AS member_count,
       collect(DISTINCT CASE WHEN r IS NULL THEN null ELSE {
           source: coalesce(member.human_readable_id, member.canonical_key, member.id),
           target: coalesce(neighbor.human_readable_id, neighbor.canonical_key, neighbor.id),
           type: type(r), description: coalesce(r.description, ''),
           weight: coalesce(r.weight, r.observation_count, r.strength, 1.0)
       } END) AS edges,
       count(r) AS edge_count
"""


def set_retrieval_limit_defaults(parameters: dict) -> None:
    """Populate rel_limit and source_limit defaults when omitted."""
    parameters.setdefault("rel_limit", DEFAULT_RETRIEVAL_LIMIT)
    parameters.setdefault("source_limit", DEFAULT_RETRIEVAL_LIMIT)


def _build_retrieval_query(core: str, *, order_by_score: bool, rank_sources: bool) -> str:
    query = core.replace("WEIGHT_PLACEHOLDER", _REL_ORDER)
    if rank_sources:
        query = query.replace(_SOURCE_SELECT_UNRANKED, _SOURCE_SELECT_RANKED)
    return query + (_ORDER_BY_SCORE if order_by_score else "")


def local_retrieval_query(*, order_by_score: bool, rank_sources: bool = False) -> str:
    """Build local-search retrieval query with optional score tie-break and source ranking."""
    return _build_retrieval_query(_LOCAL_CORE, order_by_score=order_by_score, rank_sources=rank_sources)


def drift_retrieval_query(*, order_by_score: bool, rank_sources: bool = False) -> str:
    """Build DRIFT-search retrieval query with optional score tie-break and source ranking."""
    return _build_retrieval_query(_DRIFT_CORE, order_by_score=order_by_score, rank_sources=rank_sources)


def ranked_context_query() -> str:
    """Return degree-ranked community context query."""
    return _RANKED_CONTEXT_CORE
