"""Cypher graph writer shared by all Cypher-compatible backends.

Maps the neutral GraphDocument into the graph using Cypher MERGE queries. The
Cypher is identical across Neo4j and Memgraph, so a single writer serves both;
backend dialect differences live in the graph store, not here.

Writing a document replaces that document's previous contribution in its
``graph_name``: new records are written first, then evidence, claims, chunks,
relationships, entities, and description text that only the old version
supplied are removed. Contributions from other documents and graph names are
left untouched. Relationship chunk provenance, and description text per
document, are recomputed from surviving contributions rather than accumulated.

Preserves the graph shape expected by retrieval, embedding, and community
detection:

- (:Document)
- (:Chunk)
- (:Chunk)-[:PART_OF]->(:Document)
- (:Chunk)-[:FROM_CHUNK]->(:__Entity__)
- (:__Entity__:DomainLabel)
- (:__Entity__)-[:DOMAIN_RELATIONSHIP]->(:__Entity__)
"""

from __future__ import annotations

import logging
import time
from copy import copy
from typing import Any
from uuid import uuid4

from recon_graphrag.extraction.types import GraphDocument
from recon_graphrag.graphdb._provenance import build_uid as _build_uid
from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.store_base import (
    WRITE_RETRY_ATTEMPTS as _WRITE_RETRY_ATTEMPTS,
)
from recon_graphrag.graphdb.store_base import (
    WRITE_RETRY_DELAY_SECONDS as _WRITE_RETRY_DELAY_SECONDS,
)
from recon_graphrag.graphdb.store_base import (
    is_retryable_write_error,
)
from recon_graphrag.pipelines._writer_rows import (  # noqa: F401
    _accessible_entries,
    _confirmed,
    _description_entries,
    _DocumentState,
    _EntityLock,
    _joined,
    _LockClosureConflict,
    _merge_contributions,
    _relationship_key,
    _relationship_row_identity,
    _replace_strength,
    _surviving_chunk_ids,
    adopt_key_relationships,
    build_chunk_rows,
    build_claim_rows,
    build_document_rows,
    build_entity_rows,
    build_evidence_link_rows,
    build_rebuild_entity_rows,
    build_rebuild_relationship_rows,
    build_relationship_rows,
    collect_reference_entity_ids,
    collect_state_entity_ids,
    group_by_type,
    group_entity_rows_by_type,
    orphan_cleanup_candidates,
    summary_reset_clause,
)
from recon_graphrag.pipelines._writer_validation import (  # noqa: F401
    _CHUNK_METADATA_RESERVED,
    _DOCUMENT_METADATA_RESERVED,
    _ENTITY_PROPERTIES_RESERVED,
    _RELATIONSHIP_PROPERTIES_RESERVED,
    _SDK_OWNED_KEYS,
    assert_entity_lock_closure,
    incoming_entity_ids,
    raise_missing_entity_reference,
    read_locked_entity_ids,
    reject_ambiguous_entity_identities,
    reject_duplicate_relationship_identities,
    reject_relationship_id_collisions,
    reject_reserved_keys,
    require_document_graph,
    require_relationship_id,
    validate_document_scope,
    validate_incoming_claim_ids,
    validate_incoming_relationship_ids,
    validate_references,
    validate_stored_relationship_ids,
)

logger = logging.getLogger(__name__)

# Transient SDK marker that serializes concurrent writers sharing an entity.
_WRITE_LOCK_PROPERTY = "__recon_write_lock"

# Identity probe shared by reference and ambiguity checks.
_ENTITY_ID_LOOKUP_QUERY = """
UNWIND $entity_ids AS id
MATCH (e:__Entity__ {id: id, graph_name: $graph_name})
RETURN e.id AS id
"""


def _is_retryable_write_error(error: BaseException) -> bool:
    """Return whether a fresh document transaction can resolve the conflict."""
    return isinstance(error, _LockClosureConflict) or is_retryable_write_error(error)


class CypherGraphWriter:
    """Write GraphDocument records to a Cypher graph store."""

    _incoming_entity_ids = staticmethod(incoming_entity_ids)
    _read_locked_entity_ids = staticmethod(read_locked_entity_ids)
    _raise_missing_entity_reference = staticmethod(raise_missing_entity_reference)
    _require_document_graph = staticmethod(require_document_graph)
    _validate_incoming_claim_ids = staticmethod(validate_incoming_claim_ids)
    _require_relationship_id = staticmethod(require_relationship_id)
    _assert_entity_lock_closure = staticmethod(assert_entity_lock_closure)
    _reject_reserved_keys = staticmethod(reject_reserved_keys)
    _validate_document_scope = staticmethod(validate_document_scope)
    _validate_incoming_relationship_ids = staticmethod(validate_incoming_relationship_ids)
    _validate_stored_relationship_ids = staticmethod(validate_stored_relationship_ids)
    _reject_duplicate_relationship_identities = staticmethod(
        reject_duplicate_relationship_identities
    )
    _reject_relationship_id_collisions = staticmethod(reject_relationship_id_collisions)
    _reject_ambiguous_entity_identities = staticmethod(reject_ambiguous_entity_identities)
    _entity_rows = staticmethod(build_entity_rows)
    _relationship_rows = staticmethod(build_relationship_rows)
    _rebuild_relationship_rows = staticmethod(build_rebuild_relationship_rows)
    _rebuild_entity_rows = staticmethod(build_rebuild_entity_rows)
    _document_rows = staticmethod(build_document_rows)
    _chunk_rows = staticmethod(build_chunk_rows)
    _evidence_link_rows = staticmethod(build_evidence_link_rows)
    _claim_rows = staticmethod(build_claim_rows)
    _adopt_key_relationships = staticmethod(adopt_key_relationships)
    _group_by_type = staticmethod(group_by_type)

    def __init__(self, graph_store: GraphStore):
        self.graph_store = graph_store

    def write_graph_document(self, graph_document: GraphDocument) -> dict[str, int]:
        """Persist one GraphDocument atomically when transactions are supported."""
        transaction = getattr(self.graph_store, "_transaction", None)
        if transaction is None:
            return self._write_document(graph_document)
        # One transaction per document, so a mid-write failure leaves nothing
        # behind. A store without the hook keeps the auto-commit path.
        for attempt in range(1, _WRITE_RETRY_ATTEMPTS + 1):
            try:
                with transaction() as executor:
                    scoped = copy(self)
                    scoped.graph_store = executor
                    return scoped._write_document(
                        graph_document, synchronized=True
                    )
            except Exception as error:
                retryable = _is_retryable_write_error(error)
                if not retryable or attempt == _WRITE_RETRY_ATTEMPTS:
                    raise
                logger.warning(
                    "write rolled back: document_id=%s attempt=%s/%s error=%s: %s",
                    graph_document.document.id,
                    attempt,
                    _WRITE_RETRY_ATTEMPTS,
                    type(error).__name__,
                    error,
                )
                time.sleep(_WRITE_RETRY_DELAY_SECONDS * attempt)
        raise AssertionError("unreachable: retry loop exhausted without raising")

    def _write_document(
        self,
        graph_document: GraphDocument,
        *,
        synchronized: bool = False,
    ) -> dict[str, int]:
        self._reject_reserved_keys(graph_document)
        self._validate_document_scope(graph_document)
        self._validate_incoming_relationship_ids(graph_document)
        self._validate_incoming_claim_ids(graph_document)
        # Lock every shared identity before the state that rebuilds shared
        # contributions is read. The auto-commit path keeps its weaker
        # contract, because a lock there is released before the write.
        entity_lock = (
            self._lock_entity_identities(graph_document)
            if synchronized
            else None
        )
        state = self._read_document_state(graph_document)
        if entity_lock is not None:
            self._assert_entity_lock_closure(
                graph_document, state, entity_lock
            )
        self._reject_reference_entity_ambiguity(graph_document, state)
        targets = self._read_relationship_targets(graph_document)
        self._reject_duplicate_relationship_identities(
            graph_document, state, targets
        )
        self._adopt_key_relationships(
            graph_document.document.graph_name, state, targets
        )
        self._validate_stored_relationship_ids(
            graph_document.document.graph_name, state
        )
        id_rows = self._read_relationship_ids(graph_document, state)
        self._reject_relationship_id_collisions(graph_document, id_rows)
        entity_rows = self._entity_rows(graph_document, state)
        relationship_rows = self._relationship_rows(graph_document, state)

        rebuild_relationships = self._rebuild_relationship_rows(
            graph_document, state, relationship_rows
        )
        # Validate removed contributions too, before the first mutation.
        # Reconcile reuses these rows; recompute only on a transaction retry.
        rebuild_entities = self._rebuild_entity_rows(
            graph_document, state, entity_rows
        )
        self._validate_references(graph_document, state)
        documents = self._write_documents([graph_document.document])
        chunks = self._write_chunks(graph_document.chunks)
        entities = self._write_entities(graph_document.entities, entity_rows)
        evidence_links = self._write_evidence_links(graph_document.evidence_links)
        relationships = self._write_relationships(
            graph_document, relationship_rows, rebuild_relationships
        )
        claims = self._write_claims(graph_document.claims)
        self._reconcile(
            graph_document,
            state,
            entity_rows,
            relationship_rows,
            rebuild_relationships,
            rebuild_entities,
        )

        if entity_lock is not None:
            self._release_entity_locks(entity_lock)

        # A receipt of what the database confirmed, not of what was submitted.
        return {
            "documents": documents,
            "chunks": chunks,
            "entities": entities,
            "relationships": relationships,
            "evidence_links": evidence_links,
            "claims": claims,
        }

    def _lock_entity_identities(
        self, graph_document: GraphDocument
    ) -> _EntityLock | None:
        """Lock every entity identity that this write can read or change."""
        submitted = {
            entity.id
            for entity in graph_document.entities
            if isinstance(entity.id, str)
        }
        prior_ids = self._discover_prior_entity_ids(graph_document)
        locked_ids = submitted | self._incoming_entity_ids(graph_document)
        locked_ids |= prior_ids
        if not locked_ids:
            return None
        graph_name = graph_document.document.graph_name
        rows = [
            {
                "id": entity_id,
                "graph_name": graph_name,
                "uid": _build_uid(graph_name, entity_id),
                "create": entity_id in submitted,
            }
            for entity_id in sorted(locked_ids)
        ]
        token = uuid4().hex
        result = self.graph_store.execute_query(
            f"""
            UNWIND $rows AS row
            WITH row ORDER BY row.id
            CALL {{
              WITH row
              OPTIONAL MATCH (e:__Entity__ {{id: row.id, graph_name: row.graph_name}})
              FOREACH (_ IN CASE WHEN e IS NULL AND row.create THEN [1] ELSE [] END |
                MERGE (n:__Entity__ {{id: row.id, graph_name: row.graph_name}})
                ON CREATE SET n.uid = row.uid, n.created = $now
              )
              WITH row
              MATCH (e:__Entity__ {{id: row.id, graph_name: row.graph_name}})
              SET e.{_WRITE_LOCK_PROPERTY} = $token
              RETURN e.id AS locked_id
            }}
            RETURN collect(locked_id) AS locked, size($rows) AS requested
            """,
            {"rows": rows, "token": token, "now": int(time.time() * 1000)},
        )
        locked = self._read_locked_entity_ids(result, len(rows))
        missing = {
            row["id"] for row in rows if not row["create"]
        } - locked
        if missing:
            missing_prior = missing & prior_ids
            if missing_prior:
                raise _LockClosureConflict(
                    f"Entity lock closure conflict in graph {graph_name!r}: "
                    f"previous entit(ies) {', '.join(sorted(missing_prior))} "
                    "are no longer present; retry the write."
                )
            self._raise_missing_entity_reference(graph_document, missing)
        created = {row["id"] for row in rows if row["create"]} - locked
        if created:
            raise _LockClosureConflict(
                f"Entity lock closure conflict in graph {graph_name!r}: "
                f"submitted entit(ies) {', '.join(sorted(created))} did not "
                "report a lock; retry the write."
            )
        return _EntityLock(graph_name, token, tuple(sorted(locked)))

    def _discover_prior_entity_ids(
        self, graph_document: GraphDocument
    ) -> set[str]:
        """Read only the identities the previous document version can reach."""
        chunk_ids = self._read_prior_chunk_ids(graph_document)
        prior_ids: set[str] = set()
        if chunk_ids:
            for row in self.graph_store.execute_query(
                """
                UNWIND $chunk_ids AS chunk_id
                MATCH (c:Chunk {id: chunk_id, graph_name: $graph_name})
                OPTIONAL MATCH (c)-[:FROM_CHUNK]->(evidence_entity:__Entity__)
                OPTIONAL MATCH (cl:Claim {graph_name: $graph_name})-[:SOURCED_FROM]->(c)
                OPTIONAL MATCH (cl)-[:SUBJECT_OF]->(claim_entity:__Entity__)
                RETURN evidence_entity.id AS evidence_id,
                       claim_entity.id AS claim_id,
                       cl.object_entity_id AS claim_object_id
                """,
                {
                    "graph_name": graph_document.document.graph_name,
                    "chunk_ids": chunk_ids,
                },
            ):
                prior_ids.update(
                    entity_id
                    for entity_id in (
                        row.get("evidence_id"),
                        row.get("claim_id"),
                        row.get("claim_object_id"),
                    )
                    if isinstance(entity_id, str) and entity_id
                )
        relationship_ids = [
            relationship.id
            for relationship in graph_document.relationships
            if isinstance(relationship.id, str) and relationship.id
        ]
        if not chunk_ids and not relationship_ids:
            return prior_ids
        for row in self.graph_store.execute_query(
            """
            MATCH (s:__Entity__ {graph_name: $graph_name})-[r]->(t:__Entity__ {graph_name: $graph_name})
            WHERE r.graph_name = $graph_name
              AND (r.id IN $relationship_ids
                   OR any(chunk IN coalesce(r.source_chunk_ids, []) WHERE chunk IN $chunk_ids))
            RETURN DISTINCT s.id AS source_id, t.id AS target_id
            """,
            {
                "graph_name": graph_document.document.graph_name,
                "chunk_ids": chunk_ids,
                "relationship_ids": relationship_ids,
            },
        ):
            prior_ids.update(
                entity_id
                for entity_id in (row.get("source_id"), row.get("target_id"))
                if isinstance(entity_id, str) and entity_id
            )
        return prior_ids

    def _read_prior_chunk_ids(self, graph_document: GraphDocument) -> list[str]:
        return [
            row["id"]
            for row in self.graph_store.execute_query(
                """
                    MATCH (d:Document {id: $document_id, graph_name: $graph_name})
                    MATCH (c:Chunk {graph_name: $graph_name})-[:PART_OF]->(d)
                    RETURN c.id AS id
                    """,
                {
                    "graph_name": graph_document.document.graph_name,
                    "document_id": graph_document.document.id,
                },
            )
        ]

    def _release_entity_locks(self, entity_lock: _EntityLock) -> None:
        if not entity_lock.ids:
            return
        self.graph_store.execute_query(
            f"""
            UNWIND $ids AS id
            MATCH (e:__Entity__ {{id: id, graph_name: $graph_name}})
            WHERE e.{_WRITE_LOCK_PROPERTY} = $token
            REMOVE e.{_WRITE_LOCK_PROPERTY}
            RETURN count(*) AS released
            """,
            {
                "ids": list(entity_lock.ids),
                "graph_name": entity_lock.graph_name,
                "token": entity_lock.token,
            },
        )

    def _read_relationship_targets(
        self, graph_document: GraphDocument
    ) -> list[dict[str, Any]]:
        """Read stored edges for submitted logical keys across all scopes."""
        graph_name = graph_document.document.graph_name
        targets: list[dict[str, Any]] = []
        for rel_type, group in self._group_by_type(
            graph_document.relationships
        ).items():
            rel_label = escape_cypher_identifier(rel_type)
            rows = self.graph_store.execute_query(
                f"""
                UNWIND $relationship_keys AS row
                MATCH (s:__Entity__ {{id: row.source_id, graph_name: $graph_name}})
                MATCH (t:__Entity__ {{id: row.target_id, graph_name: $graph_name}})
                MATCH (s)-[r:{rel_label}]->(t)
                RETURN row.source_id AS source_id,
                       row.target_id AS target_id,
                       $rel_type AS type,
                       r.id AS id,
                       r.graph_name AS rel_graph_name,
                       coalesce(r.source_chunk_ids, []) AS source_chunk_ids,
                       r.descriptions AS descriptions,
                       r.description_sources AS description_sources,
                       r.description AS description,
                       r.description_summary_status AS description_summary_status,
                       r.strength AS strength,
                       r.strength_sources AS strength_sources,
                       r.properties AS properties
                """,
                {
                    "graph_name": graph_name,
                    "rel_type": rel_type,
                    "relationship_keys": [
                        {"source_id": source_id, "target_id": target_id}
                        for source_id, target_id in dict.fromkeys(
                            (rel.source_id, rel.target_id) for rel in group
                        )
                    ],
                },
            )
            targets.extend(rows or [])
        return targets

    def _read_relationship_ids(
        self, graph_document: GraphDocument, state: _DocumentState
    ) -> list[dict[str, Any]]:
        """Read edges that rebuild and cleanup can reach by ID inside this graph."""
        graph_name = graph_document.document.graph_name
        ids = sorted(
            {
                row["id"]
                for row in state.relationships
                if isinstance(row.get("id"), str)
            }
            | {rel.id for rel in graph_document.relationships}
        )
        if not ids:
            return []
        rows = list(
            self.graph_store.execute_query(
                """
                UNWIND $relationship_ids AS id
                MATCH (s:__Entity__ {graph_name: $graph_name})-[r]->(t:__Entity__ {graph_name: $graph_name})
                WHERE r.graph_name = $graph_name AND r.id = id
                RETURN r.id AS id, s.id AS source_id, t.id AS target_id,
                       type(r) AS type
                """,
                {"graph_name": graph_name, "relationship_ids": ids},
            )
        )
        return rows

    def _validate_references(
        self, graph_document: GraphDocument, state: _DocumentState
    ) -> None:
        validate_references(graph_document, state, self._existing_entity_ids)

    def _existing_entity_ids(
        self, graph_name: str, entity_ids: list[str]
    ) -> set[str]:
        return {
            row["id"]
            for row in self.graph_store.execute_query(
                _ENTITY_ID_LOOKUP_QUERY,
                {"graph_name": graph_name, "entity_ids": entity_ids},
            )
        }

    def _read_document_state(self, graph_document: GraphDocument) -> _DocumentState:
        """Read what this document previously contributed before any write."""
        document = graph_document.document
        params = {"graph_name": document.graph_name, "document_id": document.id}

        state = _DocumentState(
            chunk_ids=self._read_prior_chunk_ids(graph_document),
            evidence=list(
                self.graph_store.execute_query(
                    """
                    MATCH (d:Document {id: $document_id, graph_name: $graph_name})
                    MATCH (c:Chunk {graph_name: $graph_name})-[:PART_OF]->(d)
                    MATCH (c)-[:FROM_CHUNK]->(e:__Entity__)
                    RETURN c.id AS chunk_id, e.id AS entity_id
                    """,
                    params,
                )
            ),
            claims=list(
                self.graph_store.execute_query(
                    """
                    MATCH (d:Document {id: $document_id, graph_name: $graph_name})
                    MATCH (c:Chunk {graph_name: $graph_name})-[:PART_OF]->(d)
                    MATCH (cl:Claim {graph_name: $graph_name})-[:SOURCED_FROM]->(c)
                    OPTIONAL MATCH (cl)-[:SUBJECT_OF]->(e:__Entity__)
                    RETURN cl.id AS id,
                           c.id AS chunk_id,
                           e.id AS entity_id,
                           cl.object_entity_id AS object_entity_id
                    """,
                    params,
                )
            ),
        )

        # Preserve prior reads before relationship read; skip relationship scan
        # only when both predicate inputs are empty.
        if state.chunk_ids or graph_document.relationships:
            rel_ids = [rel.id for rel in graph_document.relationships]
            if state.chunk_ids and rel_ids:
                predicate = (
                    "(r.id IN $rel_ids "
                    "OR any(chunk IN coalesce(r.source_chunk_ids, [])"
                    " WHERE chunk IN $chunk_ids))"
                )
            elif rel_ids:
                predicate = "r.id IN $rel_ids"
            else:
                predicate = (
                    "any(chunk IN coalesce(r.source_chunk_ids, [])"
                    " WHERE chunk IN $chunk_ids)"
                )
            state.relationships = list(
                self.graph_store.execute_query(
                    f"""
                    MATCH (s:__Entity__ {{graph_name: $graph_name}})-[r]->(t:__Entity__ {{graph_name: $graph_name}})
                    WHERE r.graph_name = $graph_name
                      AND {predicate}
                    RETURN r.id AS id, s.id AS source_id, t.id AS target_id,
                           type(r) AS type,
                           coalesce(r.source_chunk_ids, []) AS source_chunk_ids,
                           r.descriptions AS descriptions,
                           r.description_sources AS description_sources,
                           r.description AS description,
                           r.description_summary_status AS description_summary_status,
                           r.strength AS strength,
                           r.strength_sources AS strength_sources,
                           r.properties AS properties
                    """,
                    {
                        **params,
                        "rel_ids": rel_ids,
                        "chunk_ids": state.chunk_ids,
                    },
                )
            )

        entity_ids = collect_state_entity_ids(graph_document, state)
        if entity_ids:
            entity_rows = list(
                self.graph_store.execute_query(
                    """
                    UNWIND $entity_ids AS id
                    MATCH (e:__Entity__ {id: id, graph_name: $graph_name})
                    RETURN e.id AS id,
                           e.type AS type,
                           e.descriptions AS descriptions,
                           e.description_sources AS description_sources,
                           e.description AS description,
                           e.description_summary_status AS description_summary_status,
                           e.name AS name,
                           properties(e) AS props,
                           labels(e) AS labels,
                           e.embedding_input_fingerprint AS embedding_input_fingerprint
                    """,
                    {"graph_name": document.graph_name, "entity_ids": entity_ids},
                )
            )
            # Strip the transient write lock before property fingerprints read props.
            for row in entity_rows:
                props = row.get("props")
                if isinstance(props, dict):
                    row["props"] = {
                        key: value
                        for key, value in props.items()
                        if key != _WRITE_LOCK_PROPERTY
                    }
            self._reject_ambiguous_entity_identities(
                document.graph_name, entity_ids, entity_rows
            )
            state.entities = {row["id"]: row for row in entity_rows}
        return state

    def _reject_reference_entity_ambiguity(
        self, graph_document: GraphDocument, state: _DocumentState
    ) -> None:
        """Check referenced entity identities not already covered by state read."""
        graph_name = graph_document.document.graph_name
        entity_ids = collect_reference_entity_ids(graph_document, state)
        if not entity_ids:
            return
        rows = list(
            self.graph_store.execute_query(
                _ENTITY_ID_LOOKUP_QUERY,
                {"graph_name": graph_name, "entity_ids": entity_ids},
            )
        )
        self._reject_ambiguous_entity_identities(graph_name, entity_ids, rows)

    def _write_documents(self, documents: list) -> int:
        if not documents:
            return 0
        rows = self._document_rows(documents)
        result = self.graph_store.execute_query(
            """
            UNWIND $documents AS row
            MERGE (d:Document {id: row.id, graph_name: row.graph_name})
            SET d += row.metadata,
                d.text_hash = row.text_hash,
                d.uid = row.uid,
                d.updated = timestamp(),
                d.created = coalesce(d.created, timestamp())
            RETURN count(*) AS written
            """,
            {"documents": rows},
        )
        return _confirmed(result, len(rows))

    def _write_chunks(self, chunks: list) -> int:
        if not chunks:
            return 0
        rows = self._chunk_rows(chunks)
        result = self.graph_store.execute_query(
            """
            UNWIND $chunks AS row
            MATCH (d:Document {id: row.document_id, graph_name: row.graph_name})
            MERGE (c:Chunk {id: row.id, graph_name: row.graph_name})
            WITH c, d, row, c.text AS previous_text
            SET c.text = row.text,
                c.index = row.index,
                c.uid = row.uid,
                c += row.metadata,
                c.updated = timestamp(),
                c.created = coalesce(c.created, timestamp()),
                c.embedding_input_fingerprint = row.embedding_input_fingerprint,
                c.embedding = CASE
                    WHEN previous_text = row.text THEN c.embedding
                END,
                c.embedding_content_fingerprint = CASE
                    WHEN previous_text = row.text THEN c.embedding_content_fingerprint
                END,
                c.embedding_model_fingerprint = CASE
                    WHEN previous_text = row.text THEN c.embedding_model_fingerprint
                END
            MERGE (c)-[:PART_OF]->(d)
            RETURN count(*) AS written
            """,
            {"chunks": rows},
        )
        return _confirmed(result, len(rows))

    def _write_entities(
        self, entities: list, rows: list[dict[str, Any]]
    ) -> int:
        if not entities:
            return 0
        rows_by_type = group_entity_rows_by_type(entities, rows)

        written = 0
        for entity_type, group_rows in rows_by_type.items():
            label = escape_cypher_identifier(entity_type)
            result = self.graph_store.execute_query(
                f"""
                UNWIND $entities AS row
                MERGE (e:__Entity__ {{id: row.id, graph_name: row.graph_name}})
                SET e:{label},
                    e.uid = row.uid,
                    e += row.properties,
                    e.type = row.type,
                    e.canonical_key = coalesce(row.canonical_key, row.properties.canonical_key),
                    e.human_readable_id = coalesce(row.human_readable_id, row.properties.human_readable_id),
                    e.name = coalesce(row.properties.name, row.properties.title, row.human_readable_id, row.id),
                    e.title = coalesce(row.properties.title, row.properties.name, row.human_readable_id, row.id),
                    e.updated = timestamp(),
                    e.created = coalesce(e.created, timestamp()),
                    e.description_sources = row.description_sources,
                    e.descriptions = row.descriptions,
                    e.observation_count = size(row.descriptions),
                    e.embedding_input_fingerprint = row.embedding_input_fingerprint,
                    e.description = CASE
                        WHEN row.description_text IS NULL THEN e.description
                        ELSE row.description_text
                    END,
                    {summary_reset_clause("e")}
                RETURN count(*) AS written
                """,
                {"entities": group_rows},
            )
            written += _confirmed(result, len(group_rows))
        return written

    def _write_evidence_links(self, links: list) -> int:
        if not links:
            return 0
        rows = self._evidence_link_rows(links)
        result = self.graph_store.execute_query(
            """
            UNWIND $links AS row
            MATCH (c:Chunk {id: row.chunk_id, graph_name: row.graph_name})
            MATCH (e:__Entity__ {id: row.entity_id, graph_name: row.graph_name})
            MERGE (c)-[r:FROM_CHUNK]->(e)
            SET r.graph_name = row.graph_name
            RETURN count(*) AS written
            """,
            {"links": rows},
        )
        return _confirmed(result, len(rows))

    def _write_relationships(
        self,
        graph_document: GraphDocument,
        rows: list[dict[str, Any]],
        rebuild: list[dict[str, Any]],
    ) -> int:
        """Write this document's relationships plus provenance-only rebuilds."""
        relationships = graph_document.relationships
        by_key = {_relationship_key(row): row for row in rows}
        written = 0
        for rel_type, group in self._group_by_type(relationships).items():
            rel_label = escape_cypher_identifier(rel_type)
            group_rows = [
                by_key[_relationship_key(rel)]
                for rel in group
                if _relationship_key(rel) in by_key
            ]
            result = self.graph_store.execute_query(
                f"""
                UNWIND $relationships AS row
                MATCH (source:__Entity__ {{id: row.source_id, graph_name: row.graph_name}})
                MATCH (target:__Entity__ {{id: row.target_id, graph_name: row.graph_name}})
                MERGE (source)-[r:{rel_label} {{graph_name: row.graph_name}}]->(target)
                SET r.id = row.id,
                    r += row.properties,
                    r.graph_name = row.graph_name,
                    r.updated = timestamp(),
                    r.created = coalesce(r.created, timestamp()),
                    r.source_chunk_ids = row.source_chunk_ids,
                    r.observation_count = row.observation_count,
                    r.weight = row.weight,
                    r.strength = row.strength,
                    r.strength_sources = row.strength_sources,
                    r.description_sources = row.description_sources,
                    r.descriptions = row.descriptions,
                    r.description = CASE
                        WHEN row.description_text IS NULL THEN r.description
                        ELSE row.description_text
                    END,
                    {summary_reset_clause("r")}
                RETURN count(*) AS written
                """,
                {"relationships": group_rows},
            )
            written += _confirmed(result, len(group_rows))

        if rebuild:
            self.graph_store.execute_query(
                f"""
                UNWIND $relationships AS row
                MATCH (s:__Entity__ {{graph_name: $graph_name}})-[r]->(t:__Entity__ {{graph_name: $graph_name}})
                WHERE r.graph_name = $graph_name AND r.id = row.id
                SET r.source_chunk_ids = row.source_chunk_ids,
                    r.observation_count = row.observation_count,
                    r.weight = row.weight,
                    r.strength = row.strength,
                    r.strength_sources = row.strength_sources,
                    r.description_sources = row.description_sources,
                    r.descriptions = row.descriptions,
                    r.description = row.description_text,
                    {summary_reset_clause("r")}
                """,
                {
                    "graph_name": graph_document.document.graph_name,
                    "relationships": rebuild,
                },
            )
        return written

    def _write_claims(self, claims: list) -> int:
        """Write Claim nodes with SUBJECT_OF and SOURCED_FROM edges."""
        if not claims:
            return 0
        # Keep each input occurrence distinct when deletion fans out over old links.
        rows = [
            {**row, "input_ordinal": ordinal}
            for ordinal, row in enumerate(self._claim_rows(claims))
        ]
        result = self.graph_store.execute_query(
            """
            UNWIND $claims AS row
            MERGE (c:Claim {id: row.id, graph_name: row.graph_name})
            SET c.uid = row.uid,
                c.claim_type = row.claim_type,
                c.description = row.description,
                c.status = row.status,
                c.start_date = row.start_date,
                c.end_date = row.end_date,
                c.object_entity_id = row.object_entity_id,
                c.source_text = row.source_text,
                c.text_unit_id = row.text_unit_id,
                c.updated = timestamp(),
                c.created = coalesce(c.created, timestamp())
            WITH c, row
            OPTIONAL MATCH (c)-[old:SUBJECT_OF|SOURCED_FROM]->(endpoint)
            WHERE endpoint.graph_name = row.graph_name
              AND (old.graph_name IS NULL OR old.graph_name = row.graph_name)
            DELETE old
            WITH DISTINCT c, row
            MATCH (e:__Entity__ {id: row.entity_id, graph_name: row.graph_name})
            MERGE (c)-[:SUBJECT_OF {graph_name: row.graph_name}]->(e)
            WITH c, row
            MATCH (ch:Chunk {id: row.chunk_id, graph_name: row.graph_name})
            MERGE (c)-[:SOURCED_FROM {graph_name: row.graph_name}]->(ch)
            RETURN count(*) AS written
            """,
            {"claims": rows},
        )
        return _confirmed(result, len(rows))

    def _reconcile(
        self,
        graph_document: GraphDocument,
        state: _DocumentState,
        entity_rows: list[dict[str, Any]],
        relationship_rows: list[dict[str, Any]],
        rebuild_relationships: list[dict[str, Any]],
        rebuild_entities: list[dict[str, Any]],
    ) -> None:
        """Remove what only the document's previous version contributed."""
        del relationship_rows
        graph_name = graph_document.document.graph_name
        keep_chunk_ids = {chunk.id for chunk in graph_document.chunks}
        keep_evidence = {
            (link.chunk_id, link.entity_id)
            for link in graph_document.evidence_links
        }
        keep_claim_ids = {claim.id for claim in graph_document.claims}
        removed_chunk_ids = [
            chunk_id for chunk_id in state.chunk_ids
            if chunk_id not in keep_chunk_ids
        ]

        stale_evidence = [
            row for row in state.evidence
            if (row["chunk_id"], row["entity_id"]) not in keep_evidence
        ]
        if stale_evidence:
            self.graph_store.execute_query(
                """
                UNWIND $links AS row
                MATCH (c:Chunk {id: row.chunk_id, graph_name: $graph_name})
                      -[r:FROM_CHUNK]->
                      (e:__Entity__ {id: row.entity_id, graph_name: $graph_name})
                DELETE r
                """,
                {"graph_name": graph_name, "links": stale_evidence},
            )

        # Select by identity only so claims moving across chunks stay intact.
        stale_claims = [
            row["id"] for row in state.claims
            if row["id"] not in keep_claim_ids
        ]
        if stale_claims:
            self.graph_store.execute_query(
                """
                UNWIND $claim_ids AS id
                MATCH (c:Claim {id: id, graph_name: $graph_name})
                DETACH DELETE c
                """,
                {"graph_name": graph_name, "claim_ids": sorted(set(stale_claims))},
            )

        if removed_chunk_ids:
            self.graph_store.execute_query(
                """
                UNWIND $chunk_ids AS id
                MATCH (c:Chunk {id: id, graph_name: $graph_name})
                DETACH DELETE c
                """,
                {"graph_name": graph_name, "chunk_ids": removed_chunk_ids},
            )

        empty_relationship_ids = [
            row["id"]
            for row in rebuild_relationships
            if not row["source_chunk_ids"]
        ]
        if empty_relationship_ids:
            self.graph_store.execute_query(
                """
                UNWIND $rel_ids AS id
                MATCH (s:__Entity__ {graph_name: $graph_name})-[r]->(t:__Entity__ {graph_name: $graph_name})
                WHERE r.graph_name = $graph_name AND r.id = id
                  AND size(coalesce(r.source_chunk_ids, [])) = 0
                DELETE r
                """,
                {
                    "graph_name": graph_name,
                    "rel_ids": sorted(set(empty_relationship_ids)),
                },
            )

        if rebuild_entities:
            self.graph_store.execute_query(
                f"""
                UNWIND $entities AS row
                MATCH (e:__Entity__ {{id: row.id, graph_name: $graph_name}})
                SET e.description_sources = row.description_sources,
                    e.descriptions = row.descriptions,
                    e.observation_count = size(row.descriptions),
                    e.description = row.description_text,
                    e.embedding_input_fingerprint = row.embedding_input_fingerprint,
                    {summary_reset_clause("e")}
                """,
                {"graph_name": graph_name, "entities": rebuild_entities},
            )

        orphan_candidates = orphan_cleanup_candidates(
            state, entity_rows, rebuild_entities
        )
        if orphan_candidates:
            self.graph_store.execute_query(
                """
                UNWIND $entity_ids AS id
                MATCH (e:__Entity__ {id: id, graph_name: $graph_name})
                OPTIONAL MATCH (e)-[r]-()
                WHERE type(r) <> 'IN_COMMUNITY'
                WITH e, count(r) AS rel_degree
                OPTIONAL MATCH (cl:Claim {graph_name: $graph_name})
                WHERE cl.object_entity_id = e.id
                WITH e, rel_degree, count(cl) AS claim_degree
                WHERE rel_degree + claim_degree = 0
                DETACH DELETE e
                """,
                {"graph_name": graph_name, "entity_ids": orphan_candidates},
            )
