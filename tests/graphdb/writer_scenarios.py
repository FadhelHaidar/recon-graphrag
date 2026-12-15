"""Shared contract scenarios for backend graph writers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import cast

from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.graphdb.writer import CypherGraphWriter
from recon_graphrag.models.artifacts import ClaimRecord, SourceReference
from recon_graphrag.models.graph import (
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    EvidenceLink,
    GraphDocument,
    RelationshipRecord,
)


def build_document(
    *,
    chunks: list[str],
    entities: Sequence[tuple[str, str, str | None]] = (),
    relationships: Sequence[tuple[str, str, str, str | None]] = (),
    claims: Sequence[tuple[str, str, str]] = (),
    document_id: str = "doc:1",
    graph_name: str = "entity-graph",
    evidence: list[tuple[str, str]] | None = None,
    entity_type: str = "Person",
) -> GraphDocument:
    """Build a document. Entities: (id, name, description). Relationships:
    (type, source, target, description). Claims: (id, entity_id, chunk_id)."""
    evidence = (
        [(chunks[0], entity_id) for entity_id, _, _ in entities]
        if evidence is None
        else evidence
    )
    return GraphDocument(
        document=DocumentRecord(
            id=document_id, text_hash="hash", graph_name=graph_name
        ),
        chunks=[
            ChunkRecord(
                id=chunk_id,
                document_id=document_id,
                text="text",
                index=index,
                graph_name=graph_name,
            )
            for index, chunk_id in enumerate(chunks)
        ],
        entities=[
            EntityRecord(
                id=entity_id,
                type=entity_type,
                properties={
                    "name": name,
                    **({"description": description} if description else {}),
                },
                graph_name=graph_name,
            )
            for entity_id, name, description in entities
        ],
        relationships=[
            RelationshipRecord(
                id=f"{source}:{rel_type}:{target}",
                source_id=source,
                target_id=target,
                type=rel_type,
                properties={
                    "source_chunk_ids": [chunks[0]],
                    **({"description": description} if description else {}),
                },
                graph_name=graph_name,
            )
            for rel_type, source, target, description in relationships
        ],
        evidence_links=[
            EvidenceLink(chunk_id=chunk_id, entity_id=entity_id, graph_name=graph_name)
            for chunk_id, entity_id in evidence
        ],
        claims=[
            ClaimRecord(
                id=claim_id,
                entity_id=entity_id,
                claim_type="status",
                description="claim text",
                source=SourceReference(document_id=document_id, chunk_id=chunk_id),
                graph_name=graph_name,
            )
            for claim_id, entity_id, chunk_id in claims
        ],
    )


def make_writer(store: StatefulFakeGraphStore) -> CypherGraphWriter:
    return CypherGraphWriter(cast(GraphStore, store))


class FakeGraphStore:
    def __init__(self):
        self.queries: list[str] = []
        self.params: list[dict] = []

    def execute_query(self, query: str, parameters: dict | None = None):
        self.queries.append(query.strip())
        self.params.append(parameters or {})
        return []


class StatefulFakeGraphStore:
    """In-memory graph store that answers the queries the writer emits.

    This is intentionally narrow: it recognizes the exact query shapes
    ``CypherGraphWriter`` produces (state reads, MERGE writes, reconciliation
    deletes) and applies their effects to plain dicts. It is not a general
    Cypher interpreter, so a new writer query must be added here.
    """

    def __init__(self):
        self.queries: list[str] = []
        self.params: list[dict] = []
        self.lock_batches: list[list[dict]] = []
        self.lock_releases: list[list[str]] = []
        self._documents: dict[tuple[str, str], dict] = {}
        self._chunks: dict[tuple[str, str], dict] = {}
        self._entities: dict[tuple[str, str], dict] = {}
        self._relationships: dict[tuple[str, str, str, str], dict] = {}
        self._evidence: set[tuple[str, str, str]] = set()
        self._claims: dict[tuple[str, str], dict] = {}

    def execute_query(self, query: str, parameters: dict | None = None):
        self.queries.append(query.strip())
        params = parameters or {}
        self.params.append(params)
        return self._dispatch(query, params)

    def _dispatch(self, query: str, params: dict):
        if "UNWIND $rows AS row" in query and "__recon_write_lock" in query:
            return self._write_entity_locks(params)
        if "REMOVE e.__recon_write_lock" in query:
            return self._release_entity_locks(params)
        if "UNWIND $documents AS row" in query:
            return self._write_documents(params["documents"])
        if "UNWIND $chunks AS row" in query:
            return self._write_chunks(params["chunks"])
        if "SET e.description_sources = row.description_sources" in query:
            return self._rebuild_entities(params["entities"], params["graph_name"])
        if "UNWIND $entities AS row" in query:
            return self._write_entities(params["entities"])
        if "UNWIND $relationship_keys AS row" in query:
            return self._read_relationship_targets(params)
        if "UNWIND $relationship_ids AS id" in query:
            return self._read_relationship_ids(params)
        if "UNWIND $relationships AS row" in query:
            if "MERGE (source)-[r:" in query:
                label = re.search(
                    r"MERGE \(source\)-\[r:(?:`([^`]+)`|(\w+))", query
                )
                rel_type = next(
                    (value for value in label.groups() if value), None
                ) if label else None
                return self._write_relationships(
                    params["relationships"], rel_type or "RELATED_TO"
                )
            return self._rebuild_relationships(
                params["relationships"], params["graph_name"]
            )
        if "UNWIND $links AS row" in query:
            if "DELETE r" in query:
                return self._delete_evidence(params["links"], params["graph_name"])
            return self._write_evidence(params["links"], None)
        if "UNWIND $claims AS row" in query:
            # The claim row holds one subject and source; link replacement must
            # precede the new endpoint matches in the production query.
            assert "DELETE old" in query
            assert "WITH DISTINCT c, row" in query
            return self._write_claims(params["claims"])
        if "UNWIND $claim_ids AS id" in query:
            return self._delete_claims(params["claim_ids"], params["graph_name"])
        if "UNWIND $chunk_ids AS id" in query:
            return self._delete_chunks(params["chunk_ids"], params["graph_name"])
        if "UNWIND $rel_ids AS id" in query:
            return self._delete_empty_relationships(
                params["rel_ids"], params["graph_name"]
            )
        if "UNWIND $entity_ids AS id" in query:
            if "DETACH DELETE e" in query:
                return self._delete_orphan_entities(
                    params["entity_ids"], params["graph_name"]
                )
            return self._read_entities(params["entity_ids"], params["graph_name"])
        if "evidence_entity:__Entity__" in query:
            return self._read_prior_entity_ids(params)
        if "RETURN DISTINCT s.id AS source_id, t.id AS target_id" in query:
            return self._read_prior_relationship_endpoints(params)
        if "-[:FROM_CHUNK]->(e:__Entity__)" in query:
            return self._read_evidence(params)
        if "(cl:Claim" in query:
            return self._read_claims(params)
        if "RETURN c.id AS id" in query:
            return self._read_document_chunks(params)
        if "type(r) AS type" in query:
            return self._read_relationships(params)
        raise AssertionError(f"StatefulFakeGraphStore cannot emulate query:\n{query}")

    def _write_documents(self, rows: list[dict]) -> list:
        for row in rows:
            self._documents[(row["graph_name"], row["id"])] = dict(row)
        return []

    def _write_entity_locks(self, params: dict) -> list:
        rows = params["rows"]
        self.lock_batches.append([dict(row) for row in rows])
        locked = []
        for row in rows:
            key = (row["graph_name"], row["id"])
            node = self._entities.get(key)
            if node is None:
                if not row["create"]:
                    continue
                node = {
                    "id": row["id"],
                    "graph_name": row["graph_name"],
                    "uid": row.get("uid"),
                    "created": params["now"],
                }
                self._entities[key] = node
            node["__recon_write_lock"] = params["token"]
            locked.append(row["id"])
        return [{"locked": locked, "requested": len(rows)}]

    def _release_entity_locks(self, params: dict) -> list:
        self.lock_releases.append(list(params["ids"]))
        for entity_id in params["ids"]:
            node = self._entities.get((params["graph_name"], entity_id))
            if node is not None and node.get("__recon_write_lock") == params["token"]:
                node.pop("__recon_write_lock", None)
        return []

    def _read_prior_entity_ids(self, params: dict) -> list[dict]:
        chunk_ids = set(params["chunk_ids"])
        rows: list[dict] = []
        for graph_name, chunk_id, entity_id in sorted(self._evidence):
            if graph_name == params["graph_name"] and chunk_id in chunk_ids:
                rows.append({"evidence_id": entity_id, "claim_id": None})
        for claim in self._claims.values():
            if (
                claim["graph_name"] == params["graph_name"]
                and claim["chunk_id"] in chunk_ids
            ):
                rows.append(
                    {
                        "evidence_id": None,
                        "claim_id": claim.get("entity_id"),
                        "claim_object_id": claim.get("object_entity_id"),
                    }
                )
        return rows

    def _read_prior_relationship_endpoints(self, params: dict) -> list[dict]:
        wanted = set(params["relationship_ids"])
        chunk_ids = set(params["chunk_ids"])
        endpoints: set[tuple[str, str]] = set()
        for (graph_name, source, target, _), rel in self._relationships.items():
            if graph_name != params["graph_name"]:
                continue
            owned_chunks = set(rel.get("source_chunk_ids") or [])
            if rel.get("id") in wanted or chunk_ids & owned_chunks:
                endpoints.add((source, target))
        return [
            {"source_id": source, "target_id": target}
            for source, target in sorted(endpoints)
        ]

    def _write_chunks(self, rows: list[dict]) -> list:
        for row in rows:
            key = (row["graph_name"], row["id"])
            chunk = self._chunks.setdefault(key, {})
            previous_text = chunk.get("text")
            chunk.update(row)
            if previous_text != row["text"]:
                # Mirror the write query: changed text clears the vector and its
                # certification, so the chunk becomes eligible for re-embedding.
                chunk["embedding"] = None
                chunk["embedding_content_fingerprint"] = None
                chunk["embedding_model_fingerprint"] = None
        return []

    def _write_entities(self, rows: list[dict]) -> list:
        for row in rows:
            key = (row["graph_name"], row["id"])
            node = self._entities.setdefault(
                key, {"id": row["id"], "graph_name": row["graph_name"]}
            )
            node.update(row.get("properties") or {})
            node["type"] = row["type"]
            node["labels"] = ["__Entity__", row["type"]]
            node["uid"] = row.get("uid")
            node["canonical_key"] = row.get("canonical_key")
            node["human_readable_id"] = row.get("human_readable_id")
            node["name"] = (
                row["properties"].get("name")
                or row["properties"].get("title")
                or row.get("human_readable_id")
                or row["id"]
            )
            node["descriptions"] = list(row["descriptions"])
            node["description_sources"] = row["description_sources"]
            node["observation_count"] = len(node["descriptions"])
            node["embedding_input_fingerprint"] = row["embedding_input_fingerprint"]
            if row["description_text"] is not None:
                node["description"] = row["description_text"]
            if row["descriptions_changed"]:
                node["description_summary_status"] = None
        return []

    def _rebuild_entities(self, rows: list[dict], graph_name: str) -> list:
        for row in rows:
            node = self._entities.get((graph_name, row["id"]))
            if node is None:
                continue
            node["descriptions"] = list(row["descriptions"])
            node["description_sources"] = row["description_sources"]
            node["observation_count"] = len(node["descriptions"])
            node["description"] = row["description_text"]
            node["embedding_input_fingerprint"] = row["embedding_input_fingerprint"]
            node["description_summary_status"] = None
        return []

    def _write_relationships(self, rows: list[dict], rel_type: str) -> list:
        for row in rows:
            key = (row["graph_name"], row["source_id"], row["target_id"], rel_type)
            rel = self._relationships.setdefault(key, {})
            rel.update(row.get("properties") or {})
            rel.update(
                {
                    "id": row["id"],
                    "graph_name": row["graph_name"],
                    "source_id": row["source_id"],
                    "target_id": row["target_id"],
                    "type": rel_type,
                    "source_chunk_ids": list(row["source_chunk_ids"]),
                    "observation_count": row["observation_count"],
                    "weight": row["weight"],
                    "strength": row["strength"],
                    "strength_sources": row["strength_sources"],
                    "descriptions": list(row["descriptions"]),
                    "description_sources": row["description_sources"],
                }
            )
            if row["description_text"] is not None:
                rel["description"] = row["description_text"]
            if row["descriptions_changed"]:
                rel["description_summary_status"] = None
        return []

    def _read_relationship_ids(self, params: dict) -> list:
        """Graph-scoped edges that carry one of the requested ids."""
        wanted = set(params["relationship_ids"])
        rows: list[dict] = []
        for (graph, source, target, stored_type), rel in self._relationships.items():
            if graph != params["graph_name"] or rel.get("id") not in wanted:
                continue
            rows.append(
                {
                    "id": rel.get("id"),
                    "source_id": source,
                    "target_id": target,
                    "type": stored_type,
                }
            )
        return rows

    def _read_relationship_targets(self, params: dict) -> list:
        """Stored edges for the requested endpoint pairs, at any graph scope."""
        rows: list[dict] = []
        for request in params["relationship_keys"]:
            for (_, source, target, stored_type), rel in self._relationships.items():
                if (source, target, stored_type) != (
                    request["source_id"],
                    request["target_id"],
                    params["rel_type"],
                ):
                    continue
                rows.append(
                    {
                        "source_id": source,
                        "target_id": target,
                        "type": stored_type,
                        "id": rel.get("id"),
                        "rel_graph_name": rel.get("graph_name"),
                    }
                )
        return rows

    def _rebuild_relationships(self, rows: list[dict], graph_name: str) -> list:
        by_id = {
            rel["id"]: rel
            for rel in self._relationships.values()
            if rel["graph_name"] == graph_name
        }
        for row in rows:
            rel = by_id.get(row["id"])
            if rel is None:
                continue
            rel["source_chunk_ids"] = list(row["source_chunk_ids"])
            rel["observation_count"] = row["observation_count"]
            rel["weight"] = row["weight"]
            rel["strength"] = row["strength"]
            rel["strength_sources"] = row["strength_sources"]
            rel["descriptions"] = list(row["descriptions"])
            rel["description_sources"] = row["description_sources"]
            rel["description"] = row["description_text"]
            if row["descriptions_changed"]:
                rel["description_summary_status"] = None
        return []

    def _write_evidence(self, rows: list[dict], _graph_name: str | None) -> list:
        for row in rows:
            self._evidence.add((row["graph_name"], row["chunk_id"], row["entity_id"]))
        return []

    def _delete_evidence(self, rows: list[dict], graph_name: str) -> list:
        for row in rows:
            self._evidence.discard((graph_name, row["chunk_id"], row["entity_id"]))
        return []

    def _write_claims(self, rows: list[dict]) -> list:
        for row in rows:
            self._claims[(row["graph_name"], row["id"])] = dict(row)
        return []

    def _delete_claims(self, claim_ids: list[str], graph_name: str) -> list:
        for claim_id in claim_ids:
            self._claims.pop((graph_name, claim_id), None)
        return []

    def _delete_chunks(self, chunk_ids: list[str], graph_name: str) -> list:
        for chunk_id in chunk_ids:
            self._chunks.pop((graph_name, chunk_id), None)
            for evidence in list(self._evidence):
                if evidence[0] == graph_name and evidence[1] == chunk_id:
                    self._evidence.discard(evidence)
        return []

    def _delete_empty_relationships(self, rel_ids: list[str], graph_name: str) -> list:
        for key, rel in list(self._relationships.items()):
            if rel["graph_name"] != graph_name or rel["id"] not in rel_ids:
                continue
            if not rel["source_chunk_ids"]:
                del self._relationships[key]
        return []

    def _delete_orphan_entities(self, entity_ids: list[str], graph_name: str) -> list:
        connected = {
            entity_id
            for rel_graph, source_id, target_id, rel_type in self._relationships
            if rel_graph == graph_name and rel_type != "IN_COMMUNITY"
            for entity_id in (source_id, target_id)
        }
        connected |= {
            entity_id
            for ev_graph, _, entity_id in self._evidence
            if ev_graph == graph_name
        }
        connected |= {
            entity_id
            for claim in self._claims.values()
            if claim.get("graph_name") == graph_name
            for entity_id in (claim.get("entity_id"), claim.get("object_entity_id"))
            if entity_id
        }
        for entity_id in entity_ids:
            if entity_id in connected:
                continue
            self._entities.pop((graph_name, entity_id), None)
        return []

    def _document_chunk_ids(self, params: dict) -> set[str]:
        return {
            chunk["id"]
            for chunk in self._chunks.values()
            if chunk["graph_name"] == params["graph_name"]
            and chunk["document_id"] == params["document_id"]
        }

    def _read_document_chunks(self, params: dict) -> list[dict]:
        return [{"id": chunk_id} for chunk_id in sorted(self._document_chunk_ids(params))]

    def _read_evidence(self, params: dict) -> list[dict]:
        chunk_ids = self._document_chunk_ids(params)
        return [
            {"chunk_id": chunk_id, "entity_id": entity_id}
            for graph_name, chunk_id, entity_id in sorted(self._evidence)
            if graph_name == params["graph_name"] and chunk_id in chunk_ids
        ]

    def _read_claims(self, params: dict) -> list[dict]:
        chunk_ids = self._document_chunk_ids(params)
        return [
            {
                "id": claim["id"],
                "chunk_id": claim["chunk_id"],
                "entity_id": claim.get("entity_id"),
                "object_entity_id": claim.get("object_entity_id"),
            }
            for claim in self._claims.values()
            if claim["graph_name"] == params["graph_name"]
            and claim["chunk_id"] in chunk_ids
        ]

    def _read_relationships(self, params: dict) -> list[dict]:
        rel_ids = set(params["rel_ids"])
        chunk_ids = set(params["chunk_ids"])
        fields = (
            "id",
            "source_id",
            "target_id",
            "type",
            "source_chunk_ids",
            "descriptions",
            "description_sources",
            "description",
            "description_summary_status",
            "strength",
            "strength_sources",
        )
        return [
            {field: rel.get(field) for field in fields}
            for rel in self._relationships.values()
            if rel["graph_name"] == params["graph_name"]
            and (rel["id"] in rel_ids or chunk_ids & set(rel["source_chunk_ids"]))
        ]

    def _read_entities(self, entity_ids: list[str], graph_name: str) -> list[dict]:
        fields = (
            "id",
            "type",
            "descriptions",
            "description_sources",
            "description",
            "description_summary_status",
            "name",
            "labels",
            "embedding_input_fingerprint",
        )
        rows = []
        for entity_id in entity_ids:
            node = self._entities.get((graph_name, entity_id))
            if node is not None:
                rows.append({**{field: node.get(field) for field in fields}, "props": dict(node)})
        return rows

    # Assertions
    def get_node(self, entity_id: str) -> dict | None:
        for (_, stored_id), node in self._entities.items():
            if stored_id == entity_id:
                return node
        return None

    def get_relationship(
        self, source_id: str, target_id: str, rel_type: str
    ) -> dict | None:
        for (_, source, target, stored_type), rel in self._relationships.items():
            if (source, target, stored_type) == (source_id, target_id, rel_type):
                return rel
        return None

    def get_claim(self, claim_id: str) -> dict | None:
        for (_, stored_id), claim in self._claims.items():
            if stored_id == claim_id:
                return claim
        return None

    @property
    def chunk_ids(self) -> set[str]:
        return {chunk_id for (_, chunk_id) in self._chunks}

    @property
    def evidence(self) -> set[tuple[str, str, str]]:
        return set(self._evidence)

    @property
    def node_count(self) -> int:
        return len(self._entities)

    @property
    def relationship_count(self) -> int:
        return len(self._relationships)


def make_graph_document() -> GraphDocument:
    return GraphDocument(
        document=DocumentRecord(id="doc:1", text_hash="hash"),
        chunks=[ChunkRecord(id="chunk:1", document_id="doc:1", text="hello", index=0)],
        entities=[
            EntityRecord(id="person:1", type="Person", properties={"name": "Alice"}),
            EntityRecord(id="person:2", type="Person", properties={"name": "Bob"}),
            EntityRecord(id="movie:1", type="Movie", properties={"name": "Inception"}),
        ],
        relationships=[
            RelationshipRecord(
                id="rel:1",
                source_id="person:1",
                target_id="movie:1",
                type="DIRECTED",
            ),
            RelationshipRecord(
                id="rel:2",
                source_id="person:2",
                target_id="movie:1",
                type="ACTED_IN",
            ),
        ],
        evidence_links=[EvidenceLink(chunk_id="chunk:1", entity_id="person:1")],
    )
def make_entity_graph_document(
    entity_id: str,
    name: str,
    graph_name: str = "entity-graph",
    document_id: str = "doc:1",
    description: str | None = None,
) -> GraphDocument:
    """Single-entity GraphDocument for merge/replacement tests."""
    return GraphDocument(
        document=DocumentRecord(id=document_id, text_hash="hash", graph_name=graph_name),
        chunks=[
            ChunkRecord(
                id=f"{document_id}:chunk:1",
                document_id=document_id,
                text="hello",
                index=0,
                graph_name=graph_name,
            )
        ],
        entities=[
            EntityRecord(
                id=entity_id,
                type="Person",
                properties={
                    "name": name,
                    **({"description": description} if description else {}),
                },
                graph_name=graph_name,
            )
        ],
        relationships=[],
        evidence_links=[
            EvidenceLink(
                chunk_id=f"{document_id}:chunk:1",
                entity_id=entity_id,
                graph_name=graph_name,
            )
        ],
    )


def make_relationship_graph_document(
    source_id: str,
    target_id: str,
    rel_type: str,
    weight: float,
    source_chunk_ids: list[str] | None = None,
    graph_name: str = "entity-graph",
    document_id: str = "doc:1",
) -> GraphDocument:
    """Single-relationship GraphDocument for merge/replacement tests."""
    source_chunk_ids = source_chunk_ids or [f"{document_id}:chunk:1"]
    return GraphDocument(
        document=DocumentRecord(id=document_id, text_hash="hash", graph_name=graph_name),
        chunks=[
            ChunkRecord(
                id=f"{document_id}:chunk:1",
                document_id=document_id,
                text="hello",
                index=0,
                graph_name=graph_name,
            )
        ],
        entities=[
            EntityRecord(
                id=source_id,
                type="Person",
                properties={"name": "Alice"},
                graph_name=graph_name,
            ),
            EntityRecord(
                id=target_id,
                type="Organization",
                properties={"name": "Acme"},
                graph_name=graph_name,
            ),
        ],
        relationships=[
            RelationshipRecord(
                id=f"{source_id}:{rel_type}:{target_id}",
                source_id=source_id,
                target_id=target_id,
                type=rel_type,
                properties={
                    "weight": weight,
                    "source_chunk_ids": source_chunk_ids,
                },
                graph_name=graph_name,
            )
        ],
        evidence_links=[],
    )


def assert_writer_stats_and_query_shape(writer_cls) -> None:
    store = FakeGraphStore()
    stats = writer_cls(store).write_graph_document(make_graph_document())

    assert stats == {
        "documents": 1,
        "chunks": 1,
        "entities": 3,
        "relationships": 2,
        "evidence_links": 1,
        "claims": 0,
    }
    query_text = "\n".join(store.queries)
    for fragment in (
        "MERGE (d:Document",
        "MERGE (c:Chunk",
        "MERGE (e:__Entity__:",
        "MERGE (c)-[r:FROM_CHUNK]",
        "MERGE (source)-[r:",
    ):
        assert fragment in query_text


def assert_writer_groups_entities_by_type(writer_cls) -> None:
    store = FakeGraphStore()
    writer_cls(store).write_graph_document(make_graph_document())

    entity_queries = [query for query in store.queries if "MERGE (e:__Entity__" in query]
    assert len(entity_queries) == 2


def assert_writer_groups_relationships_by_type(writer_cls) -> None:
    store = FakeGraphStore()
    writer_cls(store).write_graph_document(make_graph_document())

    relationship_queries = [
        query for query in store.queries if "MERGE (source)-[r:" in query
    ]
    assert len(relationship_queries) == 2
