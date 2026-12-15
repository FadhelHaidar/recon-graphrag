"""Shared live-database scenarios for GraphStore implementations."""

from __future__ import annotations

from recon_graphrag.models.graph import (
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    EvidenceLink,
    GraphDocument,
)
from recon_graphrag import (
    CypherGraphWriter,
    create_community_detector,
    create_entity_resolver,
)
from tests.integration.support import (
    cleanup_graph,
    configured_embedding_dim,
    single_count,
)


def seed_entities(
    store,
    graph_name: str,
    domain_label: str,
    rows: list[dict],
) -> None:
    if not domain_label.isidentifier():
        raise ValueError(f"Invalid test domain label: {domain_label!r}")
    store.execute_query(
        f"""
        UNWIND $rows AS row
        CREATE (e:__Entity__:{domain_label})
        SET e.id = row.id,
            e.graph_name = $graph_name,
            e.name = row.name,
            e.description = coalesce(row.description, '')
        """,
        {"graph_name": graph_name, "rows": rows},
    )


def entity_count(store, graph_name: str) -> int:
    return single_count(
        store,
        "MATCH (e:__Entity__ {graph_name: $graph_name}) RETURN count(e) AS count",
        graph_name,
    )


def assert_graph_document_write(store, graph_name: str) -> None:
    document_id = f"{graph_name}:doc-1"
    chunk_id = f"{graph_name}:chunk-1"
    entity_id = f"{graph_name}:entity-1"
    graph_document = GraphDocument(
        document=DocumentRecord(
            id=document_id,
            text_hash="hash",
            graph_name=graph_name,
            metadata={},
        ),
        chunks=[
            ChunkRecord(
                id=chunk_id,
                document_id=document_id,
                text="Alice works at Acme.",
                index=0,
                graph_name=graph_name,
                metadata={},
            )
        ],
        entities=[
            EntityRecord(
                id=entity_id,
                type="Person",
                graph_name=graph_name,
                properties={"name": "Alice"},
            )
        ],
        relationships=[],
        evidence_links=[
            EvidenceLink(
                chunk_id=chunk_id,
                entity_id=entity_id,
                graph_name=graph_name,
            )
        ],
    )

    CypherGraphWriter(store).write_graph_document(graph_document)
    queries = [
        "MATCH (:Document {graph_name: $graph_name}) RETURN count(*) AS count",
        "MATCH (:Chunk {graph_name: $graph_name}) RETURN count(*) AS count",
        "MATCH (:__Entity__ {graph_name: $graph_name}) RETURN count(*) AS count",
        """
        MATCH (:Chunk {graph_name: $graph_name})-[r:FROM_CHUNK]->
              (:__Entity__ {graph_name: $graph_name})
        RETURN count(r) AS count
        """,
    ]
    assert all(single_count(store, query, graph_name) == 1 for query in queries)


async def assert_normalized_entity_resolution(store, graph_name: str) -> None:
    seed_entities(
        store,
        graph_name,
        "Organization",
        [
            {"id": f"{graph_name}:openai-a", "name": "OpenAI"},
            {"id": f"{graph_name}:openai-b", "name": "openai"},
        ],
    )
    result = await create_entity_resolver(store).resolve(
        strategy="normalized",
        graph_name=graph_name,
    )
    assert result["skipped"] is False
    assert result["merged_groups"] == 1
    assert entity_count(store, graph_name) == 1


async def assert_resolution_keeps_list_source_chunk_ids(
    store, graph_name: str
) -> None:
    """Regression for source_chunk_ids collapsing to a scalar on merge.

    Two duplicate entities that each hold a same-type edge to the same neighbour,
    both extracted from a single shared chunk, produce two identical one-element
    ``source_chunk_ids`` lists. ``apoc.refactor.mergeNodes(properties: 'combine')``
    dedupes those to one value and unwraps the list into a scalar string, which
    the resolver's own ``apoc.coll.flatten`` (and downstream list consumers) then
    reject. The resolver must keep the property a list.
    """
    store.execute_query(
        """
        CREATE (a:__Entity__:Organization {
            id: $a, graph_name: $g, name: 'Acme Corp', description: ''
        })
        CREATE (b:__Entity__:Organization {
            id: $b, graph_name: $g, name: 'acme corp', description: ''
        })
        CREATE (c:__Entity__:Quote {
            id: $c, graph_name: $g, name: 'Q009', description: ''
        })
        CREATE (a)-[:OFFERED {graph_name: $g, source_chunk_ids: ['chunk-1']}]->(c)
        CREATE (b)-[:OFFERED {graph_name: $g, source_chunk_ids: ['chunk-1']}]->(c)
        """,
        {
            "a": f"{graph_name}:acme-a",
            "b": f"{graph_name}:acme-b",
            "c": f"{graph_name}:quote",
            "g": graph_name,
        },
    )

    result = await create_entity_resolver(store).resolve(strategy="normalized", graph_name=graph_name)
    assert result["skipped"] is False
    assert result["merged_groups"] == 1

    rows = store.execute_query(
        """
        MATCH (:__Entity__ {graph_name: $g})-[r:OFFERED]->
              (:__Entity__ {graph_name: $g})
        RETURN apoc.meta.cypher.type(r.source_chunk_ids) AS ptype,
               r.source_chunk_ids AS chunks
        """,
        {"g": graph_name},
    )
    assert len(rows) == 1, f"expected one merged OFFERED edge, got {len(rows)}"
    assert "LIST" in rows[0]["ptype"], (
        "source_chunk_ids collapsed to a scalar after merge: "
        f"{rows[0]['chunks']!r}"
    )


async def assert_hybrid_alias_dry_run(store, graph_name: str) -> None:
    seed_entities(
        store,
        graph_name,
        "Organization",
        [
            {"id": f"{graph_name}:ibm", "name": "IBM"},
            {
                "id": f"{graph_name}:international-business-machines",
                "name": "International Business Machines",
            },
        ],
    )
    result = await create_entity_resolver(store).resolve(
        strategy="hybrid",
        graph_name=graph_name,
        dry_run=True,
        aliases={"Organization": {"IBM": ["International Business Machines"]}},
    )
    assert result["skipped"] is False
    assert result["signals"]["aliases"] == "used"
    assert result["merged_groups"] == 1
    assert entity_count(store, graph_name) == 2


async def assert_hybrid_ai_review(
    store,
    graph_name: str,
    llm,
    embedder,
) -> None:
    seed_entities(
        store,
        graph_name,
        "Person",
        [
            {
                "id": f"{graph_name}:john-smith",
                "name": "John Smith",
                "description": "A person named John Smith.",
            },
            {
                "id": f"{graph_name}:jon-smith",
                "name": "Jon Smith",
                "description": "A person named Jon Smith.",
            },
        ],
    )
    result = await create_entity_resolver(store).resolve(
        strategy="hybrid",
        graph_name=graph_name,
        dry_run=True,
        merge_threshold=95.0,
        review_threshold=85.0,
        embedder=embedder,
        llm=llm,
        llm_guidance=(
            "This is an integration test. Return JSON only. Treat the pair "
            "as a review candidate unless the evidence is conclusive."
        ),
    )
    assert result["skipped"] is False
    assert result["signals"]["embeddings"] == "used"
    assert result["signals"]["llm"] == "used"
    assert result["review_groups"]
    review = result["review_groups"][0]
    assert review["scores"]["embedding"] is not None
    assert "llm_review" in review
    assert "error" not in review["llm_review"]
    assert entity_count(store, graph_name) == 2


def assert_weighted_community_detection(store, graph_name: str) -> None:
    store.execute_query(
        """
        UNWIND $nodes AS row
        CREATE (e:__Entity__:TestEntity)
        SET e.id = row.id,
            e.graph_name = $graph_name,
            e.name = row.name,
            e.description = ''
        """,
        {
            "graph_name": graph_name,
            "nodes": [
                {"id": f"{graph_name}:a", "name": "A"},
                {"id": f"{graph_name}:b", "name": "B"},
                {"id": f"{graph_name}:c", "name": "C"},
                {"id": f"{graph_name}:d", "name": "D"},
            ],
        },
    )
    store.execute_query(
        """
        UNWIND $relationships AS row
        MATCH (source:__Entity__ {id: row.source_id, graph_name: $graph_name})
        MATCH (target:__Entity__ {id: row.target_id, graph_name: $graph_name})
        CREATE (source)-[r:RELATED_TO]->(target)
        SET r.graph_name = $graph_name, r.weight = row.weight
        """,
        {
            "graph_name": graph_name,
            "relationships": [
                {
                    "source_id": f"{graph_name}:a",
                    "target_id": f"{graph_name}:b",
                    "weight": 10.0,
                },
                {
                    "source_id": f"{graph_name}:c",
                    "target_id": f"{graph_name}:d",
                    "weight": 10.0,
                },
                {
                    "source_id": f"{graph_name}:b",
                    "target_id": f"{graph_name}:c",
                    "weight": 0.1,
                },
            ],
        },
    )
    stats = create_community_detector(
        store,
        graph_name=graph_name,
        relationship_types=["RELATED_TO"],
        relationship_weight_property="weight",
        max_levels=2,
        random_seed=42,
    ).detect()
    assert stats
    assert single_count(
        store,
        """
        MATCH (:__Entity__ {graph_name: $graph_name})-[:IN_COMMUNITY]->
              (:Community {graph_name: $graph_name})
        RETURN count(*) AS count
        """,
        graph_name,
    ) >= 4


def _make_simple_graph_document(
    graph_name: str,
    document_id: str,
    entity_name: str = "Alice",
) -> GraphDocument:
    chunk_id = f"{document_id}:chunk-1"
    entity_id = f"{document_id}:entity-1"
    return GraphDocument(
        document=DocumentRecord(
            id=document_id,
            text_hash="hash",
            graph_name=graph_name,
            metadata={},
        ),
        chunks=[
            ChunkRecord(
                id=chunk_id,
                document_id=document_id,
                text=f"{entity_name} works at Acme.",
                index=0,
                graph_name=graph_name,
                metadata={},
            )
        ],
        entities=[
            EntityRecord(
                id=entity_id,
                type="Person",
                graph_name=graph_name,
                properties={"name": entity_name},
            )
        ],
        relationships=[],
        evidence_links=[
            EvidenceLink(
                chunk_id=chunk_id,
                entity_id=entity_id,
                graph_name=graph_name,
            )
        ],
    )


def assert_cross_document_rerun_idempotent(store, graph_name: str) -> None:
    """Rerunning the same document should not inflate entity counts."""
    doc = _make_simple_graph_document(graph_name, f"{graph_name}:doc-rerun")
    CypherGraphWriter(store).write_graph_document(doc)
    CypherGraphWriter(store).write_graph_document(doc)

    assert entity_count(store, graph_name) == 1


def assert_relationship_count_counts_each_stored_edge_once(
    store, graph_name: str
) -> None:
    """Two directed edges and one self-loop must count as three relationships."""
    seed_entities(
        store,
        graph_name,
        "Person",
        [
            {"id": f"{graph_name}:alice", "name": "Alice"},
            {"id": f"{graph_name}:bob", "name": "Bob"},
            {"id": f"{graph_name}:carol", "name": "Carol"},
        ],
    )

    # The shared count is database-global, so this test compares with the
    # count that existed before it wrote its own relationships.
    baseline = store.get_relationship_count()
    store.execute_query(
        """
        MATCH (alice:__Entity__ {id: $alice, graph_name: $graph_name})
        MATCH (bob:__Entity__ {id: $bob, graph_name: $graph_name})
        MATCH (carol:__Entity__ {id: $carol, graph_name: $graph_name})
        CREATE (alice)-[:KNOWS {graph_name: $graph_name}]->(bob)
        CREATE (bob)-[:KNOWS {graph_name: $graph_name}]->(carol)
        CREATE (alice)-[:KNOWS {graph_name: $graph_name}]->(alice)
        """,
        {
            "graph_name": graph_name,
            "alice": f"{graph_name}:alice",
            "bob": f"{graph_name}:bob",
            "carol": f"{graph_name}:carol",
        },
    )

    assert store.get_relationship_count() == baseline + 3


def _expected_uid(graph_name: str, node_id: str) -> str:
    return f"{len(graph_name)}:{graph_name}:{node_id}"


def assert_uid_contract(store, graph_name: str) -> None:
    """uid is written, backfilled, and enforced as unique by DB constraints."""
    doc = _make_simple_graph_document(graph_name, f"{graph_name}:doc-uid")
    CypherGraphWriter(store).write_graph_document(doc)

    uid_rows = store.execute_query(
        """
        MATCH (n {graph_name: $graph_name})
        WHERE n:Document OR n:Chunk OR n:__Entity__
        RETURN n.id AS id, n.uid AS uid
        """,
        {"graph_name": graph_name},
    )
    assert uid_rows, "expected persisted Document/Chunk/Entity rows"
    for row in uid_rows:
        assert row["uid"] == _expected_uid(graph_name, row["id"]), (
            f"unexpected uid for {row['id']}: {row['uid']!r}"
        )

    # Legacy rows written before the uid property existed must be backfilled
    # when the index manager creates the uniqueness constraints.
    seed_entities(
        store,
        graph_name,
        "Person",
        [
            {"id": f"{graph_name}:legacy-1", "name": "Legacy One"},
            {"id": f"{graph_name}:legacy-2", "name": "Legacy Two"},
        ],
    )
    store.create_indexes(embedding_dim=configured_embedding_dim())

    backfilled = store.execute_query(
        """
        MATCH (e:__Entity__ {graph_name: $graph_name})
        WHERE e.id STARTS WITH $prefix
        RETURN e.id AS id, e.uid AS uid
        """,
        {"graph_name": graph_name, "prefix": f"{graph_name}:legacy-"},
    )
    assert len(backfilled) == 2
    for row in backfilled:
        assert row["uid"] == _expected_uid(graph_name, row["id"])

    # The constraint must reject a duplicate uid.
    duplicate_uid = _expected_uid(graph_name, f"{graph_name}:legacy-1")
    count_before = single_count(
        store,
        "MATCH (e:__Entity__ {graph_name: $graph_name}) RETURN count(e) AS count",
        graph_name,
    )
    constraint_error = None
    try:
        store.execute_query(
            f"""
            CREATE (e:__Entity__:Person {{
                id: '{graph_name}:legacy-dup',
                graph_name: '{graph_name}',
                name: 'Legacy Duplicate',
                description: '',
                uid: '{duplicate_uid}'
            }})
            """,
            {},
        )
    except Exception as exc:  # backend-specific constraint error types differ
        constraint_error = exc
    assert constraint_error is not None, (
        "duplicate uid write succeeded; uniqueness constraint is missing"
    )
    count_after = single_count(
        store,
        "MATCH (e:__Entity__ {graph_name: $graph_name}) RETURN count(e) AS count",
        graph_name,
    )
    assert count_after == count_before
