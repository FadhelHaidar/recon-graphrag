# Advanced Workflows

Start with [`GraphBuilderPipeline`](05-pipelines.md) and the [search classes](06-search.md) for common workflows.
Use the smaller components in this guide to assemble custom workflows, add graph stores, or inspect intermediate artifacts.

## When to use the building blocks

Reach for these primitives when you want to:

- Extract entities once and save the structured output to JSON/Parquet before database ingestion.
- Call `LocalSearchRetriever`, `GlobalSearchRetriever`, or `DriftSearchRetriever` directly for fine-grained control.
- Use `MixedContextBuilder` to combine entity subgraph, community reports, and claims into a token-budgeted context for local search.
- Inspect `DriftQueryState` and `DriftAction` to trace the iterative DRIFT traversal.
- Implement a custom `GraphStore` backend (Postgres, in-memory, etc.).
- Add side effects (logging, caching, validation) by wrapping `GraphWriter`.
- Swap in your own LLM or embedder that does not fit the factory functions.

---

## Core data types

Extraction types (`ExtractedNode`, `ExtractedRelationship`, `GraphExtraction`) live in [`recon_graphrag.extraction.types`](../recon_graphrag/extraction/types.py).
Persisted graph models (`DocumentRecord`, `ChunkRecord`, `EntityRecord`, `RelationshipRecord`, `EvidenceLink`, `GraphDocument`) live in [`recon_graphrag.models.graph`](../recon_graphrag/models/graph.py).

| Type | Purpose |
| ---- | ------- |
| `ExtractedNode` | One entity node produced by the LLM extractor. |
| `ExtractedRelationship` | One relationship produced by the LLM extractor. |
| `GraphExtraction` | A batch of extracted nodes and relationships for one text chunk. |
| `DocumentRecord` | The root document metadata. |
| `ChunkRecord` | A text chunk linked back to a document. |
| `EntityRecord` | A normalized entity ready for persistence. |
| `RelationshipRecord` | A normalized relationship ready for persistence. |
| `EvidenceLink` | Links a chunk to the entities it spawned. |
| `GraphDocument` | The assembled bundle of document, chunks, entities, relationships, and evidence links. |

`GraphDocument` is the key interchange format: it is what the pipeline writes to the graph store, and it is the artifact you can serialize before ingestion.

### Input / output example

Given this input text:

```text
Christopher Nolan directed Inception. Hans Zimmer composed the score.
```

A single-chunk `GraphExtraction` might look like:

```python
GraphExtraction(
    nodes=[
        ExtractedNode(
            id="ent-1",
            label="Person",
            properties={"name": "Christopher Nolan", "description": "Film director"},
        ),
        ExtractedNode(
            id="ent-2",
            label="Movie",
            properties={"name": "Inception", "description": "Science fiction film"},
        ),
        ExtractedNode(
            id="ent-3",
            label="Person",
            properties={"name": "Hans Zimmer", "description": "Composer"},
        ),
    ],
    relationships=[
        ExtractedRelationship(
            source_id="ent-1",
            target_id="ent-2",
            type="DIRECTED",
            properties={"description": "Christopher Nolan directed Inception"},
        ),
        ExtractedRelationship(
            source_id="ent-3",
            target_id="ent-2",
            type="COMPOSED_MUSIC",
            properties={"description": "Hans Zimmer composed music for Inception"},
        ),
    ],
)
```

After validation and assembly, the corresponding `GraphDocument` contains
normalized records. Entity `id` values are UUIDs; the extraction IDs are
preserved as readable `canonical_key` / `human_readable_id` values.

```python
GraphDocument(
    document=DocumentRecord(
        id="doc:inception-example",
        text_hash="a1b2c3...",
        metadata={"source": "advanced-example"},
        graph_name="entity-graph",
    ),
    chunks=[
        ChunkRecord(
            id="doc:inception-example:chunk:0",
            document_id="doc:inception-example",
            text="Christopher Nolan directed Inception. Hans Zimmer composed the score.",
            index=0,
            graph_name="entity-graph",
        )
    ],
    entities=[
        EntityRecord(
            id="<uuid-for-ent-1>",
            type="Person",
            canonical_key="ent-1",
            human_readable_id="ent-1",
            properties={
                "name": "Christopher Nolan",
                "title": "Christopher Nolan",
                "description": "Film director",
                "canonical_key": "ent-1",
                "human_readable_id": "ent-1",
            },
            graph_name="entity-graph",
        ),
        EntityRecord(
            id="<uuid-for-ent-2>",
            type="Movie",
            canonical_key="ent-2",
            human_readable_id="ent-2",
            properties={
                "name": "Inception",
                "title": "Inception",
                "description": "Science fiction film",
                "canonical_key": "ent-2",
                "human_readable_id": "ent-2",
            },
            graph_name="entity-graph",
        ),
        EntityRecord(
            id="<uuid-for-ent-3>",
            type="Person",
            canonical_key="ent-3",
            human_readable_id="ent-3",
            properties={
                "name": "Hans Zimmer",
                "title": "Hans Zimmer",
                "description": "Composer",
                "canonical_key": "ent-3",
                "human_readable_id": "ent-3",
            },
            graph_name="entity-graph",
        ),
    ],
    relationships=[
        RelationshipRecord(
            id="<uuid-for-ent-1-directed-ent-2>",
            source_id="<uuid-for-ent-1>",
            target_id="<uuid-for-ent-2>",
            type="DIRECTED",
            properties={
                "canonical_key": "ent-1:DIRECTED:ent-2",
                "human_readable_id": "ent-1:DIRECTED:ent-2",
                "description": "Christopher Nolan directed Inception",
                "weight": 1.0,
                "source_chunk_ids": ["doc:inception-example:chunk:0"],
            },
            graph_name="entity-graph",
        ),
        RelationshipRecord(
            id="<uuid-for-ent-3-composed-music-ent-2>",
            source_id="<uuid-for-ent-3>",
            target_id="<uuid-for-ent-2>",
            type="COMPOSED_MUSIC",
            properties={
                "canonical_key": "ent-3:COMPOSED_MUSIC:ent-2",
                "human_readable_id": "ent-3:COMPOSED_MUSIC:ent-2",
                "description": "Hans Zimmer composed music for Inception",
                "weight": 1.0,
                "source_chunk_ids": ["doc:inception-example:chunk:0"],
            },
            graph_name="entity-graph",
        ),
    ],
    evidence_links=[
        EvidenceLink(chunk_id="doc:inception-example:chunk:0", entity_id="<uuid-for-ent-1>", graph_name="entity-graph"),
        EvidenceLink(chunk_id="doc:inception-example:chunk:0", entity_id="<uuid-for-ent-2>", graph_name="entity-graph"),
        EvidenceLink(chunk_id="doc:inception-example:chunk:0", entity_id="<uuid-for-ent-3>", graph_name="entity-graph"),
    ],
    claims=[],
)
```

---

## Extraction primitives

The full extraction path is split into three objects so you can stop at any point.

### 1. `LLMGraphExtractor`

[`recon_graphrag.extraction.extractor.LLMGraphExtractor`](../recon_graphrag/extraction/extractor.py) calls the LLM with a schema-specific prompt and parses the response into a `GraphExtraction`.

```python
from recon_graphrag.extraction.extractor import LLMGraphExtractor
from recon_graphrag.extraction.schema import GraphSchema

extractor = LLMGraphExtractor(llm)
extraction = await extractor.extract(
    text="Christopher Nolan directed Inception.",
    schema=schema,
    max_gleanings=0,
)

print(len(extraction.nodes), len(extraction.relationships))
```

### 2. `SchemaValidator`

[`recon_graphrag.extraction.validator.SchemaValidator`](../recon_graphrag/extraction/validator.py) filters nodes and relationships against the schema, normalizes identity properties (`name`), and sets defaults (`description`, `weight`).

```python
from recon_graphrag.extraction.validator import SchemaValidator

validator = SchemaValidator()
validated = validator.validate(extraction, schema)
```

### 3. `GraphDocumentAssembler`

[`recon_graphrag.extraction.assembler.GraphDocumentAssembler`](../recon_graphrag/extraction/assembler.py) merges per-chunk extractions into a single `GraphDocument`, deduplicating entities and aggregating relationship weights.

```python
from recon_graphrag.extraction.assembler import GraphDocumentAssembler

assembler = GraphDocumentAssembler()
graph_doc = assembler.assemble(
    document_id="doc:test",
    text_hash="sha256...",
    chunks=chunks,
    chunk_extractions={chunk.id: validated for chunk, validated in zip(chunks, validations)},
    chunk_claims=None,  # optional: dict[chunk_id, list[ExtractedClaim]]
    metadata={"source": "advanced-example"},
    graph_name="entity-graph",
)
```

### Chunking primitives

[`recon_graphrag.extraction.chunking`](../recon_graphrag/extraction/chunking.py) provides two chunk builders:

- `TextChunker` — sliding windows measured in characters or tokens.
- `PageWindowBuilder` — page-level sliding windows that join multiple pages into one chunk.

```python
from recon_graphrag.extraction.chunking import TextChunker, PageWindowBuilder

chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
chunks = chunker.chunk_text(text, document_id="doc:test", metadata={"source": "text"})

window_builder = PageWindowBuilder(window_size=2, window_overlap=1)
page_chunks = window_builder.build_windows(
    pages,
    document_id="doc:test",
    metadata={"source": "pages"},
)
```

---

## GraphStore / GraphWriter

[`recon_graphrag.graphdb.base`](../recon_graphrag/graphdb/base.py) defines `GraphStore` and `GraphWriter`:

- `GraphStore` — composed database protocol (`QueryStore`, `IndexStore`, `VectorStore`, `SummaryStore`, `CommunityStore`, `GraphReadStore`).
- `GraphWriter` — minimal write-only contract (`write_graph_document`).

`GraphBuilderPipeline` accepts a `graph_writer` parameter that only needs to
satisfy `GraphWriter`. Use this when you want to intercept the assembled
`GraphDocument` before it is written to the database.

### Save extracted entities and relationships as JSON

After extraction, the assembled `GraphDocument` contains the document, chunks,
entities, relationships, and evidence links. Save it with
`save_graph_document_json()` when you want a reusable JSON artifact before
database ingestion.

```python
from recon_graphrag import save_graph_document_json

save_graph_document_json(graph_document, "artifacts/my_graph.json")
```

Use `load_graph_document_json()` later when you want to ingest the saved
artifact without running extraction again.

### Saved JSON shape

The file produced by `save_graph_document_json()` contains the complete
`GraphDocument`:

```json
{
  "document": {
    "id": "doc:inception-example",
    "text_hash": "a1b2c3...",
    "metadata": {"source": "advanced-example"},
    "graph_name": "entity-graph"
  },
  "chunks": [
    {
      "id": "doc:inception-example:chunk:0",
      "document_id": "doc:inception-example",
      "text": "Christopher Nolan directed Inception. Hans Zimmer composed the score.",
      "index": 0,
      "metadata": {"char_start": 0, "char_end": 73}
    }
  ],
  "entities": [
    {
      "id": "<uuid-for-ent-1>",
      "type": "Person",
      "canonical_key": "ent-1",
      "human_readable_id": "ent-1",
      "properties": {
        "name": "Christopher Nolan",
        "title": "Christopher Nolan",
        "description": "Film director",
        "canonical_key": "ent-1",
        "human_readable_id": "ent-1"
      }
    },
    {
      "id": "<uuid-for-ent-2>",
      "type": "Movie",
      "canonical_key": "ent-2",
      "human_readable_id": "ent-2",
      "properties": {
        "name": "Inception",
        "title": "Inception",
        "description": "Science fiction film",
        "canonical_key": "ent-2",
        "human_readable_id": "ent-2"
      }
    },
    {
      "id": "<uuid-for-ent-3>",
      "type": "Person",
      "canonical_key": "ent-3",
      "human_readable_id": "ent-3",
      "properties": {
        "name": "Hans Zimmer",
        "title": "Hans Zimmer",
        "description": "Composer",
        "canonical_key": "ent-3",
        "human_readable_id": "ent-3"
      }
    }
  ],
  "relationships": [
    {
      "id": "<uuid-for-ent-1-directed-ent-2>",
      "source_id": "<uuid-for-ent-1>",
      "target_id": "<uuid-for-ent-2>",
      "type": "DIRECTED",
      "properties": {
        "canonical_key": "ent-1:DIRECTED:ent-2",
        "human_readable_id": "ent-1:DIRECTED:ent-2",
        "description": "Christopher Nolan directed Inception",
        "weight": 1.0,
        "source_chunk_ids": ["doc:inception-example:chunk:0"]
      }
    },
    {
      "id": "<uuid-for-ent-3-composed-music-ent-2>",
      "source_id": "<uuid-for-ent-3>",
      "target_id": "<uuid-for-ent-2>",
      "type": "COMPOSED_MUSIC",
      "properties": {
        "canonical_key": "ent-3:COMPOSED_MUSIC:ent-2",
        "human_readable_id": "ent-3:COMPOSED_MUSIC:ent-2",
        "description": "Hans Zimmer composed music for Inception",
        "weight": 1.0,
        "source_chunk_ids": ["doc:inception-example:chunk:0"]
      }
    }
  ],
  "evidence_links": [
    {"chunk_id": "doc:inception-example:chunk:0", "entity_id": "<uuid-for-ent-1>"},
    {"chunk_id": "doc:inception-example:chunk:0", "entity_id": "<uuid-for-ent-2>"},
    {"chunk_id": "doc:inception-example:chunk:0", "entity_id": "<uuid-for-ent-3>"}
  ],
  "claims": []
}
```

Each entity's `description_observations` and the top-level `claims` list remain
in the artifact. `load_graph_document_json()` restores each claim as a
`ClaimRecord` and each observation as a `DescriptionObservation` with a typed
`SourceReference`. When you replay a loaded artifact, the writer keeps the
claims in the artifact instead of deleting them as stale claims.

### Save while using GraphBuilderPipeline

If you want the normal pipeline to write to the database and also save each
assembled `GraphDocument`, wrap the store with a small `GraphWriter`.

```python
from pathlib import Path

from recon_graphrag import (
    CypherGraphWriter,
    GraphBuilderPipeline,
    save_graph_document_json,
)
from recon_graphrag.models.graph import GraphDocument
from recon_graphrag.graphdb.base import GraphWriter


class ArtifactSavingWriter:
    def __init__(self, inner: GraphWriter, out_dir: str | Path):
        self.inner = inner
        self.out_dir = Path(out_dir)

    def write_graph_document(self, graph_document: GraphDocument) -> dict[str, int]:
        safe_id = "".join(
            char if char.isalnum() or char in ("-", "_") else "_"
            for char in graph_document.document.id
        )
        save_graph_document_json(
            graph_document,
            self.out_dir / f"{safe_id}.json",
        )
        return self.inner.write_graph_document(graph_document)


pipeline = GraphBuilderPipeline(
    graph_store=store,
    llm=llm,
    embedder=embedder,
    graph_writer=ArtifactSavingWriter(CypherGraphWriter(store), out_dir="artifacts"),
)
```

### Reserved persistence fields

User-controlled maps (`document.metadata`, `chunk.metadata`,
`entity.properties`, `relationship.properties`) must not carry the reserved keys
listed below. Unrestricted assignments can overwrite SDK-owned graph state after
`MERGE`, such as an entity `id` or chunk `text`.

`CypherGraphWriter` checks every record map in the artifact *before* running a
single query. If any key is reserved it raises `ValueError` naming the record
type and the offending keys, and nothing is written, so a rejected artifact
leaves the database untouched.

SDK-owned keys rejected in every map: `id`, `graph_name`, `created`, `updated`,
`embedding`, `description_summary_status`, `description_input_fingerprint`,
`description_summary_updated`, `description_summary_error`,
`description_summary_fallback`, `description_sources`, `strength_sources`,
`embedding_input_fingerprint`, `embedding_content_fingerprint`,
`embedding_model_fingerprint`, `uid`, `__recon_write_lock`.

`__recon_write_lock` is a transient writer lock. The writer removes it before
commit, and a rollback removes it automatically.

Rejected on top of those:

| Map | Additional reserved keys |
| --- | --- |
| `document.metadata` | `text_hash` |
| `chunk.metadata` | `text`, `index` |
| `entity.properties` | `type`, `descriptions`, `observation_count` |
| `relationship.properties` | `descriptions` |

Existing supported inputs remain unchanged:

- Use `metadata["document_id"]` for document identity. It stays authoritative
  for the document record and for chunk `document_id` references; no key
  rename happens.
- Page metadata `id` is converted to `source_ids` by the page-window path, so
  page IDs are preserved without a reserved key.
- Schema-declared properties are validated normally; an application field that
  really is named `id` is still rejected at write time. Rename it (for example
  `external_id`) and resubmit. Undeclared properties continue to be filtered by
  schema validation as before.

- Canonical IDs, entity names/titles/descriptions, and relationship evidence IDs
  remain supported. Relationship `weight` and `observation_count` retain their
  existing derived-value handling; strength handling is unchanged.

Recovering from a rejection:

1. Read the error: it names the record map and the offending keys.
2. For document identity, use metadata `document_id`. For descriptive identifiers,
   rename the key to a nonreserved name such as `external_document_id` or
   `employee_id`. If the conflicting field is schema-declared, update the schema
   and rerun extraction; repeating the unchanged schema will not fix it.
3. Resubmit the corrected input. If you already have a `GraphDocument`, correct
   its property map and retry the write without extraction, leaving its typed
   identity fields intact. The SDK does not rename, drop, or retry automatically.

For pipeline document identity, a nonempty metadata `document_id` takes precedence
over `source`, then `title`, then the text-derived ID. Changing a lower-priority
value does not replace an explicit identity.

This guarantee applies to reserved-key rejection for one artifact only.
If a later document is rejected, earlier artifacts remain written.
A custom store without the `_transaction` hook can still leave partial writes. Built-in Neo4j and Memgraph stores write one
document inside one transaction, so a failure inside a single document write
rolls that document back. A custom store with the `_transaction` hook must run
the writer's entity-lock queries and report the locked identities. The writer
fails the document write after bounded retries when it cannot verify that lock
set. Extraction may already have incurred provider costs before validation; a
high-level retry may repeat that work.

### Implement a custom GraphStore

Implement every method in `GraphStore` to add a new backend. The protocol covers index management, entity resolution, vector/keyword search, community detection/persistence, and validation. The Neo4j and Memgraph store tests show the shared contract alongside backend-specific query behavior.

Async SDK components call these synchronous methods on worker threads. A custom implementation must support concurrent calls from multiple threads. Each call must own its session and return materialized data. The SDK uses the default executor and adds no setting. It provides no stage-wide lock and no snapshot across calls.

```python
from recon_graphrag.graphdb.base import GraphStore

class InMemoryGraphStore(GraphStore):
    backend_name = "in-memory"

    def execute_query(self, query: str, parameters: dict | None = None) -> list[dict]:
        ...

    # ... implement remaining GraphStore methods
```

See [`recon_graphrag/graphdb/base.py`](../recon_graphrag/graphdb/base.py) for the complete protocol.

---

## Run entity resolution independently

`GraphBuilderPipeline` calls entity resolution after writing extracted entities.
You can also call `create_entity_resolver(store).resolve(...)` directly when graph
data is already loaded and you want to merge duplicate entities without re-extracting.

Start with a dry run:

```python
import asyncio

from recon_graphrag import create_entity_resolver
from examples.config import get_neo4j_store


async def main():
    store = get_neo4j_store()
    resolver = create_entity_resolver(store)

    result = await resolver.resolve(
        strategy="normalized",
        graph_name="entity-graph",
        dry_run=True,
    )
    print(result)


asyncio.run(main())
```

Then run `resolve()` with `dry_run=False` to apply merges:

```python
result = await resolver.resolve(
    strategy="normalized",
    graph_name="entity-graph",
    dry_run=False,
)
```

Supported strategies:

| `strategy` | Behavior |
| ---- | ---- |
| `"exact"` | Merge entities with the same raw `resolve_property` value. |
| `"normalized"` | Merge case, punctuation, whitespace, and common organization-suffix variants. |
| `"fuzzy"` | Use string similarity to merge high-confidence matches and return lower-confidence review candidates. |
| `"hybrid"` | Combine normalized/fuzzy matching with optional aliases, embeddings, and LLM review. |

For `strategy="fuzzy"`, pass fuzzy-specific thresholds:

```python
result = await resolver.resolve(
    strategy="fuzzy",
    graph_name="entity-graph",
    dry_run=True,
    merge_threshold=95.0,
    review_threshold=85.0,
    max_candidates_per_entity=20,
)
```

For `strategy="hybrid"`, pass the extra signals you want to use:

```python
from recon_graphrag import create_entity_resolver
from examples.config import get_embedder, get_llm, get_neo4j_store

store = get_neo4j_store()
embedder = get_embedder()
llm = get_llm()
resolver = create_entity_resolver(store)

result = await resolver.resolve(
    strategy="hybrid",
    graph_name="entity-graph",
    dry_run=True,
    embedder=embedder,
    llm=llm,
    aliases={
        "IBM": ["International Business Machines"],
        "Person": {
            "Bob Iger": ["Robert Iger"],
        },
    },
    llm_guidance="Only merge people when the context clearly refers to the same individual.",
)
```

Hybrid LLM review uses compact entity profiles rather than only candidate
names. Profiles include safe defaults such as display names, descriptions,
readable keys, aliases, labels, and non-internal properties. You can narrow the
extra properties sent to the LLM:

```python
result = await resolver.resolve(
    strategy="hybrid",
    graph_name="entity-graph",
    dry_run=True,
    embedder=embedder,
    llm=llm,
    context_properties={
        "Movie": ["year", "description"],
        "Person": ["description", "birth_date"],
    },
)
```

Use conflict properties when same-name entities should stay separate if a
domain key differs:

```python
result = await resolver.resolve(
    strategy="hybrid",
    graph_name="entity-graph",
    dry_run=True,
    embedder=embedder,
    llm=llm,
    conflict_properties={
        "Movie": ["year"],
        "Person": ["birth_date"],
    },
    llm_guidance="Do not merge entities when configured properties conflict.",
)
```

For example, `Movie` entities named `Titanic` with `year=1953` and `year=1997`
are returned as blocked review candidates when `conflict_properties={"Movie":
["year"]}` is configured. Missing values do not block; explicit unequal values
do.

By default, the LLM review is returned for audit but does not merge the review
candidates. To let hybrid resolution apply LLM-approved merges, opt in
explicitly:

```python
result = await resolver.resolve(
    strategy="hybrid",
    graph_name="entity-graph",
    embedder=embedder,
    llm=llm,
    allow_ai_auto_merge=True,
)
```

Auto-merge only promotes candidates whose LLM review returns
`same_entity=true`, `merge_allowed=true`, and a confidence at or above
`merge_threshold / 100`. Use `dry_run=True` with the same options first when you
want to inspect `ai_merged_review_groups` before mutating the graph.

The returned dictionary includes `merged_groups`, `merged_nodes`,
`candidate_groups`, `review_groups`, `ai_merged_review_groups`, and `signals`.
In a dry run, `merged_groups` reports groups that would be merged, while
`merged_nodes` stays `0` because no write occurs.
On Memgraph, `merged_nodes` counts nodes from committed merge groups only.
A skipped stale group adds no count. A failure rolls back its complete group.
Concurrent entity resolution on the same graph is not covered.

### How this relates to pipeline deduplication

There are two deduplication moments in the graph-building flow:

| Step | Where it happens | Scope |
| ---- | ---- | ---- |
| Assembly deduplication | `GraphDocumentAssembler` | In-memory, within the `GraphDocument` being assembled from one extraction run. It collapses repeated extracted entities and relationships before database write. |
| Entity resolution | `BaseEntityResolver.resolve` | Database-level, across persisted `__Entity__` nodes for a `graph_name`. This is the same resolver that `GraphBuilderPipeline` calls when `perform_entity_resolution=True`. |

So independent entity resolution is not a different algorithm from the
GraphBuilderPipeline step. It is the same store-level resolver, called manually.
It is different from `GraphDocumentAssembler` deduplication, which happens
earlier and only sees the current extraction artifact.

For best results, run store-level entity resolution after graph writes and
before entity embedding or community detection. If you resolve entities after
building embeddings, communities, or summaries, treat those downstream artifacts
as stale and rebuild or validate them before relying on search quality.

Backend notes:

- Neo4j non-dry-run merges require APOC. If APOC is unavailable, the resolver
  returns a skipped result instead of failing the whole build.
- Memgraph uses its own merge implementation and does not require APOC.
- Memgraph runs one transaction per merge group. It re-reads membership and ownership on each attempt.
  Before the first merge, it checks every group for foreign or unscoped incident relationships.
  That preflight does not make the complete run atomic; a later group failure does not roll back earlier groups.
  A store without `_transaction()` support fails before mutation.
- `graph_name` matters. Resolution only compares entities inside the requested
  graph.

---

## Retrieval primitives

You can instantiate retrievers directly for fine-grained control over index names, prompts, or result formatting.

All three search classes return a [`SearchResult`](../recon_graphrag/models/types.py)
with `query`, `mode`, `answer`, `context`, and optional `citations`. Pass
`include_graph_evidence=True` to also fill `graph` with the entity nodes and
directed relationships included in synthesis (see
[Structured Graph Evidence](./06-search.md#structured-graph-evidence)).

```python
SearchResult(
    query="Who directed Inception?",
    mode="local",
    answer="Christopher Nolan directed Inception.",
    context="=== Graph Facts ===\n[Person] Christopher Nolan: Film director\nChristopher Nolan --[DIRECTED]--> Inception\n\n=== Source Text ===\nChristopher Nolan directed Inception.",
    citations=[
        Citation(
            document_id="doc:custom",
            chunk_id="doc:custom:chunk:0",
            metadata={"record_id": "row-42", "collection": "movies"},
        )
    ],
    graph={
        "nodes": [{"id": "Christopher_Nolan", "name": "Christopher Nolan", "labels": ["Person"]}],
        "edges": [],
        "provenance": {"graph_name": "entity-graph", "mode": "local"},
        "truncation": {"applied": False, "dropped_nodes": 0, "dropped_edges": 0},
    },
)
```

Citation metadata is intentionally flexible. It is copied from document and chunk metadata.
Callers can use row IDs, item IDs, file IDs, API object IDs, ticket IDs, page ranges, or other source keys.
No graph-schema change is required.

### `LocalSearchRetriever`

Entity-centric search: vector + keyword retrieval on entities, subgraph traversal, then an LLM answer.

```python
from recon_graphrag.retrieval.search_local import LocalSearchRetriever

retriever = LocalSearchRetriever(
    graph_store=store,
    llm=llm,
    embedder=embedder,
    answer_prompt=LOCAL_ANSWER_PROMPT,
)
result = await retriever.search("Who directed Inception?", top_k=10)
```

### `GlobalSearchRetriever`

Community-report-based map-reduce search.

```python
from recon_graphrag.retrieval.search_global import GlobalSearchRetriever

retriever = GlobalSearchRetriever(
    graph_store=store,
    llm=llm,
    map_prompt=GLOBAL_MAP_PROMPT,
    reduce_prompt=GLOBAL_REDUCE_PROMPT,
    graph_name="entity-graph",
)
result = await retriever.search("What are the main themes?", community_level="coarsest")

# Opt-in: context-only scored points without a reduce call.
point_retriever = GlobalSearchRetriever(
    graph_store=store,
    llm=llm,
)
point_result = await point_retriever.search(
    "What are the main themes?",
    community_level="coarsest",
    synthesize_response=False,
)
```

### `DriftSearchRetriever`

Hybrid of local entity context and community context.

```python
from recon_graphrag.retrieval.search_drift import DriftSearchRetriever
from recon_graphrag.retrieval.drift_types import DriftSearchConfig

retriever = DriftSearchRetriever(
    graph_store=store,
    llm=llm,
    embedder=embedder,
    reduce_prompt=DRIFT_ANSWER_PROMPT,
    graph_name="entity-graph",
    config=DriftSearchConfig(primer_top_k=3, community_level="finest"),
)
result = await retriever.search(
    "How does Hans Zimmer connect Inception to Dune?",
    top_k=10,
)
```

### `HybridEntityRetriever`

The underlying entity retriever used by local and DRIFT search. It performs vector and keyword search, merges scores, and returns a `RetrievalResult` of context rows.

```python
from recon_graphrag.retrieval.hybrid import HybridEntityRetriever

retriever = HybridEntityRetriever(
    graph_store=store,
    embedder=embedder,
    retrieval_query=None,  # use default query; pass a custom Cypher string to override
    vector_index_name="entity-embeddings",
    fulltext_index_name="entity-names",
    context_mode="local",  # or "drift"
)
result = await retriever.search("Who directed Inception?", top_k=10)
```

A custom `retrieval_query` is responsible for its own limits. The default query enforces `rel_limit` and `source_limit`, passed through `query_params`.
A custom query that ignores them returns every matched row. Thus, a hub entity can still send its whole neighborhood to Python.

### `MixedContextBuilder`

Builds mixed context from an entity subgraph for local search. Collects five
candidate types — seed entities, relationships, text units (chunks), community
reports, and claims — then ranks and token-packs them into a single context
string.

```python
from recon_graphrag.retrieval.mixed_context import MixedContextBuilder

builder = MixedContextBuilder(
    graph_store=store,
    embedder=embedder,
    graph_name="entity-graph",
)

result = builder.build_context(
    entity_matches=[{"id": "Christopher_Nolan", "score": 0.95}],
    entity_context_rows=[...],  # from HybridEntityRetriever
    token_budget=12000,
    community_level="coarsest",
)

print(result.context)        # rendered context string
print(result.citations)      # resolved citations
print(result.used_tokens)    # tokens consumed
```

| Parameter | Default | Description |
| --- | --- | --- |
| `entity_matches` | — | Ranked entity matches from hybrid retrieval (`[{"id": str, "score": float}]`). |
| `entity_context_rows` | — | Context rows from `HybridEntityRetriever.search()` (`RetrievalResult.items`). |
| `token_budget` | — | Total token budget for the context. |
| `allocation` | `{"text_units": 0.50, "community_reports": 0.10, "graph_facts": 0.40}` | Ratios per category. |
| `community_level` | `"coarsest"` | Which community level to fetch reports from. |
| `synthesize_citation_metadata` | `False` | Inject compact citation metadata into source text chunks for synthesis. |
| `synthesis_metadata_keys` | `None` | Optional metadata keys to retain when `synthesize_citation_metadata=True`. |
| `resolve_citations` | `True` | Resolve chunk and reference citations now; DRIFT actions pass `False` to defer to reduction unless `synthesize_citation_metadata=True`. |

The builder distributes the token budget across three categories:

- **Text units** (50%): source chunks linked to matched entities, ranked by coverage.
- **Community reports** (10%): reports from communities containing matched entities, ranked by how many matched entities fall in each community, then by rating.
- **Graph facts** (40%): entity descriptions, relationships, and claims, ranked by weight/evidence.

Unused tokens overflow into other categories automatically.

### DRIFT data types

`DriftAction` and `DriftQueryState` track the iterative DRIFT traversal:

```python
from recon_graphrag.retrieval.drift_types import DriftAction, DriftQueryState, DriftSearchConfig
```

**`DriftAction`** — one step in the DRIFT traversal tree:

| Field | Type | Description |
| --- | --- | --- |
| `id` | `str` | Unique action identifier (e.g. `"primer"`, `"a1"`, `"a2"`). |
| `parent_id` | `str \| None` | Parent action ID (`None` for the primer). |
| `depth` | `int` | Parent-chain depth (0 for primer), not the round number. |
| `query` | `str` | The follow-up question this action addresses. |
| `answer` | `str` | LLM-generated answer for this action. |
| `score` | `float` | Confidence score (0-100). |
| `status` | `str` | `"pending"`, `"completed"`, or `"failed"`. |
| `context` | `str` | Local context retrieved for this action. |
| `citations` | `list` | Resolved citations. |
| `follow_ups` | `list[str]` | Follow-up questions generated by the LLM. |
| `references` | `list[dict]` | Entity/claim references from the LLM. |
| `report_ids` | `list[str]` | Community report IDs used. |
| `graph` | `dict` | Optional per-action graph evidence dict (remains `{}` in current deferred reduction flow). |
| `parent_score` | `float` | Score of the parent action (or primer) used to rank the pending pool. |

**`DriftQueryState`** — accumulated state of a DRIFT search:

| Field | Type | Description |
| --- | --- | --- |
| `query` | `str` | Original user query. |
| `primer_reports` | `list[dict]` | Community reports from the primer phase. |
| `actions` | `list[DriftAction]` | All completed and pending actions. |
| `stopping_reason` | `str` | Why traversal stopped: `all_actions_completed`, `max_llm_calls_reached`, or `max_rounds_reached`. |
| `total_llm_calls` | `int` | LLM calls consumed so far. |
| `phase_tokens` | `dict` | Token telemetry per phase. |
| `failures` | `list[str \| dict[str, str]]` | Non-fatal error messages and citation-warning dicts. |
| `phase_ms` | `dict` | Phase latency timings in integer milliseconds (`traversal`, `reduce`, `total`). |

---

## Community primitives

[`recon_graphrag.communities.pipeline.CommunityPipeline`](../recon_graphrag/communities/pipeline.py) is a convenience wrapper around two steps:

1. `create_community_detector(store, ...).detect()` — run the Leiden algorithm.
2. `CommunitySummarizer` — generate a structured report per community.

You can call these steps individually if you need more control:

```python
from recon_graphrag import CommunitySummarizer, create_community_detector

detector = create_community_detector(store, graph_name="entity-graph")
stats = detector.detect()

summarizer = CommunitySummarizer(store, llm, graph_name="entity-graph")
reports, summary_stats = await summarizer.generate_all(level=0)
```

### Publication and report freshness

`create_indexes()` must run before community detection on a built-in store. Built-in detection requires the exact `CommunityGeneration` uniqueness constraint. A missing or incompatible constraint fails closed before any community changes. See [community publication constraint](04-indexing.md#community-publication-constraint).

One detection invocation computes the hierarchy first. It then advances the graph's generation state record, replaces the hierarchy, writes every community and membership with that generation, and reads the stats in one transaction. A failure rolls back the complete replacement. The unique state record serializes only this replacement; no lease or build-wide lock exists.
Each Neo4j invocation uses its own GDS projection name. Concurrent invocations cannot share or drop each other's projection. Memgraph detection reads its entity subgraph without an SDK-owned projection.

The SDK does not coordinate detection with graph building or entity resolution. Stop those writers before you run community detection. Do not drop constraints, drop indexes, or purge graph data during detection; see [schema removal and graph purge](04-indexing.md#schema-removal-and-graph-purge).

Communities become visible when the replacement transaction commits. Reports are later per-community writes. A successful report is visible immediately; a failed report stores a failure marker. A concurrent replacement rejects older report and vector writes from the pipeline and returns `status="degraded"` with `community_generation_changed`.

A direct `CommunitySummarizer.generate_all()` call without a bound token captures one generation for each invocation. A reused summarizer captures the new generation on its next call. If an invocation cannot read exactly one generation, it writes no report. Same-generation concurrent direct summarizer writes are not ordered; run one direct pass at a time for the same community. `VectorStore` enforces certified generation checks on every report write.

The managed report embedding pass refreshes missing, legacy, text-changed, and model-changed vectors. Each managed pass attempts each report key at most once; a later managed pass retries failures. A late vector or failure mark from an older text, generation, or revision is rejected. The report index dimension must match the embedder that creates the vectors. The model fingerprint is best effort: an endpoint or Azure deployment switch with an unchanged fingerprint does not trigger a refresh.

`VectorStore.get_unembedded_community_reports()` and `VectorStore.upsert_community_report_vectors()` implement certified snapshot checks directly. Pass `exclude_keys` between pages in a manual loop to avoid repeating a failing report. Use `CommunityReportEmbedder` for managed refresh and failure retries.

### Destruction safety

`create_community_detector(store, ...).detect()` replaces the graph's communities all-or-nothing. It
computes the new hierarchy first, then advances the generation state record,
deletes and writes `Community` nodes, `IN_COMMUNITY` memberships, and parent
links inside a single transaction. If projection, the Leiden procedure, or any
write fails, the previous communities, their reports, and the state record stay
in the graph and the error propagates.

`create_indexes()` is strictly additive. It inspects the existing indexes and
reuses any index whose definition matches the configuration. It also installs
the identity and `CommunityGeneration` constraints. A name that is
taken by an incompatible definition (wrong label, properties, dimensions, or
similarity function) raises `ValueError` instead of dropping and recreating it.
Replacing an index therefore stays an explicit administrative action:

```python
store.drop_indexes()   # explicit, drops the configured indexes only
store.create_indexes()
```

`drop_indexes()` keeps the constraints. Stop graph builds, community detection,
and entity resolution before you drop constraints or purge graph data.

### Backend differences (verified against live containers)

- **Publication constraint.** Both backends require the unique `CommunityGeneration.graph_name` constraint from `create_indexes()`. Neo4j verifies the exact named constraint; Memgraph verifies the label and property.
- **Hierarchy.** `max_levels` and `PARENT_COMMUNITY` edges are exercised on
  Neo4j, where GDS Leiden reports intermediate communities. MAGE's
  `leiden_community_detection.get_subgraph()` returns a single level per node,
  so Memgraph communities are flat in practice.
- **Determinism.** GDS honours `random_seed`; MAGE exposes no seed, so community
  ids and counts can differ between identical reruns on Memgraph. A rerun still
  replaces the previous hierarchy; it never accumulates stale communities.
- **Index verification.** Neo4j exposes index names and vector configuration in
  `SHOW INDEXES`, so compatible indexes are reused and a dimension or similarity
  mismatch raises `ValueError`. Memgraph's `SHOW INDEX INFO` omits vector index
  names and dimensions; `SHOW VECTOR INDEX INFO` reports them, so vector indexes
  are verified there too and compatible ones are reused. On a Memgraph release
  without `SHOW VECTOR INDEX INFO`, an existing vector index cannot be verified
  and setup fails closed with an actionable message; drop it explicitly before
  recreating it. Text indexes are fully described by type, label, and
  properties, so a matching one is reused.

---

## LLM / embedder base classes

The library depends on protocols, not concrete providers.

### `BaseLLM`

[`recon_graphrag.llm.base.BaseLLM`](../recon_graphrag/llm/base.py) requires only two methods:

```python
from recon_graphrag.llm import LLMResponse
from recon_graphrag.llm.base import BaseLLM

class MyLLM(BaseLLM):
    def invoke(self, prompt: str, **kwargs) -> LLMResponse:
        return LLMResponse(content="...")

    async def ainvoke(self, prompt: str, **kwargs) -> LLMResponse:
        return LLMResponse(content="...")
```

### `BaseEmbedder`

[`recon_graphrag.embeddings.base.BaseEmbedder`](../recon_graphrag/embeddings/base.py) requires:

```python
from recon_graphrag.embeddings.base import BaseEmbedder

class MyEmbedder(BaseEmbedder):
    def embed_query(self, text: str, **kwargs) -> list[float]:
        return [0.1, 0.2, 0.3]

    async def async_embed_query(self, text: str, **kwargs) -> list[float]:
        return self.embed_query(text)
```

---

## Manual extraction flow example

Putting it together: extract and save a reusable JSON artifact without
`GraphBuilderPipeline`. This is useful when you want to inspect the extraction,
reuse the same artifact across backends, or ingest it later.

```python
import hashlib
from pathlib import Path

from recon_graphrag import save_graph_document_json
from recon_graphrag.extraction.assembler import GraphDocumentAssembler
from recon_graphrag.extraction.chunking import TextChunker
from recon_graphrag.extraction.extractor import LLMGraphExtractor
from recon_graphrag.extraction.schema import GraphSchema
from recon_graphrag.extraction.validator import SchemaValidator


async def extract_to_json(text: str, schema: GraphSchema, llm, out_path: Path):
    chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.chunk_text(
        text,
        document_id="doc:custom",
        metadata={"record_id": "row-42", "collection": "movies"},
    )

    extractor = LLMGraphExtractor(llm)
    validator = SchemaValidator()
    assembler = GraphDocumentAssembler()

    chunk_extractions = {}
    for chunk in chunks:
        raw = await extractor.extract(chunk.text, schema=schema)
        chunk_extractions[chunk.id] = validator.validate(raw, schema)

    graph_doc = assembler.assemble(
        document_id="doc:custom",
        text_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        chunks=chunks,
        chunk_extractions=chunk_extractions,
        metadata={"source": "advanced", "record_id": "row-42"},
        graph_name="entity-graph",
    )

    save_graph_document_json(graph_doc, out_path)
    return graph_doc
```

---

## Concurrency is not a work limit

Every `*_concurrency` option in this SDK bounds how much runs **at the same
time**. None of them bound how much a call does in total, how much memory it
holds, or how much a provider bills for.

| Knob | Bounds | Does **not** bound |
| --- | --- | --- |
| `extraction_concurrency`, `document_concurrency` | Chunks/documents in flight during a build | Documents passed in, results returned, total LLM calls |
| `summarize_concurrency` | Community reports generated in parallel | Communities processed, reports returned |
| `map_concurrency` (global search) | Concurrent map LLM calls | Reports read, batches built, total map calls or tokens |
| `action_concurrency` (DRIFT) | Actions evaluated in parallel | Total actions, total LLM calls (`max_llm_calls` does that) |
| `batch_size` (entity embeddings) | Entities per database round trip | Provider calls (one per entity) |

Total-work limits are separate options and are often **unlimited by default**:
`max_map_calls`, `max_map_tokens`, and `max_reports` on
`GlobalSearchRetriever`, `max_llm_calls` on `DriftSearchConfig`,
`top_k_relationships` and `top_k_sources` on local and DRIFT search. The database
side of local and DRIFT limits returned relationships per direction and source
chunks per seed in Cypher; database traversal and sorting can still grow with
hub degree. `max_map_tokens` counts complete formatted map prompts with the
configured token counter (approximate by default), stopping before a batch that
does not fit. `max_reports` selects an ID-ordered subset before shuffling.

Budget work separately from concurrency: raising `map_concurrency` may shorten
a capped query, but does not reduce its total work. These input-work caps do not
guarantee provider output-token or billed-cost ceilings.

## Token usage observability

Every pipeline and search call tracks token usage **by default** and includes a `token_usage` summary in its result.
See [Token usage](05-pipelines.md#token-usage) for the default behavior, stage names, and `render_usage_table`. This section covers the primitives for when
you need more than the default.

Wrap an LLM with `track_usage()` to attach a `JsonlUsageSink` or your own `TokenUsageLedger` for totals across calls.
Also use it to track standalone components that do not wrap the LLM automatically:

- `CommunitySummarizer`
- `LLMGraphExtractor`
- `DescriptionSummarizer`
- `analyze_schema` and `aanalyze_schema`
- `create_entity_resolver(store).resolve(strategy="hybrid", llm=...)`

 `track_usage()` is idempotent,
so wrapping the LLM before passing it into a pipeline (e.g. to attach a custom
ledger) is always safe — the pipeline's own auto-wrap becomes a no-op.

```python
from recon_graphrag import render_usage_table, track_usage, usage_snapshot
from recon_graphrag.extraction.extractor import LLMGraphExtractor

llm = track_usage(create_llm(...))
extractor = LLMGraphExtractor(llm)  # a standalone primitive, not auto-wrapped
# ... run it inside a run scope ...
print(render_usage_table(usage_snapshot(llm)))
```

### Run scoping in web services

Pipelines create a run per invocation, so concurrent requests never mix
totals (contextvars isolate asyncio tasks and threads). To attribute usage to
your own request IDs, open the scope yourself — nested pipeline scopes reuse
the outermost run:

```python
from recon_graphrag import run_scope, usage_snapshot

@app.post("/build")
async def build(request_id: str, payload: BuildRequest):
    with run_scope(request_id):
        result = await pipeline.build_from_text(text=payload.text, schema=schema)
        return {"usage": usage_snapshot(llm)}
```

### Persisting and analyzing events

Attach a `JsonlUsageSink` to append every event (one JSON object per line) to
a file, then roll it up later:

```python
from recon_graphrag import (
    JsonlUsageSink,
    TokenUsageLedger,
    load_usage_events,
    summarize_events,
    track_usage,
)

ledger = TokenUsageLedger(sinks=[JsonlUsageSink("usage.jsonl")])
llm = track_usage(create_llm(...), ledger=ledger)

# ... run pipelines ...

rollup = summarize_events(load_usage_events("usage.jsonl"))
print(rollup["totals"]["total_tokens"])
```

Each JSONL line carries `ts`, `run_id`, `stage`, `model`, `input_tokens`,
`output_tokens`, `estimated`, and `latency_ms`, so cost computation and
dashboards can be built externally. See
[`examples/token_usage.py`](../examples/token_usage.py) for an end-to-end demo.

---

## Next steps

- Combine these primitives with custom `GraphWriter` for logging or caching.
- See [`docs/05-pipelines.md`](05-pipelines.md) for the high-level pipeline that wraps these steps.
- See [`docs/06-search.md`](06-search.md) for the search API reference.
