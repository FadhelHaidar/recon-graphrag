# Indexing

Recon-GraphRAG uses native vector and fulltext indexes in Neo4j and Memgraph. Each backend store exposes a backend-neutral `create_indexes()` method that creates the required indexes in one call.

## What `create_indexes` creates

```python
store.create_indexes(embedding_dim=1536)
```

This creates:

| Index name | Type | Indexed data |
| --------- | --------- | --------- |
| `entity-embeddings` | Vector | `__Entity__.embedding` |
| `entity-names` | Fulltext | `__Entity__.name` |
| `community-report-embeddings` | Vector | `Community.report_embedding` |
| Property indexes (6 composite in Neo4j; 9 single-property in Memgraph) | Range / label-property | `Chunk(graph_name, id)`, `__Entity__(graph_name, id/canonical_key/human_readable_id)`, `Claim(graph_name, id)`, `Community(graph_name, level)` |

`create_indexes()` also installs `CommunityGeneration` and `uid` uniqueness constraints. Community detection requires the `CommunityGeneration` constraint and fails closed without it.

These indexes power:

- Semantic search over entities.
- Keyword search over entity names.
- Semantic primer search for DRIFT mode (community report vectors).
- Scoped lookups for mixed context, citations, Global search, and DRIFT search.

---

## When to create indexes

Create indexes once after setting up a new graph database, before running any pipeline:

```python
store.create_indexes(embedding_dim=1536)
```

You do not need to recreate them every time you ingest more text, unless you change the embedding dimension or want to drop and rebuild the graph from scratch.

Run `create_indexes()` after an upgrade that adds managed schema. Community detection requires the `CommunityGeneration` constraint, and older graphs do not have it. The call is additive.

---

## Community publication constraint

`create_indexes()` creates the uniqueness constraint for the `CommunityGeneration` state record. The state record stores the current publication token for each graph. The unique property is `graph_name`, so one graph has one state record.

| Backend | Constraint definition |
| --- | --- |
| Neo4j | `community_generation_unique`: `UNIQUENESS` on `(:CommunityGeneration)` property `graph_name` |
| Memgraph | Unique constraint on `:CommunityGeneration` property `graph_name` |

Neo4j setup verifies the exact constraint name, type, label, and property. Memgraph setup verifies the unique type, label, and property. A missing or incompatible constraint raises an error. Setup never accepts a different definition.
Detection also verifies the constraint before it starts a replacement transaction. Detection fails before it changes communities when the constraint is absent.

The constraint does not backfill existing communities. The next successful detection creates the state record and writes its token to every new `Community` node. `Community` nodes from an older version keep no `generation` property until a detection replaces that graph's hierarchy.
Report vectors use a separate lazy refresh. See [report vector freshness](05-pipelines.md#report-vector-freshness-and-model-changes).

### Schema removal and graph purge

**Stop graph builds, community detection, and entity resolution before you drop constraints, drop indexes, or purge graph data.**
The publication state record serializes one replacement transaction only.
It does not lock across index removal, constraint removal, or a graph purge.
A maintenance write that overlaps detection can remove the constraint or records that detection needs.
Do not drop the `CommunityGeneration` constraint during normal operation.

---

## Identity constraints and existing graphs

`create_indexes()` also installs unique `uid` constraints for `Document`, `Chunk`, `__Entity__`, and `Claim` on both backends. A UID encodes the existing `(graph_name, id)` pair as `len(graph_name):graph_name:id`; it does not change public IDs or infer semantic identity. `uid` is writer-owned: do not supply it in metadata or entity properties.

Before creating constraints, setup checks for duplicate `(graph_name, id)` records within each label. A failure names the label, graph, ID, and duplicate count. Resolve those duplicates or rebuild the affected graph, then rerun setup; it never auto-merges them. Once the preflight passes, missing UIDs are backfilled. Equivalent constraints are accepted; other constraint errors propagate.

**Finish setup before starting concurrent graph building.** Two writes can match the same node or cause a database conflict.
The constraints prevent duplicate committed identities.
The writer also locks affected entities before it reads shared state, so distinct documents serialize on shared identities.
The built-in writer uses document transactions and retries selected conflicts. See [document replacement](05-pipelines.md#document-replacement-and-legacy-graphs) for its guarantees and retry limits.
The same ID in different graphs remains independent.

Index setup does not migrate legacy description/strength ownership. See [replacement and migration](05-pipelines.md#document-replacement-and-legacy-graphs). Index setup reuses compatible indexes and creates missing indexes. It raises an error for incompatible or unverifiable definitions; it does not drop indexes automatically.

---

## Embedding dimensions

The `embedding_dim` parameter must match the dimension of your embedder.

| Provider | Typical dimension | Notes |
| --------- | --------- | --------- |
| OpenAI `text-embedding-3-small` | 1536 | Default for OpenAI examples. |
| OpenAI `text-embedding-3-large` | 3072 | Pass `embedding_dim=3072`. |
| Azure OpenAI | 1536 or 3072 | Depends on the deployment. |
| Sentence-Transformers | Model-specific | Pass `embedding_dim=detect_embedding_dim(embedder)`; `create_indexes` does not inspect the embedder. |
| Ollama / OpenRouter | Varies | Check the model card and pass explicitly. |

For sentence-transformers, install the `[local-embeddings]` extra. Then detect the dimension and pass it explicitly:

```python
from recon_graphrag import create_embedder
from recon_graphrag.embeddings import detect_embedding_dim

embedder = create_embedder("sentence-transformer", model="all-MiniLM-L6-v2")
embedding_dim = detect_embedding_dim(embedder)
store.create_indexes(embedding_dim=embedding_dim)
```

For all other providers, pass `embedding_dim` explicitly.

### Reducing dimensions with model_params

Some OpenAI embedding models support a `dimensions` parameter:

```python
from recon_graphrag import create_embedder

embedder = create_embedder(
    "openai",
    model="text-embedding-3-small",
    api_key="sk-...",
    model_params={"dimensions": 512},
)

store.create_indexes(embedding_dim=512)
```

Make sure `embedding_dim` matches the `dimensions` value.

Pass `IndexConfig` only when you need to override the managed index names or labels:

```python
from recon_graphrag import IndexConfig

store.create_indexes(
    IndexConfig(entity_vector_index="custom-entity-embeddings"),
    embedding_dim=1536,
)
```

`IndexConfig` fields:

| Field | Default | Description |
| --- | --- | --- |
| `entity_vector_index` | `"entity-embeddings"` | Vector index name for entity embeddings. |
| `entity_fulltext_index` | `"entity-names"` | Fulltext index name for entity names. |
| `community_vector_index` | `"community-report-embeddings"` | Vector index name for community report embeddings. |
| `entity_label` | `"__Entity__"` | Node label for entities. |
| `community_label` | `"Community"` | Node label for communities. |
| `community_report_embedding_property` | `"report_embedding"` | Property name storing community report vectors. |

---

## Verify indexes

`IndexManager` provides a `verify()` helper that prints existing indexes and node/relationship counts. Import the dispatching `IndexManager` factory from the top-level package or a backend module:

```python
from recon_graphrag import IndexManager

IndexManager(store).verify()
```

This is useful during development to confirm that:

- All required indexes exist.
- The expected nodes and relationships were created.

---

## Rebuilding indexes

If you change the embedding dimension, explicitly drop and recreate the managed indexes.
Schedule maintenance: queries can fail while indexes are absent. This operation does not delete graph records.
`drop_indexes()` drops only the managed vector and fulltext indexes. It keeps uniqueness constraints and property indexes.

```python
store.drop_indexes()
store.create_indexes(embedding_dim=1536)
```

Existing vectors must also match the new dimension. Regenerate them with the matching embedder before serving searches.

---

## Backend-specific `IndexManager`

`IndexManager(store)` in `recon_graphrag.graphdb.index_manager` dispatches to the backend implementations (`recon_graphrag.graphdb.neo4j.index_manager` and `recon_graphrag.graphdb.memgraph.index_manager`) that `create_indexes()` calls. Use backend modules directly only when extending a backend.

---

## Next steps

- See the full indexing flow in [Quick Start](02-quickstart.md).
- Learn about pipeline parameters in [Pipelines](05-pipelines.md).
