# Movie Industry Example

The `examples/` directory contains a complete, runnable movie-industry project that demonstrates how to use Recon-GraphRAG end-to-end.

## Setup

Run these setup commands from the repository root:

```bash
uv sync --extra dev --group dev
cp .env.example .env
```

Set provider credentials in `.env`. Use a disposable database. The Compose
services expose Neo4j at `bolt://localhost:7688` and Memgraph at
`bolt://localhost:7689`; the example helpers otherwise default to port 7687.
Keep `NEO4J_URL` and `MEMGRAPH_URL` consistent with your database setup.
Then run the example commands from `examples/` with the environment active,
or prefix each Python command with `uv run`.

## Movie industry example

`examples/` is a full GraphRAG application for the film domain. It shows how to:

- Define a domain schema with many entity and relationship types.
- Configure multiple LLM/embedder providers.
- Customize retriever prompts for a domain.
- Build a graph from paginated text with per-document metadata.
- Run local, global, and DRIFT searches.

### Files

| File | Purpose |
| --------- | --------- |
| [schema.py](../examples/schema.py) | Domain schema with 14 entity types and 22 relationship types |
| [analyze_schema.py](../examples/analyze_schema.py) | Infer a candidate `GraphSchema` from the sample movie text |
| [config.py](../examples/config.py) | Multi-provider setup (Azure OpenAI, OpenRouter, local) and store getters for Neo4j and Memgraph |
| [common.py](../examples/common.py) | Shared backend registry, index setup helper, and search options |
| [prompts.py](../examples/prompts.py) | Domain-customized prompts for all retrievers |
| [custom_prompts.py](../examples/custom_prompts.py) | Print the assembled custom prompts sent to each stage without API calls |
| [data.py](../examples/data.py) | Sample movie text data with per-page metadata |
| [query_suite.py](../examples/query_suite.py) | Shared local, global, and DRIFT benchmark questions |
| [extract.py](../examples/extract.py) | Extract once into a database-neutral JSON graph artifact |
| [ingest.py](../examples/ingest.py) | Ingest the shared graph artifact into one or all graph backends |
| [structured_ingest.py](../examples/structured_ingest.py) | Ingest CSV rows with direct column mapping and optional notes extraction |
| [communities.py](../examples/communities.py) | Build communities for one or all graph backends |
| [search.py](../examples/search.py) | Run the shared query suite on Neo4j or Memgraph |
| [token_usage.py](../examples/token_usage.py) | Demonstrate token-usage reporting, custom scopes, and JSONL sink output |
| [advanced/compare_backends.py](../examples/advanced/compare_backends.py) | Compare graph stats and retrieval outputs across Neo4j and Memgraph |

### Provider selection

All build and search scripts accept `--llm-provider` and `--embedder-provider` flags:

```bash
python extract.py --llm-provider openrouter
python ingest.py --backend all --embedder-provider openrouter --llm-provider openrouter
python search.py --backend neo4j --llm-provider openrouter --embedder-provider openrouter
```

Supported LLM providers: `openrouter`, `azure_openai`, `openai`.  
Supported embedder providers: `openrouter`, `azure_openai`, `openai`, `sentence-transformer`.
The `sentence-transformer` provider requires the `[local-embeddings]` extra.

You can also set the `LLM_PROVIDER` and `EMBEDDER_PROVIDER` environment variables instead of passing flags. If neither is set, the scripts default to `openrouter`.
`ingest.py` uses `normalized` entity resolution by default and requires `--llm-provider` only when you pass `--strategy hybrid`.

### Search modes per test case

`search.py` runs the query modes declared by each test case in the shared suite (e.g. `["local"]`, `["global", "drift"]`, `["local", "global", "drift"]`). The `--modes` flag filters which cases to run, not which modes are executed within a case.

### Run the example with Neo4j

1. Start Neo4j with APOC and GDS:

   ```bash
   docker compose up -d
   ```

2. Copy and fill in your environment variables:

   ```bash
   cp .env.example .env
   ```

3. Extract and ingest the shared graph artifact:

   ```bash
   cd examples
   python extract.py --llm-provider openrouter
   python ingest.py --backend neo4j --embedder-provider openrouter --llm-provider openrouter
   ```

4. Build communities:

   ```bash
   python communities.py --backend neo4j --llm-provider openrouter --embedder-provider openrouter
   ```

5. Run test queries:

   ```bash
   python search.py --backend neo4j --llm-provider openrouter --embedder-provider openrouter
   ```

### Run the example with Memgraph

1. Start Memgraph with MAGE:

   ```bash
   docker compose up -d memgraph
   ```

2. Ensure `MEMGRAPH_URL` is set in your environment (default is `bolt://localhost:7689`).

3. Extract once if you have not already, then ingest the shared graph artifact:

   ```bash
   cd examples
   python extract.py --llm-provider openrouter
   python ingest.py --backend memgraph --embedder-provider openrouter --llm-provider openrouter
   ```

4. Build communities:

   ```bash
   python communities.py --backend memgraph --community-gamma 3.0 --llm-provider openrouter --embedder-provider openrouter
   ```

5. Run test queries:

   ```bash
   python search.py --backend memgraph --llm-provider openrouter --embedder-provider openrouter
   ```

### Compare Neo4j and Memgraph

To compare outputs fairly, ingest all configured graph backends from the same artifact before building communities:

```bash
python extract.py --llm-provider openrouter
python ingest.py --backend all --embedder-provider openrouter --llm-provider openrouter
python communities.py --backend all --llm-provider openrouter --embedder-provider openrouter
python advanced/compare_backends.py --limit 5
```

### Schema highlights

The movie schema includes `Movie`, `Person`, `Studio`, `Award`, `Theme`, `Technique`, `Character`, and `Genre` entities.
Relationships include `DIRECTED`, `ACTED_IN`, `PRODUCED`, `WON_AWARD`, `NOMINATED_FOR`, `EXPLORES`, `USES_TECHNIQUE`, and `SET_IN`.

### Prompt customization

`prompts.py` overrides the default answer, map, reduce, and retrieval prompts so the retrievers answer in the style of a film analyst. This is the recommended pattern for production use: copy the defaults, then tailor them to your domain.

### Adapting the example to your domain

To create your own example:

1. Copy `examples/` to a new directory.
2. Rewrite `schema.py` with your domain's entities and relationships.
3. Update `config.py` with your preferred providers.
4. Replace `data.py` with your own documents.
5. Adjust `prompts.py` to match your domain's language.
6. Update the extract, ingest, community, and search scripts to call your new modules.

---

## Next steps

- Read the [Quick Start](02-quickstart.md) for a minimal version of the same flow.
- Learn about schema design in [Schema](03-schema.md).
- Explore search modes in [Search](06-search.md).
