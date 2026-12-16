# Testing

Run commands from the repository root. Use `uv run pytest` unless you have
activated an environment with the development dependencies installed.

This guide explains how to run the Recon-GraphRAG test suite. It covers mandatory tests, optional integration tests, and which commands to run for different kinds of changes.

The short version:

- Run mandatory tests while developing: `pytest -m "not integration"`
- Mandatory tests use fake or monkeypatched clients. They do not require the `[local-embeddings]` extra.
- Run provider smoke tests when changing provider setup.
- Run database tests when changing graph store behavior.
- Run workflow tests when changing pipeline orchestration with deterministic fakes.
- Run E2E tests for full confidence against real services.

## Testing model

The suite is split into layers by dependency cost and determinism.

### Mandatory tests

Mandatory tests are fast, local, and deterministic. They do not require real provider credentials or a live graph database.

They use fake graph stores, fake Bolt drivers/sessions, fake LLMs, fake embedders, monkeypatched provider clients, and in-memory assertions.

They answer questions like:

- Does our code call the right method?
- Does it pass the right parameters?
- Does it produce the right result shape?
- Does it handle expected failure paths?
- Does each local algorithm behave correctly?

### Integration test tiers

Integration tests are marked with `@pytest.mark.integration`. They are collected by `pytest`, but skip unless explicit run flags and required environment variables are set.

There are four tiers, each with its own marker and run flag:

| Tier | Marker | Run flag | What it proves |
| --- | --- | --- | --- |
| **Provider** | `@pytest.mark.provider` | `RUN_PROVIDER_INTEGRATION_TESTS` | Real LLM/embedder endpoints return usable responses. |
| **Database** | `@pytest.mark.database` | `RUN_DATABASE_INTEGRATION_TESTS` | Real Neo4j/Memgraph stores persist and query correctly. |
| **Workflow** | `@pytest.mark.workflow` | `RUN_WORKFLOW_INTEGRATION_TESTS` | Full pipeline (extraction → build → community → search) works against real databases with deterministic fake AI. No provider cost. |
| **E2E** | `@pytest.mark.e2e` | `RUN_E2E_INTEGRATION_TESTS` | Full pipeline works end-to-end with real LLM, real embedder, and real database. Highest cost. |

Use disposable databases only. Integration tests write and delete graph data.
Configure the selected services and credentials before enabling a tier. Provider
and E2E tests can incur costs. External-service failures can make results unstable.

> **Warning:** If your `.env` file sets integration run flags, those tests will attempt to run against live services under plain `pytest`. Always use `pytest -m "not integration"` for local-only development.

---

## Dependency classification

| Test area | Real LLM | Real embeddings | Real graph DB | What it proves |
| --- | ---: | ---: | ---: | --- |
| `tests/compatibility/` | No | No | No | Public exports, signatures, layer rules, ingestion, search, and community contracts. |
| `tests/extraction/` | No | No | No | JSON parsing, schema validation, chunking, and graph document assembly. |
| `tests/llm/` | No | No | No | LLM protocol and factory behavior using fake or monkeypatched clients. |
| `tests/embeddings/` | No | No | No | Embedder protocol and factory behavior using fake or monkeypatched clients. |
| `tests/test_packaging.py` | No | No | No | Package metadata, the base import boundary, and missing-extra guidance. |
| `tests/resolution/neo4j/test_neo4j_entity_resolution.py` | Fake only | Fake only | No | Neo4j entity-resolution strategies and APOC behavior. |
| `tests/graphdb/neo4j/test_neo4j_index_manager.py` | No | No | No | Neo4j index manager behavior. |
| `tests/graphdb/neo4j/test_neo4j_store.py` | No | No | No | Neo4j store query construction using fake driver/session objects. |
| `tests/graphdb/memgraph/` | Fake only | Fake only | No | Memgraph store and index behavior using fakes. |
| `tests/resolution/memgraph/test_memgraph_entity_resolution.py` | Fake only | Fake only | No | Memgraph entity-resolution behavior using fakes. |
| `tests/pipelines/test_graph_builder.py` | Fake only | Fake only | No | Pipeline orchestration with fake LLM, fake embedder, fake graph store, and fake writer. |
| `tests/pipelines/test_description_summarizer.py` | Fake only | No | No | Description summarization retries, persistence, and task ownership using fakes. |
| `tests/pipelines/test_description_coverage.py` | Fake only | No | No | Complete evidence coverage and bounded summary requests using fakes. |
| `tests/graphdb/test_writer_characterization.py` | No | No | No | `CypherGraphWriter` MERGE/aggregation behavior. |
| `tests/graphdb/test_store_base.py` | No | No | No | Shared `BaseGraphStore` helpers and read helpers. |
| `tests/resolution/test_entity_resolution_contract.py` | No | No | No | Shared `BaseEntityResolver` normalization contract. |
| `tests/communities/` | No | Fake only | No | Shared, Neo4j, and Memgraph community behavior using fakes. |
| `tests/retrieval/` | Fake only | Fake only | No | Retrieval, ranking, and answer-generation flow using fake LLM/embedder/store. |
| `tests/llm/test_provider_compat.py` | No | No | No | Backend-neutral provider compatibility helpers. |
| `tests/llm/test_endpoint_profiles.py` | No | No | No | Offline test-owned endpoint profile behavior and validation. |
| `tests/manual/test_benchmark_latency.py` | No | No | No | Offline helper tests for CLI validation, instrumentation, corpus, and compare mode. |
| `tests/integration/test_azure_openai_env.py` | Yes | Yes | No | Real Azure OpenAI LLM and embedding endpoint checks. |
| `tests/integration/test_openrouter_env.py` | Yes | Yes | No | Real OpenRouter LLM and embedding endpoint checks. |
| `tests/integration/test_llm_extraction.py` | Yes | No | No | Real LLM entity extraction through `GraphBuilderPipeline` without a graph database. |
| `tests/integration/neo4j/test_neo4j_entity_resolution_integration.py` | Optional | Optional | Yes | Real Neo4j entity resolution; real LLM/embedder only with the AI flag. |
| `tests/integration/memgraph/test_memgraph_entity_resolution_integration.py` | Optional | Optional | Yes | The same entity-resolution scenarios against Memgraph. |
| `tests/integration/neo4j/test_neo4j_community_detection_integration.py` | No | No | Yes | Weighted Leiden community detection through GDS. |
| `tests/integration/memgraph/test_memgraph_community_detection_integration.py` | No | No | Yes | The same weighted Leiden scenario through MAGE. |
| `tests/integration/neo4j/test_neo4j_community_publication_integration.py` | No | No | Yes | Concurrent Neo4j publication, exact layout consistency, rollback, and missing-constraint failure. |
| `tests/integration/memgraph/test_memgraph_community_publication_integration.py` | No | No | Yes | The same publication scenarios against Memgraph. |
| `tests/integration/test_community_report_freshness.py` | No | Fake only | Yes | Report vector refresh, model change, generation, and revision rejection using deterministic fake vectors. No provider calls. |
| `tests/integration/test_bounded_context_queries.py` | No | No | Yes | Bounded default-query limits and chunk ranking on both backends. |
| `tests/integration/test_community_member_graph.py` | No | No | Yes | Bounded community member expansion and graph isolation on both backends. |
| `tests/integration/test_filtered_search_expansion.py` | No | No | Yes | Filtered vector and keyword search expansion using deterministic test vectors. |
| `tests/integration/test_graphbuilder_data_quality.py` | Fake only | Fake only | Yes | Entity and relationship summary preservation and embedding backlog behavior. |
| `tests/integration/test_retrieval_citations_live.py` | No | No | Yes | Batched citation resolution and read-only citation behavior on both backends. |
| `tests/integration/test_structured_source_identity.py` | No | No | Yes | Structured import source identity and citation isolation on both backends. |
| `tests/integration/test_writer_bug_regressions.py` | No | Fake only | Yes | Persistence bug-fix regressions on both backends without provider calls. |
| `tests/integration/test_writer_entity_locks.py` | No | No | Yes | Entity-lock concurrency and retry behavior on both backends. |
| `tests/integration/test_writer_invariants.py` | Fake only | Fake only | Yes | Writer identity, replacement, and rollback invariants on both backends. |
| `tests/integration/test_writer_read_performance.py` | No | No | Yes | Writer state-read equivalence and provider-free timing profiles. |
| `tests/integration/neo4j/test_neo4j_store_smoke.py` | No | No | Yes | Scoped graph-document write/read checks against Neo4j. |
| `tests/integration/test_smoke_full.py` | Yes | Yes | Yes | Synthetic corpus E2E smoke test against Neo4j and Memgraph. |
| `tests/integration/test_workflow_deterministic.py` | Fake only | Fake only | Yes | Deterministic pipeline workflow against real databases. No provider cost. |
| `tests/integration/memgraph/test_memgraph_store_smoke.py` | No | No | Yes | Scoped graph-document write/read checks against Memgraph. |
| `tests/integration/memgraph/test_memgraph_merge_atomicity_integration.py` | No | No | Yes | Memgraph entity-resolution merge atomicity and rollback behavior. |
| `tests/communities/test_summarization.py` | No | Fake only | No | Community summarization and report generation using fake LLM. |
| `tests/communities/test_context.py` | No | No | No | Community context formatting and packing. |
| `tests/communities/test_pipeline.py` | No | Fake only | No | `CommunityPipeline` orchestration with fake store and LLM. |
| `tests/communities/test_reports.py` | No | Fake only | No | Structured report rubric and output shape. |
| `tests/models/test_artifacts.py` | No | No | No | `GraphDocument`, `Citation`, and `DocumentSource` models. |
| `tests/models/test_entity_text.py` | No | No | No | Embedder model-name resolution and model fingerprinting. |
| `tests/observability/` | No | No | No | Token usage ledger, run scoping, instrumentation, and report formatting. |
| `tests/utils/test_tokens.py` | No | No | No | Token counting and `pack_items` budgeting utilities. |
| `tests/evaluation/test_schemas.py` | No | No | No | Evaluation runner schema definitions. |
| `tests/evaluation/test_runner.py` | No | No | No | Evaluation runner orchestration. |

Meaning:

- **No**: the dependency is not used.
- **Fake only**: the dependency is represented by a fake or mock.
- **Optional**: some tests run without it; extra scenarios use it when a flag is enabled.
- **Yes**: the test requires the real dependency when enabled.

---

## Scenario dependency matrix

| Scenario | Real LLM | Real embedder | Real database | Cost/network risk |
| --- | ---: | ---: | ---: | --- |
| Mandatory unit tests | No | No | No | None |
| Azure OpenAI endpoint checks | Yes | Yes | No | Provider calls |
| OpenRouter endpoint checks | Yes | Yes | No | Provider calls |
| LLM extraction integration | Yes | No | No | Provider calls |
| Store persistence smoke | No | No | Yes | Database only |
| Community detection integration | No | No | Yes | Database only |
| Community publication integration | No | No | Yes | Database only; requires GDS or MAGE |
| Report vector freshness | No | Fake | Yes | Database only; fake vectors, no provider cost |
| Entity resolution without AI flag | No | No | Yes | Database only |
| Entity resolution with AI flag | Yes | Yes | Yes | Provider calls and database writes |
| Deterministic workflow | Fake | Fake | Yes | Database only; no provider cost |
| Synthetic E2E | Yes | Yes | Yes | Full cost; synthetic corpus |

Provider endpoint tests are fixed to the provider named by the test file. Database-plus-AI tests use `LLM_PROVIDER` and `EMBEDDER_PROVIDER` after their run flags are enabled; they do not probe providers automatically.

Supported workflow selections include:

```text
LLM_PROVIDER=azure_openai       EMBEDDER_PROVIDER=azure_openai
LLM_PROVIDER=openai             EMBEDDER_PROVIDER=openai
LLM_PROVIDER=openrouter         EMBEDDER_PROVIDER=openrouter
LLM_PROVIDER=openrouter         EMBEDDER_PROVIDER=sentence-transformer
```

The selected provider variables must also be configured:

| Selection | Required variables |
| --- | --- |
| Azure OpenAI LLM | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_LLM_DEPLOYMENT_NAME` |
| Azure OpenAI embedder | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_EMBED_MODEL_DEPLOYMENT_NAME` |
| OpenAI LLM | `OPENAI_API_KEY`, `OPENAI_LLM_MODEL` |
| OpenAI embedder | `OPENAI_API_KEY`, `OPENAI_EMBED_MODEL` |
| OpenRouter LLM | `OPENROUTER_API_KEY`, `OPENROUTER_LLM_MODEL` |
| OpenRouter embedder | `OPENROUTER_API_KEY`, `OPENROUTER_EMBED_MODEL` |
| Sentence-Transformers embedder | No provider credentials; install the `[local-embeddings]` extra |

### Optional OpenAI-compatible test settings

For `LLM_PROVIDER=openai`, the test-owned factory accepts independent `LLM_MODEL`,
`LLM_BASE_URL`, and `LLM_API_KEY` overrides. Embeddings use their own
`EMBEDDING_MODEL`, `EMBEDDING_BASE_URL`, and `EMBEDDING_API_KEY` overrides.
Nonempty overrides take precedence over the legacy OpenAI settings above.

Two optional `.env` settings control LLM requests only:

| Variable | Accepted values | Forwarded request option |
| --- | --- | --- |
| `LLM_ENABLE_THINKING` | Strict lowercase `true` or `false` | `extra_body.chat_template_kwargs.enable_thinking` (boolean) |
| `LLM_REASONING_EFFORT` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` | `reasoning_effort` (string) |

Unset or empty values omit the corresponding option, preserving existing behavior.
Invalid nonempty values raise `ValueError` before LLM creation without echoing values.
The accepted effort values are the factory's validation list, not a guarantee
that every model supports all of them. These are separate controls with no
automatic mapping; enable only options your endpoint supports. Neither affects
embeddings, Azure test setup, or OpenRouter's existing reasoning setting.

| Model / desired behavior | `.env` settings |
| --- | --- |
| Non-thinking model | Leave both variables empty or unset. |
| Thinking model using server defaults | Leave both variables empty or unset; no default effort is injected. |
| Qwen-compatible endpoint with thinking disabled | Set `LLM_ENABLE_THINKING=false`; leave effort empty unless separately supported. |
| Model with supported effort control | Set `LLM_REASONING_EFFORT` to a supported level; leave the switch empty unless separately supported. |

For example, to disable thinking on a compatible Qwen endpoint:

```dotenv
LLM_PROVIDER=openai
LLM_ENABLE_THINKING=false
LLM_REASONING_EFFORT=
```

When changing models, revisit these overrides. `false` still sends a switch and
can be unsupported by a non-thinking model; `none` sends an explicit effort and
is not equivalent to leaving effort unset. Provider rejections are surfaced
without silently dropping options. Some endpoints may ignore unsupported options,
so check provider documentation and reported reasoning usage rather than relying
only on a successful HTTP response.

These environment variables belong only to the integration-test factory; the SDK
does not read them. Application code can already use the public high-level factory
explicitly, choosing supported options via `model_params`, for example:

```python
from recon_graphrag import create_llm

llm = create_llm(
    "openai",
    model_name="your-supported-model",
    model_params={"reasoning_effort": "low"},
)
```

For a compatible Qwen endpoint, use
`model_params={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}`
instead, or include both keys only if that endpoint supports both options.

---

## Recommended commands

### Mandatory local suite

```bash
pytest -m "not integration"
```

### Provider CI opt-in

```bash
RUN_PROVIDER_INTEGRATION_TESTS=1 pytest -m provider -q
```

### Database CI opt-in

```bash
RUN_DATABASE_INTEGRATION_TESTS=1 pytest -m database -q
```

### Workflow CI opt-in (deterministic, no provider cost)

```bash
RUN_WORKFLOW_INTEGRATION_TESTS=1 pytest -m workflow -q
```

### Nightly / full E2E

```bash
RUN_E2E_INTEGRATION_TESTS=1 pytest -m e2e -q
```

### Full skip-safe suite

```bash
pytest
```

This runs mandatory tests plus optional tests that skip unless enabled.

---

## Scenario recipes

### Provider only, without a database

```bash
# Azure OpenAI LLM and embedding endpoints
RUN_PROVIDER_INTEGRATION_TESTS=1 pytest tests/integration/test_azure_openai_env.py -q

# OpenRouter LLM and embedding endpoints
RUN_PROVIDER_INTEGRATION_TESTS=1 pytest tests/integration/test_openrouter_env.py -q
```

### LLM extraction without a database

```bash
# Azure OpenAI
LLM_PROVIDER=azure_openai RUN_PROVIDER_INTEGRATION_TESTS=1 pytest tests/integration/test_llm_extraction.py -v

# OpenRouter
LLM_PROVIDER=openrouter RUN_PROVIDER_INTEGRATION_TESTS=1 pytest tests/integration/test_llm_extraction.py -v
```

### Database only, without real LLM or embedding calls

```bash
# Neo4j
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/neo4j/test_neo4j_store_smoke.py -q
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/neo4j/test_neo4j_community_detection_integration.py -q
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/neo4j/test_neo4j_community_publication_integration.py -q
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/neo4j/test_neo4j_entity_resolution_integration.py -q

# Memgraph
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/memgraph/test_memgraph_store_smoke.py -q
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/memgraph/test_memgraph_community_detection_integration.py -q
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/memgraph/test_memgraph_community_publication_integration.py -q
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/memgraph/test_memgraph_entity_resolution_integration.py -q

# Both backends: report vector freshness with fake embedders
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/test_community_report_freshness.py -q
```

The publication tests require GDS or MAGE and create the managed indexes in their fixtures. The freshness tests read the existing `community-report-embeddings` index dimension and fail with an explicit prerequisite message when the index is missing. They do not create or delete indexes. They use fake model identities and fake vectors, so they never call a live provider.

### Deterministic workflow (real database, fake AI)

```bash
# Neo4j
RUN_WORKFLOW_INTEGRATION_TESTS=1 pytest tests/integration/test_workflow_deterministic.py -k neo4j -q

# Memgraph
RUN_WORKFLOW_INTEGRATION_TESTS=1 pytest tests/integration/test_workflow_deterministic.py -k memgraph -q
```

### Synthetic E2E (real everything, compact corpus)

```bash
# Neo4j
LLM_PROVIDER=azure_openai EMBEDDER_PROVIDER=azure_openai \
RUN_E2E_INTEGRATION_TESTS=1 \
pytest tests/integration/test_smoke_full.py -k 'synthetic and neo4j' -q

# Memgraph
LLM_PROVIDER=azure_openai EMBEDDER_PROVIDER=azure_openai \
RUN_E2E_INTEGRATION_TESTS=1 \
pytest tests/integration/test_smoke_full.py -k 'synthetic and memgraph' -q
```

In PowerShell, set the same values with `$env:NAME="value"` on separate lines before invoking `pytest`.

---

## Standard commands

### Mandatory suite

```bash
pytest -m "not integration"
```

### Optional suite in skip-safe mode

```bash
pytest -m integration
```

Tests will skip unless their run flags and required env vars are configured.

### Full skip-safe suite

```bash
pytest
```

This runs mandatory tests plus optional tests that skip unless enabled.

### Full suite with enabled optional tests (Bash)

```bash
RUN_PROVIDER_INTEGRATION_TESTS=1 \
RUN_DATABASE_INTEGRATION_TESTS=1 \
RUN_WORKFLOW_INTEGRATION_TESTS=1 \
RUN_E2E_INTEGRATION_TESTS=1 \
pytest
```

### Full suite with enabled optional tests (PowerShell)

```powershell
$env:RUN_PROVIDER_INTEGRATION_TESTS="1"
$env:RUN_DATABASE_INTEGRATION_TESTS="1"
$env:RUN_WORKFLOW_INTEGRATION_TESTS="1"
$env:RUN_E2E_INTEGRATION_TESTS="1"
pytest
```

Only enable optional flags for services you have configured. Provider checks may incur API cost.

---

## Manual benchmarks

Manual benchmarks are standalone scripts. Pytest does not collect them. They impose no latency thresholds.

- Read [Manual benchmarks](../tests/manual/README.md) for the benchmark index.
- Read [Latency harness](benchmarks/latency-harness.md) for live stage timing and call-count checks.
- Read [DRIFT attribution harness](../tests/manual/DRIFT_BENCHMARK.md) for fake-only DRIFT span attribution.
- Use `tests/integration/test_writer_read_performance.py` for provider-free writer read profiling.

`tests/manual/benchmark_latency.py` runs only when you set `RUN_E2E_INTEGRATION_TESTS=1`. It calls real providers and writes to a disposable graph database. `tests/manual/benchmark_drift.py` makes no provider or database calls.

---

## Provider integration tests

### Azure OpenAI

```bash
RUN_PROVIDER_INTEGRATION_TESTS=1 pytest tests/integration/test_azure_openai_env.py
```

Required environment variables:

```text
AZURE_OPENAI_ENDPOINT
AZURE_OPENAI_API_KEY
AZURE_OPENAI_LLM_DEPLOYMENT_NAME
AZURE_OPENAI_EMBED_MODEL_DEPLOYMENT_NAME
```

### OpenRouter

```bash
RUN_PROVIDER_INTEGRATION_TESTS=1 pytest tests/integration/test_openrouter_env.py
```

Required environment variables:

```text
OPENROUTER_API_KEY
OPENROUTER_LLM_MODEL
OPENROUTER_EMBED_MODEL
```

### Neo4j entity resolution

```bash
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/neo4j/test_neo4j_entity_resolution_integration.py
```

Required environment variables:

```text
NEO4J_URL
NEO4J_USERNAME
NEO4J_PASSWORD
```

### Memgraph entity resolution

```bash
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/memgraph/test_memgraph_entity_resolution_integration.py
```

Required environment variable: `MEMGRAPH_URL`. Enable `RUN_ENTITY_RESOLUTION_AI_TESTS=1` and configure the selected provider variables to include the real AI review scenario.

### Neo4j community detection

```bash
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/neo4j/test_neo4j_community_detection_integration.py
```

Required database environment variables:

```text
NEO4J_URL
NEO4J_USERNAME
NEO4J_PASSWORD
```

### Memgraph community detection

```bash
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/memgraph/test_memgraph_community_detection_integration.py
```

Required environment variable: `MEMGRAPH_URL`. The configured instance must include MAGE.

### Neo4j store smoke test

```bash
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/neo4j/test_neo4j_store_smoke.py
```

Required environment variables: `NEO4J_URL`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD`.

### Memgraph store smoke test

```bash
RUN_DATABASE_INTEGRATION_TESTS=1 pytest tests/integration/memgraph/test_memgraph_store_smoke.py
```

Required environment variable: `MEMGRAPH_URL`. Authentication and database variables are optional.

---

## Environment setup

Install development dependencies. We recommend using `uv`:

```bash
uv sync --extra dev --group dev
```

Or with `pip`:

```bash
pip install -e ".[dev]"
# `dotenv` is managed through uv's dependency group; install it manually
# when running tests or examples that load environment files:
pip install python-dotenv
```

Copy `.env.example` to `.env` and fill only the values needed for the optional tests you intend to run.

Run the test suite with `uv`:

```bash
uv run pytest -m "not integration"
```

or with `pytest` directly if you installed into an activated virtual environment.

---

## Notes

- `pytest` uses `pythonpath = ["."]` from `pyproject.toml`, so the local package imports from the repository checkout.
- Integration tests use test-owned factories (`tests/integration/factories.py`) for graph stores, LLMs, and embedders. They do not depend on `examples/`.
- Integration tests should stay behind explicit run flags.
- New external-service tests should use `@pytest.mark.integration` and skip unless explicitly enabled.
- New graph database backends should get backend-specific integration tests under `tests/integration/<backend>/`.
- Follow [Implement a custom GraphStore](09-workflows.md#implement-a-custom-graphstore) when adding a graph database backend.
