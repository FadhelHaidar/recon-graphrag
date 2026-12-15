# Latency harness

Use `tests/manual/benchmark_latency.py` to measure live stage latency and call counts.
The harness runs real LLM calls, real embedding calls, and real graph database writes.
It has no hardcoded latency thresholds. It prints timings and call counts for manual review.

## Purpose and scope

The harness measures three stages:

- **Ingest:** extraction, graph writes, entity resolution, summarization, and embeddings.
- **Communities:** Leiden detection, community report generation, and report embeddings.
- **Retrieval:** local, global, and DRIFT search runs.

The harness uses `tests/integration/_latency_metrics.py` for instance-level instrumentation.
It counts leaf database queries, LLM calls, embedder API calls, and embedded texts.
A database transaction counts each `TransactionExecutor.execute_query` call once.
High-level store method timings stay in a separate `store_method_ms` breakdown.
They do not add to `counts.db` or to stage totals.

The harness uses `tests/manual/_latency_corpus.py` for its curated benchmark corpus.
That corpus has four multi-page documents with 20 pages in total.
It is benchmark-only and does not replace `SYNTHETIC_PAGES` for smoke tests.
Synthetic scaling (`--scale`) is deferred until a later milestone.

## Prerequisites

1. Use a disposable graph database. The harness writes and deletes graph data.
2. Install development dependencies with `uv sync --extra dev --group dev`.
3. Copy `.env.example` to `.env` and set provider and backend values.
4. Set `RUN_E2E_INTEGRATION_TESTS=1` for each harness command.

> **Warning:** Live runs cause provider costs. They write to the configured database.
> Confirm provider spending limits and database selection before you run the harness.

## Basic commands

Run the default curated benchmark corpus first:

```bash
RUN_E2E_INTEGRATION_TESTS=1 uv run python tests/manual/benchmark_latency.py \
  --backend neo4j --runs 1 --warmup 0
```

Run the multi-run baseline workload and save a JSON report:

```bash
RUN_E2E_INTEGRATION_TESTS=1 uv run python tests/manual/benchmark_latency.py \
  --backend neo4j --runs 3 --json-out /tmp/latency-baseline.json
```

Run the same workflow on both backends and compare against the baseline:

```bash
RUN_E2E_INTEGRATION_TESTS=1 uv run python tests/manual/benchmark_latency.py \
  --backend all --runs 3 \
  --json-out /tmp/latency-new.json --compare /tmp/latency-baseline.json
```

Pass `--map-budget-tokens 2000` or `--community-level finest` to exercise multi-batch map calls:

```bash
RUN_E2E_INTEGRATION_TESTS=1 uv run python tests/manual/benchmark_latency.py \
  --backend neo4j --stages retrieval --modes global --map-budget-tokens 2000
```

## CLI options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--backend` | `neo4j` | Select `neo4j`, `memgraph`, or `all`. |
| `--stages` | `ingest,communities,retrieval` | Select a comma-separated stage subset. |
| `--modes` | `local,global,drift` | Select a comma-separated retrieval mode subset. |
| `--runs` | `3` | Set timed repetitions to an integer of at least 1. |
| `--warmup` | `1` | Set untimed retrieval warmup runs per mode to an integer of at least 0. |
| `--artifact` | none | Load a `GraphDocument` JSON path and skip LLM extraction. |
| `--query` | corpus default | Replace the corpus retrieval query. |
| `--concurrency` | SDK defaults | Override six concurrency settings with one value. |
| `--community-level` | SDK default | Pin global search to `coarsest`, `finest`, `all`, or an integer level. |
| `--dynamic-selection` / `--no-dynamic-selection` | unset | Set tri-state global search dynamic selection. |
| `--map-budget-tokens` | `12000` | Set `GlobalSearchRetriever.map_budget_tokens`. |
| `--include-graph-evidence` | off | Enable structured graph evidence on retrieval. |
| `--synthesize-citation-metadata` | off | Enable citation metadata lookup on retrieval. |
| `--embedding-dim` | probe result | Validate or scale vector width before index setup. |
| `--graph-name` | `latency-<backend>` | Scope all writes and reads to one graph name. |
| `--keep-graph` | off | Keep the final graph after the run for follow-up retrieval runs. |
| `--json-out` | none | Write the schema version 2 report JSON. |
| `--compare` | none | Print deltas against a baseline report and exit 0. |

`--concurrency N` sets all six concurrency parameters:

- `document_concurrency`
- `extraction_concurrency`
- `summarization_concurrency`
- `summarize_concurrency`
- `map_concurrency`
- `DriftSearchConfig.action_concurrency`

## Stage and graph behavior

- When `ingest` is selected, the harness deletes `graph_name` before each timed ingest run.
- The final ingest stays available for `communities` and `retrieval`.
- The harness deletes `graph_name` in `finally` unless `--keep-graph` is set.
- When `ingest` is omitted, the harness skips startup and teardown deletion.
- When `ingest` is omitted, the harness fails fast on zero entities.
- A retrieval-only run also fails fast on zero community reports.
- `--warmup` applies to retrieval modes only. Ingest and communities run only timed repetitions.
- `--artifact` rescopes every record to `graph_name` before ingestion.
- The community stage passes `relationship_types=None`, so any artifact schema works.
- The harness probes embedder dimension before index setup.
- The harness calls `scale_down_embeddings` when `--embedding-dim` is smaller than native width.
- The harness fails fast when `--embedding-dim` exceeds native width.
- The harness closes the store driver and provider clients in `finally`.

## Reports and compare mode

The JSON report uses `schema_version: 2`.
It records environment metadata, harness configuration, backend settings, and stage results.
Each stage result contains `total_ms` statistics and call counts.
Statistics include `median`, `min`, `max`, and `p95` in milliseconds.
Global and DRIFT results also record effective retrieval configuration.

Compare mode prints millisecond deltas, percent deltas, and call-count deltas.
It warns when configuration, concurrency, provider, or model values differ.
It warns when one report omits a backend.
Compare mode always exits 0 after it prints the result.

## Compare workflow before `c0306c9`

Create a worktree for the older commit:

```bash
git worktree add /tmp/recon-pre-perf 5673c67
```

Copy the current harness helpers into the worktree:

```bash
cp tests/manual/benchmark_latency.py /tmp/recon-pre-perf/tests/manual/
cp tests/manual/_latency_corpus.py /tmp/recon-pre-perf/tests/manual/
cp tests/integration/_latency_metrics.py /tmp/recon-pre-perf/tests/integration/
cp tests/integration/support.py /tmp/recon-pre-perf/tests/integration/
```

Run the baseline from the worktree with the same provider and database settings:

```bash
cd /tmp/recon-pre-perf
RUN_E2E_INTEGRATION_TESTS=1 uv run python tests/manual/benchmark_latency.py \
  --backend neo4j --runs 3 --json-out /tmp/latency-baseline.json
```

Return to the current checkout and run the comparison:

```bash
cd /path/to/recon-graphrag
RUN_E2E_INTEGRATION_TESTS=1 uv run python tests/manual/benchmark_latency.py \
  --backend neo4j --runs 3 \
  --json-out /tmp/latency-new.json --compare /tmp/latency-baseline.json
```

Remove the worktree when it is no longer needed:

```bash
git worktree remove /tmp/recon-pre-perf
```

The harness adapts global search arguments to both signatures:
- The current signature accepts `dynamic_community_selection`.
- The `5673c67` signature uses `community_level=None` for dynamic selection.

## Caveats

- Live provider latency and network jitter vary between runs.
- Use the same provider, model, database, artifact, and concurrency for fair comparisons.
- Compare mode warns about mismatches, but it does not reject a comparison.
- Use `--runs` greater than 1 and a `--warmup` value of at least 1 for stable retrieval results.
- Ingest and community runs use real LLM costs. A larger `--runs` value increases cost.
- At default `map_budget_tokens=12000`, coarsest global reports can fit in one map batch.
- Pass `--map-budget-tokens 2000` or `--community-level finest` to saturate `map_concurrency`.
- The Memgraph index check can reuse an existing unverifiable vector index.
- Drop indexes manually before you change the embedding dimension on a persistent database.
- `--keep-graph` leaves written data in the database.
- Offline unit tests verify harness helpers only. They do not prove live end-to-end behavior.
