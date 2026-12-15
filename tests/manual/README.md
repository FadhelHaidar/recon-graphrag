# Manual benchmarks

Manual benchmarks are standalone tools. Pytest does not collect these scripts. They impose no latency thresholds. Review printed output and reports manually.

## Live latency harness

Use `benchmark_latency.py` to measure live stage latency and call counts. Set `RUN_E2E_INTEGRATION_TESTS=1` before you run it. Read the [latency harness guide](../../docs/benchmarks/latency-harness.md) for prerequisites, flags, and the compare workflow.

Pure helper tests live in `test_benchmark_latency.py`. Run this command from the repository root:

```bash
uv run pytest tests/manual/test_benchmark_latency.py -m "not integration"
```

These tests use no database and no provider.

## DRIFT attribution harness

Use `benchmark_drift.py` to inspect fake-only DRIFT timing spans and call attribution. It makes no provider calls and uses no database. Read [DRIFT_BENCHMARK.md](./DRIFT_BENCHMARK.md) for methodology and output fields.

## Related writer profiling

Use `../integration/test_writer_read_performance.py` to profile writer state reads on live databases. It is provider-free and runs behind `RUN_DATABASE_INTEGRATION_TESTS=1`. It reports timings without enforcing thresholds.
