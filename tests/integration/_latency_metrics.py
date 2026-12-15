"""Instance-level latency and call-count instrumentation for live runs.

The helpers in this module wrap method attributes on the provided object
instances. They do not patch classes, so ``isinstance`` checks and provider
capability flags stay intact. Every wrapper restores its original attribute in
``finally`` even when the wrapped operation raises.
"""

from __future__ import annotations

import functools
import inspect
import math
import statistics
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

COUNT_KEYS = ("db", "llm", "embed", "embed_texts")
TIMING_KEYS = ("db", "llm", "embed")

STORE_METHOD_NAMES = (
    "vector_search",
    "keyword_search",
    "fetch_entity_context",
    "vector_search_community_reports",
    "get_claims_for_entities",
    "resolve_chunk_citations",
    "fetch_community_member_graph",
    "backfill_descriptions",
    "validate_graph_build",
    "get_community_stats",
    "get_communities",
    "get_community_generations",
    "get_child_community_reports",
    "get_community_ranked_context",
    "get_community_reports_by_keys",
    "get_unembedded_chunks",
    "get_unembedded_community_reports",
    "get_unembedded_entities",
    "get_entities_needing_summary",
    "get_relationships_needing_summary",
    "get_chunk_count",
    "get_entity_count",
    "get_evidence_link_count",
    "get_relationship_count",
    "count_communities_with_reports",
    "store_community_report",
    "upsert_community_report_vectors",
    "upsert_vectors",
    "mark_community_report_failed",
    "mark_community_report_embeddings_failed",
    "persist_entity_summaries",
    "persist_relationship_summaries",
)


@dataclass
class StageMeasurement:
    """Timed and counted work collected inside one named stage scope."""

    name: str
    elapsed_ms: float = 0.0
    counts: dict[str, int] = field(default_factory=dict)
    timings_ms: dict[str, list[float]] = field(default_factory=dict)
    store_method_ms: dict[str, float] = field(default_factory=dict)
    store_method_calls: dict[str, int] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        """Return the inclusive wall duration in milliseconds."""
        return self.elapsed_ms


class RunInstrumentation:
    """Thread-safe call counters and timings for one instrumented run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counts: dict[str, int] = {key: 0 for key in COUNT_KEYS}
        self.timings_ms: dict[str, list[float]] = {key: [] for key in TIMING_KEYS}
        self.store_method_ms: dict[str, float] = {}
        self.store_method_calls: dict[str, int] = {}
        self.stages: list[StageMeasurement] = []

    def record_leaf(self, kind: str, elapsed_ms: float, *, text_count: int = 1) -> None:
        """Record one provider or database leaf call."""
        with self._lock:
            if kind == "db":
                self.counts["db"] += 1
                self.timings_ms["db"].append(elapsed_ms)
                return
            if kind == "llm":
                self.counts["llm"] += 1
                self.timings_ms["llm"].append(elapsed_ms)
                return
            if kind == "embed":
                self.counts["embed"] += 1
                self.counts["embed_texts"] += max(int(text_count), 0)
                self.timings_ms["embed"].append(elapsed_ms)
                return
            raise ValueError(f"Unknown leaf kind: {kind}")

    def record_store_method(self, name: str, elapsed_ms: float) -> None:
        """Record one high-level store method call in the separate breakdown."""
        with self._lock:
            self.store_method_ms[name] = self.store_method_ms.get(name, 0.0) + elapsed_ms
            self.store_method_calls[name] = self.store_method_calls.get(name, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of all current counters and timings."""
        with self._lock:
            return {
                "counts": dict(self.counts),
                "timings_ms": {key: list(values) for key, values in self.timings_ms.items()},
                "store_method_ms": dict(self.store_method_ms),
                "store_method_calls": dict(self.store_method_calls),
            }

    def delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        """Return the increments since a snapshot from :meth:`snapshot`."""
        after = self.snapshot()
        before_counts = before.get("counts", {})
        counts = {
            key: after["counts"][key] - int(before_counts.get(key, 0))
            for key in COUNT_KEYS
        }
        before_timings = before.get("timings_ms", {})
        timings = {
            key: after["timings_ms"][key][len(before_timings.get(key, [])) :]
            for key in TIMING_KEYS
        }
        before_methods = before.get("store_method_ms", {})
        store_methods = {
            key: value - float(before_methods.get(key, 0.0))
            for key, value in after["store_method_ms"].items()
            if value - float(before_methods.get(key, 0.0)) != 0.0
        }
        before_calls = before.get("store_method_calls", {})
        method_calls = {
            key: value - int(before_calls.get(key, 0))
            for key, value in after["store_method_calls"].items()
            if value - int(before_calls.get(key, 0)) != 0
        }
        return {
            "counts": counts,
            "timings_ms": timings,
            "store_method_ms": store_methods,
            "store_method_calls": method_calls,
        }

    @contextmanager
    def measure_stage(self, name: str):
        """Measure wall time and call deltas for one named stage scope."""
        before = self.snapshot()
        sample = StageMeasurement(name=name)
        start = time.perf_counter()
        try:
            yield sample
        finally:
            sample.elapsed_ms = (time.perf_counter() - start) * 1000.0
            delta = self.delta(before)
            sample.counts = delta["counts"]
            sample.timings_ms = delta["timings_ms"]
            sample.store_method_ms = delta["store_method_ms"]
            sample.store_method_calls = delta["store_method_calls"]
            with self._lock:
                self.stages.append(sample)


_MISSING = object()


def _is_async_callable(value: Any) -> bool:
    if inspect.iscoroutinefunction(value):
        return True
    call = getattr(value, "__call__", None)
    return inspect.iscoroutinefunction(call)


def _install(target: Any, name: str, wrapper: Any) -> tuple[Any, str, Any] | None:
    try:
        namespace = vars(target)
    except TypeError:
        namespace = None
    original = namespace.get(name, _MISSING) if namespace is not None else _MISSING
    try:
        setattr(target, name, wrapper)
    except (AttributeError, TypeError):
        return None
    return target, name, original


def _restore(patches: Sequence[tuple[Any, str, Any]]) -> None:
    for target, name, original in reversed(patches):
        try:
            if original is _MISSING:
                delattr(target, name)
            else:
                setattr(target, name, original)
        except (AttributeError, TypeError):
            continue


def _wrap_leaf(original: Any, record: Any) -> Any:
    if _is_async_callable(original):
        @functools.wraps(original)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return await original(*args, **kwargs)
            finally:
                record((time.perf_counter() - start) * 1000.0)
        return wrapped

    @functools.wraps(original)
    def wrapped_sync(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            record((time.perf_counter() - start) * 1000.0)
    return wrapped_sync


def _batch_text_count(args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
    texts = args[0] if args else kwargs.get("texts")
    try:
        return len(texts)
    except TypeError:
        return 0


def _wrap_store_method(original: Any, name: str, metrics: RunInstrumentation) -> Any:
    if _is_async_callable(original):
        @functools.wraps(original)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return await original(*args, **kwargs)
            finally:
                metrics.record_store_method(name, (time.perf_counter() - start) * 1000.0)
        return wrapped

    @functools.wraps(original)
    def wrapped_sync(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            metrics.record_store_method(name, (time.perf_counter() - start) * 1000.0)
    return wrapped_sync


@contextmanager
def instrument_run(store: Any, llm: Any, embedder: Any):
    """Instrument store, LLM, and embedder instances for one run.

    Yield a :class:`RunInstrumentation`. The context restores every wrapped
    attribute on exit, including when an exception occurs.
    """
    metrics = RunInstrumentation()
    patches: list[tuple[Any, str, Any]] = []
    try:
        if store is not None:
            execute_query = getattr(store, "execute_query", None)
            if callable(execute_query):
                record_db = lambda elapsed, _m=metrics: _m.record_leaf("db", elapsed)
                patch = _install(store, "execute_query", _wrap_leaf(execute_query, record_db))
                if patch is not None:
                    patches.append(patch)

            transaction = getattr(store, "_transaction", None)
            if callable(transaction):
                @contextmanager
                def wrapped_transaction(*args: Any, **kwargs: Any):
                    with transaction(*args, **kwargs) as executor:
                        executor_patches: list[tuple[Any, str, Any]] = []
                        executor_query = getattr(executor, "execute_query", None)
                        if callable(executor_query):
                            record_db = lambda elapsed, _m=metrics: _m.record_leaf("db", elapsed)
                            patch = _install(
                                executor,
                                "execute_query",
                                _wrap_leaf(executor_query, record_db),
                            )
                            if patch is not None:
                                executor_patches.append(patch)
                        try:
                            yield executor
                        finally:
                            _restore(executor_patches)

                patch = _install(store, "_transaction", wrapped_transaction)
                if patch is not None:
                    patches.append(patch)

            for name in STORE_METHOD_NAMES:
                method = getattr(store, name, None)
                if not callable(method):
                    continue
                patch = _install(store, name, _wrap_store_method(method, name, metrics))
                if patch is not None:
                    patches.append(patch)

        if llm is not None:
            for name in ("ainvoke", "invoke"):
                method = getattr(llm, name, None)
                if not callable(method):
                    continue
                record_llm = lambda elapsed, _m=metrics: _m.record_leaf("llm", elapsed)
                patch = _install(llm, name, _wrap_leaf(method, record_llm))
                if patch is not None:
                    patches.append(patch)

        if embedder is not None:
            for name in ("async_embed_query", "embed_query"):
                method = getattr(embedder, name, None)
                if not callable(method):
                    continue
                record_embed = lambda elapsed, _m=metrics: _m.record_leaf(
                    "embed", elapsed, text_count=1
                )
                patch = _install(embedder, name, _wrap_leaf(method, record_embed))
                if patch is not None:
                    patches.append(patch)

            batch_method = getattr(embedder, "_async_embed_batch", None)
            if callable(batch_method):

                def record_batch(elapsed: float, count: int, _m: RunInstrumentation = metrics) -> None:
                    _m.record_leaf("embed", elapsed, text_count=count)

                if _is_async_callable(batch_method):
                    @functools.wraps(batch_method)
                    async def wrapped_batch(*args: Any, **kwargs: Any) -> Any:
                        count = _batch_text_count(args, kwargs)
                        start = time.perf_counter()
                        try:
                            return await batch_method(*args, **kwargs)
                        finally:
                            record_batch((time.perf_counter() - start) * 1000.0, count)
                    wrapped = wrapped_batch
                else:
                    @functools.wraps(batch_method)
                    def wrapped_batch_sync(*args: Any, **kwargs: Any) -> Any:
                        count = _batch_text_count(args, kwargs)
                        start = time.perf_counter()
                        try:
                            return batch_method(*args, **kwargs)
                        finally:
                            record_batch((time.perf_counter() - start) * 1000.0, count)
                    wrapped = wrapped_batch_sync
                patch = _install(embedder, "_async_embed_batch", wrapped)
                if patch is not None:
                    patches.append(patch)

        yield metrics
    finally:
        _restore(patches)


def summarize_timings(samples: Sequence[float]) -> dict[str, float]:
    """Return median, min, max, and p95 for millisecond samples.

    Use the nearest-rank percentile for ``p95``. Return zeros for no samples.
    """
    values = [float(sample) for sample in samples]
    if not values:
        return {"median": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0}
    ordered = sorted(values)
    p95_index = max(math.ceil(0.95 * len(ordered)) - 1, 0)
    return {
        "median": float(statistics.median(ordered)),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
        "p95": float(ordered[p95_index]),
    }


def format_stage_table(
    rows: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    title: str | None = None,
) -> str:
    """Render stage durations in seconds and call counts as a plain-text table.

    Accept either a sequence of row mappings or a mapping of stage names to
    row mappings. A row can supply millisecond ``total_ms`` (number or stats
    mapping), ``elapsed_ms``, or ``ms`` plus a ``counts`` mapping.
    """
    if isinstance(rows, Mapping):
        prepared: list[dict[str, Any]] = []
        for name, value in rows.items():
            row = dict(value)
            row.setdefault("name", name)
            prepared.append(row)
    else:
        prepared = [dict(row) for row in rows]

    headers = ("Stage", "Total s", "DB", "LLM", "Embed", "Embed texts")
    body: list[list[str]] = []
    for row in prepared:
        total = row.get("total_ms", row.get("elapsed_ms", row.get("ms", 0.0)))
        if isinstance(total, Mapping):
            total = total.get("median", 0.0)
        counts = row.get("counts") or {}
        body.append([
            str(row.get("name", row.get("stage", ""))),
            f"{float(total) / 1000.0:.2f}",
            str(int(counts.get("db", 0))),
            str(int(counts.get("llm", 0))),
            str(int(counts.get("embed", 0))),
            str(int(counts.get("embed_texts", 0))),
        ])

    widths = [
        max([len(headers[index])] + [len(line[index]) for line in body])
        for index in range(len(headers))
    ]
    header_line = "  ".join(text.ljust(widths[index]) for index, text in enumerate(headers))
    separator = "  ".join("-" * width for width in widths)
    lines = [header_line, separator]
    for line in body:
        lines.append("  ".join(text.ljust(widths[index]) for index, text in enumerate(line)))
    table = "\n".join(lines)
    return f"{title}\n{table}" if title else table


__all__ = [
    "COUNT_KEYS",
    "RunInstrumentation",
    "STORE_METHOD_NAMES",
    "StageMeasurement",
    "TIMING_KEYS",
    "format_stage_table",
    "instrument_run",
    "summarize_timings",
]
