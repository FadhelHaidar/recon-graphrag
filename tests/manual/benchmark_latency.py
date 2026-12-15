"""Opt-in live latency harness for Recon-GraphRAG stages.

Run this file as a script after you configure a disposable graph database and
real LLM/embedder providers. This module is not a pytest test module; it has no
``test_`` prefix and it runs only when ``RUN_E2E_INTEGRATION_TESTS=1``.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from recon_graphrag import (  # noqa: E402
    CommunityPipeline,
    CypherGraphWriter,
    EntityEmbedder,
    GraphBuilderPipeline,
    create_entity_resolver,
    load_graph_document_json,
)
from recon_graphrag.embeddings import scale_down_embeddings  # noqa: E402
from recon_graphrag.retrieval.drift_types import DriftSearchConfig  # noqa: E402
from recon_graphrag.retrieval.search_drift import DriftSearchRetriever  # noqa: E402
from recon_graphrag.retrieval.search_global import GlobalSearchRetriever  # noqa: E402
from recon_graphrag.retrieval.search_local import LocalSearchRetriever  # noqa: E402
from tests.integration._latency_metrics import (  # noqa: E402
    format_stage_table,
    instrument_run,
    summarize_timings,
)
from tests.integration.factories import (  # noqa: E402
    get_embedder,
    get_llm,
    get_memgraph_store,
    get_neo4j_store,
)
from tests.integration.support import (  # noqa: E402
    cleanup_graph,
    ensure_indexes,
    single_count,
    validate_live_env,
)
from tests.integration.synthetic_e2e_support import SYNTHETIC_SCHEMA  # noqa: E402
from tests.manual._latency_corpus import (  # noqa: E402
    build_latency_corpus,
    default_queries_for_corpus,
    rescope_graph_document,
)

REPORT_SCHEMA_VERSION = 2
RUN_FLAG = "RUN_E2E_INTEGRATION_TESTS"
VALID_BACKENDS = ("neo4j", "memgraph", "all")
VALID_STAGES = ("ingest", "communities", "retrieval")
VALID_MODES = ("local", "global", "drift")
COMMUNITY_LEVEL_TOKENS = ("coarsest", "finest", "all")
CONCURRENCY_KEYS = (
    "document_concurrency",
    "extraction_concurrency",
    "summarization_concurrency",
    "summarize_concurrency",
    "map_concurrency",
    "action_concurrency",
)


def _parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for the latency harness."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backend", default="neo4j", help="neo4j, memgraph, or all")
    parser.add_argument(
        "--stages",
        type=_parse_csv,
        default=list(VALID_STAGES),
        help="Comma-separated stage subset.",
    )
    parser.add_argument(
        "--modes",
        type=_parse_csv,
        default=list(VALID_MODES),
        help="Comma-separated retrieval mode subset.",
    )
    parser.add_argument("--runs", type=int, default=3, help="Timed repetitions (>= 1).")
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Untimed retrieval warmup runs per mode (>= 0).",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=None,
        help="Load a GraphDocument JSON path and skip LLM extraction.",
    )
    parser.add_argument("--query", default=None, help="Custom retrieval query string.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override all six pipeline and retrieval concurrency settings.",
    )
    parser.add_argument(
        "--community-level",
        default=None,
        help="Pin global search level: coarsest, finest, all, or an integer level.",
    )
    parser.add_argument(
        "--dynamic-selection",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Tri-state global search dynamic selection override.",
    )
    parser.add_argument(
        "--map-budget-tokens",
        type=int,
        default=12000,
        help="Override GlobalSearchRetriever.map_budget_tokens.",
    )
    parser.add_argument(
        "--include-graph-evidence",
        action="store_true",
        default=False,
        help="Enable structured graph evidence on retrieval.",
    )
    parser.add_argument(
        "--synthesize-citation-metadata",
        action="store_true",
        default=False,
        help="Enable citation metadata lookup on retrieval.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=None,
        help="Validate or scale vectors to this width before index setup.",
    )
    parser.add_argument(
        "--graph-name",
        default=None,
        help="Scoped graph_name for all writes and reads; defaults to latency-<backend>.",
    )
    parser.add_argument(
        "--keep-graph",
        action="store_true",
        default=False,
        help="Skip post-run graph deletion for follow-up retrieval runs.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Save the structured report JSON to this path.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Print a delta table against a baseline JSON and exit 0.",
    )
    return parser


def parse_community_level(selector: str | int | None) -> int | str | None:
    """Validate and normalize a community level selector."""
    if selector is None:
        return None
    if isinstance(selector, bool):
        raise ValueError("community level must be coarsest, finest, all, or a non-negative integer")
    if isinstance(selector, int):
        if selector < 0:
            raise ValueError("community level must be >= 0")
        return selector
    text = str(selector).strip().lower()
    if not text:
        raise ValueError("community level must be coarsest, finest, all, or a non-negative integer")
    if text in COMMUNITY_LEVEL_TOKENS:
        return text
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(f"Unknown community level: {selector!r}") from error
    if value < 0:
        raise ValueError("community level must be >= 0")
    return value


def validate_cli_args(args: argparse.Namespace) -> None:
    """Reject invalid CLI selections with a clear ``ValueError``."""
    if args.backend not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend: {args.backend!r}")
    if not args.stages:
        raise ValueError("Select at least one stage.")
    for stage in args.stages:
        if stage not in VALID_STAGES:
            raise ValueError(f"Unknown stage: {stage!r}")
    if not args.modes:
        raise ValueError("Select at least one retrieval mode.")
    for mode in args.modes:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode: {mode!r}")
    if isinstance(args.runs, bool) or not isinstance(args.runs, int) or args.runs < 1:
        raise ValueError("runs must be >= 1")
    if isinstance(args.warmup, bool) or not isinstance(args.warmup, int) or args.warmup < 0:
        raise ValueError("warmup must be >= 0")
    if args.concurrency is not None:
        if (
            isinstance(args.concurrency, bool)
            or not isinstance(args.concurrency, int)
            or args.concurrency < 1
        ):
            raise ValueError("concurrency must be >= 1")
    parse_community_level(args.community_level)
    if args.map_budget_tokens is not None:
        if (
            isinstance(args.map_budget_tokens, bool)
            or not isinstance(args.map_budget_tokens, int)
            or args.map_budget_tokens < 1
        ):
            raise ValueError("map_budget_tokens must be >= 1")
    if args.embedding_dim is not None:
        if (
            isinstance(args.embedding_dim, bool)
            or not isinstance(args.embedding_dim, int)
            or args.embedding_dim < 1
        ):
            raise ValueError("embedding_dim must be >= 1")


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments."""
    args = build_parser().parse_args(argv)
    args.stages = list(dict.fromkeys(args.stages))
    args.modes = list(dict.fromkeys(args.modes))
    validate_cli_args(args)
    return args


def concurrency_parameters(concurrency: int | None) -> dict[str, int]:
    """Return only the six concurrency overrides when the CLI sets one."""
    if concurrency is None:
        return {}
    return {key: concurrency for key in CONCURRENCY_KEYS}


def _signature_default(callable_object: Any, name: str, fallback: Any) -> Any:
    try:
        parameters = inspect.signature(callable_object).parameters
    except (TypeError, ValueError):
        return fallback
    parameter = parameters.get(name)
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return fallback
    return parameter.default


def resolved_concurrency(concurrency: int | None) -> dict[str, int]:
    """Return actual effective concurrency values for the selected SDK."""
    if concurrency is not None:
        return {
            "documents": concurrency,
            "extraction": concurrency,
            "summarization": concurrency,
            "community_reports": concurrency,
            "global_map": concurrency,
            "drift_actions": concurrency,
        }
    drift_default = getattr(DriftSearchConfig(), "action_concurrency", 16)
    values = {
        "documents": _signature_default(
            GraphBuilderPipeline.build_from_documents, "document_concurrency", 1
        ),
        "extraction": _signature_default(
            GraphBuilderPipeline.build_from_documents, "extraction_concurrency", 5
        ),
        "summarization": _signature_default(
            GraphBuilderPipeline.__init__, "summarization_concurrency", 5
        ),
        "community_reports": _signature_default(
            CommunityPipeline.__init__, "summarize_concurrency", 10
        ),
        "global_map": _signature_default(
            GlobalSearchRetriever.__init__, "map_concurrency", 16
        ),
        "drift_actions": drift_default,
    }
    return {key: int(value) for key, value in values.items()}


def resolve_global_search_call(
    search_callable: Any,
    *,
    community_level: str | int | None = None,
    dynamic_selection: bool | None = None,
    include_graph_evidence: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map global-search options to the current or pre-``c0306c9`` signature.

    Return keyword arguments for ``search`` and the effective resolved config.
    """
    selector = parse_community_level(community_level)
    parameters = inspect.signature(search_callable).parameters
    supports_dynamic = "dynamic_community_selection" in parameters
    kwargs: dict[str, Any] = {}
    if "include_graph_evidence" in parameters:
        kwargs["include_graph_evidence"] = bool(include_graph_evidence)

    if supports_dynamic:
        default_dynamic = bool(
            _signature_default(search_callable, "dynamic_community_selection", False)
        )
        default_level = _signature_default(search_callable, "community_level", "coarsest")
        if dynamic_selection is True:
            kwargs["dynamic_community_selection"] = True
            effective_dynamic = True
            effective_level: str | int | None = None
        elif dynamic_selection is False:
            kwargs["dynamic_community_selection"] = False
            effective_level = selector if selector is not None else default_level
            if effective_level is None:
                effective_level = "coarsest"
            if selector is not None:
                kwargs["community_level"] = selector
            effective_dynamic = False
        else:
            effective_dynamic = default_dynamic
            if selector is not None:
                kwargs["community_level"] = selector
                effective_level = selector
            else:
                effective_level = None if effective_dynamic else default_level
    else:
        default_level = _signature_default(search_callable, "community_level", None)
        legacy_default_dynamic = default_level is None
        if dynamic_selection is True:
            kwargs["community_level"] = None
            effective_dynamic = True
            effective_level = None
        elif dynamic_selection is False:
            effective_level = selector if selector is not None else "coarsest"
            kwargs["community_level"] = effective_level
            effective_dynamic = False
        else:
            if selector is not None:
                kwargs["community_level"] = selector
                effective_level = selector
                effective_dynamic = False
            else:
                kwargs["community_level"] = None
                effective_dynamic = legacy_default_dynamic
                effective_level = None

    resolved = {
        "community_level": effective_level,
        "dynamic_community_selection": bool(effective_dynamic),
    }
    return kwargs, resolved


def build_resolved_config(
    args: argparse.Namespace,
    *,
    global_retriever: Any = None,
    drift_config: DriftSearchConfig | None = None,
) -> dict[str, Any]:
    """Return effective global and DRIFT retrieval configuration."""
    selector = parse_community_level(getattr(args, "community_level", None))
    dynamic = getattr(args, "dynamic_selection", None)
    _, resolved = resolve_global_search_call(
        GlobalSearchRetriever.search,
        community_level=selector,
        dynamic_selection=dynamic,
        include_graph_evidence=bool(getattr(args, "include_graph_evidence", False)),
    )
    requested_map_budget = getattr(args, "map_budget_tokens", None)
    if requested_map_budget is None:
        requested_map_budget = _signature_default(
            GlobalSearchRetriever.__init__, "map_budget_tokens", 12000
        )
    if global_retriever is not None:
        map_budget_tokens = getattr(
            global_retriever, "map_budget_tokens", requested_map_budget
        )
        max_map_tokens = getattr(global_retriever, "max_map_tokens", None)
    else:
        map_budget_tokens = requested_map_budget
        max_map_tokens = _signature_default(
            GlobalSearchRetriever.__init__, "max_map_tokens", None
        )
    if drift_config is not None:
        primer_top_k = getattr(drift_config, "primer_top_k", 3)
    else:
        primer_top_k = getattr(DriftSearchConfig(), "primer_top_k", 3)
    return {
        "community_level": resolved["community_level"],
        "dynamic_community_selection": resolved["dynamic_community_selection"],
        "map_budget_tokens": int(map_budget_tokens),
        "max_map_tokens": max_map_tokens,
        "primer_top_k": int(primer_top_k),
    }


def _descendant_model_name(value: Any) -> str | None:
    seen: set[int] = set()
    current = value
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attribute in ("model_name", "model"):
            candidate = getattr(current, attribute, None)
            if isinstance(candidate, str) and candidate:
                return candidate
        inner = getattr(current, "_inner", None)
        if inner is None:
            inner = getattr(current, "_embedder", None)
        if inner is None or inner is current:
            break
        current = inner
    return None


def _sdk_version() -> str:
    try:
        from recon_graphrag import __version__
    except Exception:  # pragma: no cover - defensive fallback
        return "unknown"
    return str(__version__)


def _git_sha() -> str:
    try:
        from recon_graphrag._version import get_git_sha
    except Exception:  # pragma: no cover - defensive fallback
        return "unknown"
    sha = get_git_sha("unknown")
    return sha[:7] if sha and sha != "unknown" else sha


def build_environment(
    llm_provider: str,
    embedder_provider: str,
    llm: Any,
    embedder: Any,
) -> dict[str, Any]:
    """Return environment metadata without secret values."""
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "sdk": _sdk_version(),
        "git_sha": _git_sha(),
        "llm_provider": llm_provider,
        "llm_model": _descendant_model_name(llm),
        "embedder_provider": embedder_provider,
        "embedder_model": _descendant_model_name(embedder),
    }


def build_report(
    *,
    environment: Mapping[str, Any],
    config: Mapping[str, Any],
    backends: Mapping[str, Any],
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build a ``schema_version: 2`` report dictionary."""
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "created_utc": created_utc
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": dict(environment),
        "config": dict(config),
        "backends": dict(backends),
    }


def write_report_json(report: Mapping[str, Any], path: Path | str) -> None:
    """Write a structured report as JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def load_report(path: Path | str) -> dict[str, Any]:
    """Read a report JSON file and validate its schema version."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported report schema_version: {payload.get('schema_version')!r}"
        )
    return payload


def _stage_entries(backend_report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    entries: dict[str, Mapping[str, Any]] = {}
    stages = backend_report.get("stages", {})
    if not isinstance(stages, Mapping):
        return entries
    for name in ("ingest", "communities"):
        value = stages.get(name)
        if isinstance(value, Mapping):
            entries[name] = value
    retrieval = stages.get("retrieval")
    if isinstance(retrieval, Mapping):
        for mode, value in retrieval.items():
            if isinstance(value, Mapping) and ("total_ms" in value or "counts" in value):
                entries[f"retrieval.{mode}"] = value
    return entries


def _median_ms(entry: Mapping[str, Any]) -> float:
    total = entry.get("total_ms", 0.0)
    if isinstance(total, Mapping):
        return float(total.get("median", 0.0))
    return float(total)


def compare_reports(
    baseline: Mapping[str, Any],
    new: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two schema v2 reports and flag configuration mismatches."""
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []

    base_config = baseline.get("config", {}) or {}
    new_config = new.get("config", {}) or {}
    for key in ("artifact", "embedding_dim"):
        base_value = base_config.get(key)
        new_value = new_config.get(key)
        if base_value != new_value:
            warnings.append(
                f"config mismatch for {key}: baseline={base_value!r}, new={new_value!r}"
            )

    base_env = baseline.get("environment", {}) or {}
    new_env = new.get("environment", {}) or {}
    for key in ("llm_provider", "llm_model", "embedder_provider", "embedder_model"):
        base_value = base_env.get(key)
        new_value = new_env.get(key)
        if base_value != new_value:
            warnings.append(
                f"environment mismatch for {key}: baseline={base_value!r}, new={new_value!r}"
            )

    base_backends = baseline.get("backends", {}) or {}
    new_backends = new.get("backends", {}) or {}
    for backend in sorted(set(base_backends) | set(new_backends)):
        if backend not in base_backends:
            warnings.append(f"backend missing in baseline: {backend}")
            continue
        if backend not in new_backends:
            warnings.append(f"backend missing in new: {backend}")
            continue
        base_backend = base_backends[backend] or {}
        new_backend = new_backends[backend] or {}
        for key in ("resolved_concurrency", "resolved_config"):
            base_value = base_backend.get(key)
            new_value = new_backend.get(key)
            if base_value != new_value:
                warnings.append(
                    f"{backend} {key} mismatch: baseline={base_value!r}, new={new_value!r}"
                )

        base_entries = _stage_entries(base_backend)
        new_entries = _stage_entries(new_backend)
        for stage_key in sorted(set(base_entries) | set(new_entries)):
            if stage_key not in base_entries:
                warnings.append(f"{backend} stage {stage_key} missing in baseline")
                continue
            if stage_key not in new_entries:
                warnings.append(f"{backend} stage {stage_key} missing in new")
                continue
            base_ms = _median_ms(base_entries[stage_key])
            new_ms = _median_ms(new_entries[stage_key])
            delta_ms = new_ms - base_ms
            delta_pct = (delta_ms / base_ms * 100.0) if base_ms else None
            base_counts = base_entries[stage_key].get("counts", {}) or {}
            new_counts = new_entries[stage_key].get("counts", {}) or {}
            count_deltas = {
                key: int(new_counts.get(key, 0)) - int(base_counts.get(key, 0))
                for key in ("db", "llm", "embed", "embed_texts")
            }
            rows.append({
                "backend": backend,
                "stage": stage_key,
                "baseline_ms": base_ms,
                "new_ms": new_ms,
                "delta_ms": delta_ms,
                "delta_pct": delta_pct,
                "baseline_counts": {
                    key: int(base_counts.get(key, 0))
                    for key in ("db", "llm", "embed", "embed_texts")
                },
                "new_counts": {
                    key: int(new_counts.get(key, 0))
                    for key in ("db", "llm", "embed", "embed_texts")
                },
                "count_deltas": count_deltas,
            })

    return {"rows": rows, "warnings": warnings}


def format_compare_table(comparison: Mapping[str, Any]) -> str:
    """Format a compare result as a plain-text delta table in seconds."""
    headers = (
        "Backend",
        "Stage",
        "Base s",
        "New s",
        "Delta s",
        "Delta %",
        "DB",
        "LLM",
        "Embed",
        "Texts",
    )
    body: list[list[str]] = []
    for row in comparison.get("rows", []):
        delta_pct = row.get("delta_pct")
        pct_text = "n/a" if delta_pct is None else f"{delta_pct:+.2f}%"
        deltas = row.get("count_deltas", {})
        body.append([
            str(row.get("backend", "")),
            str(row.get("stage", "")),
            f"{float(row.get('baseline_ms', 0.0)) / 1000.0:.2f}",
            f"{float(row.get('new_ms', 0.0)) / 1000.0:.2f}",
            f"{float(row.get('delta_ms', 0.0)) / 1000.0:+.2f}",
            pct_text,
            f"{int(deltas.get('db', 0)):+d}",
            f"{int(deltas.get('llm', 0)):+d}",
            f"{int(deltas.get('embed', 0)):+d}",
            f"{int(deltas.get('embed_texts', 0)):+d}",
        ])
    widths = [
        max([len(headers[index])] + [len(line[index]) for line in body])
        for index in range(len(headers))
    ]
    lines = [
        "  ".join(text.ljust(widths[index]) for index, text in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    for line in body:
        lines.append("  ".join(text.ljust(widths[index]) for index, text in enumerate(line)))
    for warning in comparison.get("warnings", []):
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


def _expand_backends(backend: str) -> list[str]:
    return ["neo4j", "memgraph"] if backend == "all" else [backend]


def _create_store(backend: str) -> Any:
    if backend == "neo4j":
        return get_neo4j_store()
    if backend == "memgraph":
        return get_memgraph_store()
    raise ValueError(f"Unknown backend: {backend!r}")


def _count_entities(store: Any, graph_name: str) -> int:
    return single_count(
        store,
        "MATCH (e:__Entity__ {graph_name: $graph_name}) RETURN count(e) AS count",
        graph_name,
    )


def _count_community_reports(store: Any, graph_name: str) -> int:
    return single_count(
        store,
        "MATCH (c:Community {graph_name: $graph_name}) "
        "WHERE coalesce(c.report_text, '') <> '' RETURN count(c) AS count",
        graph_name,
    )


def count_corpus(store: Any, graph_name: str) -> dict[str, int]:
    """Return stored node and relationship counts for one scoped graph."""
    return {
        "documents": single_count(
            store,
            "MATCH (d:Document {graph_name: $graph_name}) RETURN count(d) AS count",
            graph_name,
        ),
        "chunks": single_count(
            store,
            "MATCH (c:Chunk {graph_name: $graph_name}) RETURN count(c) AS count",
            graph_name,
        ),
        "entities": _count_entities(store, graph_name),
        "relationships": single_count(
            store,
            "MATCH (a:__Entity__ {graph_name: $graph_name})-[r]->"
            "(b:__Entity__ {graph_name: $graph_name}) "
            "WHERE r.graph_name IS NULL OR r.graph_name = $graph_name "
            "RETURN count(r) AS count",
            graph_name,
        ),
        "evidence_links": single_count(
            store,
            "MATCH (c:Chunk {graph_name: $graph_name})-[r:FROM_CHUNK]->"
            "(e:__Entity__ {graph_name: $graph_name}) "
            "WHERE r.graph_name IS NULL OR r.graph_name = $graph_name "
            "RETURN count(r) AS count",
            graph_name,
        ),
    }


def format_cost_warning(
    document_count: int,
    page_count: int,
    args: argparse.Namespace,
    llm_provider: str,
    embedder_provider: str,
) -> str:
    """Return a provider-cost warning for the pending live run."""
    return (
        "Cost warning: this harness calls real LLM and embedder providers. "
        f"Documents: {document_count}. Pages: {page_count}. Timed runs: {args.runs}. "
        f"Stages: {', '.join(args.stages)}. Modes: {', '.join(args.modes)}. "
        f"LLM provider: {llm_provider}. Embedder provider: {embedder_provider}. "
        "Use a disposable graph database and confirm provider spending limits before you continue."
    )


async def _probe_and_scale_embedder(
    embedder: Any,
    requested_dim: int | None,
) -> tuple[Any, int]:
    probe = await embedder.async_embed_query("dimension probe")
    native_dim = len(probe)
    if requested_dim is None:
        return embedder, native_dim
    if requested_dim > native_dim:
        raise ValueError(
            f"--embedding-dim {requested_dim} exceeds embedder native dimension {native_dim}"
        )
    if requested_dim < native_dim:
        inner = getattr(embedder, "_embedder", embedder)
        try:
            if getattr(inner, "_recon_native_dim", None) is None:
                setattr(inner, "_recon_native_dim", native_dim)
        except Exception:
            pass
        embedder = scale_down_embeddings(embedder, requested_dim)
        verify = await embedder.async_embed_query("dimension probe")
        if len(verify) != requested_dim:
            raise ValueError(
                f"Scaled embedder produced dimension {len(verify)}, expected {requested_dim}"
            )
    return embedder, requested_dim


async def close_resource(resource: Any) -> None:
    """Close an SDK resource when it provides ``aclose``."""
    if resource is None:
        return
    close = getattr(resource, "aclose", None)
    if not callable(close):
        return
    result = close()
    if inspect.isawaitable(result):
        await result


def _concurrency_kwargs(args: argparse.Namespace) -> dict[str, int]:
    return concurrency_parameters(getattr(args, "concurrency", None))


async def _ingest_generated(
    store: Any,
    llm: Any,
    embedder: Any,
    graph_name: str,
    corpus: list[dict[str, Any]],
    overrides: Mapping[str, int],
) -> list[dict[str, Any]]:
    builder_kwargs: dict[str, Any] = {
        "graph_store": store,
        "llm": llm,
        "embedder": embedder,
        "graph_name": graph_name,
        "entity_resolution_strategy": "normalized",
        "allow_ai_auto_merge": False,
        "embed_chunks": True,
    }
    if "summarization_concurrency" in overrides:
        builder_kwargs["summarization_concurrency"] = overrides["summarization_concurrency"]
    builder = GraphBuilderPipeline(**builder_kwargs)
    build_kwargs: dict[str, Any] = {"schema": SYNTHETIC_SCHEMA}
    if "document_concurrency" in overrides:
        build_kwargs["document_concurrency"] = overrides["document_concurrency"]
    if "extraction_concurrency" in overrides:
        build_kwargs["extraction_concurrency"] = overrides["extraction_concurrency"]
    return await builder.build_from_documents(corpus, **build_kwargs)


async def _ingest_artifact_once(
    store: Any,
    embedder: Any,
    graph_document: Any,
    graph_name: str,
) -> dict[str, Any]:
    write_stats = CypherGraphWriter(store).write_graph_document(graph_document)
    store.backfill_descriptions(graph_name)
    resolution = await create_entity_resolver(store).resolve(
        strategy="normalized",
        graph_name=graph_name,
    )
    await EntityEmbedder(store, embedder, graph_name=graph_name).embed_entities()
    validation = store.validate_graph_build(graph_name)
    return {
        "write_stats": write_stats,
        "resolution": resolution,
        "validation": validation,
    }


def _print_backend_summary(
    backend: str,
    graph_name: str,
    corpus_counts: Mapping[str, int],
    concurrency_config: Mapping[str, int],
    resolved_config: Mapping[str, Any],
    stage_rows: list[dict[str, Any]],
) -> None:
    print(f"\n=== BACKEND: {backend} ({graph_name}) ===")
    print(f"Corpus: {json.dumps(dict(corpus_counts), sort_keys=True)}")
    print(f"Resolved concurrency: {json.dumps(dict(concurrency_config), sort_keys=True)}")
    print(f"Resolved config: {json.dumps(dict(resolved_config), sort_keys=True)}")
    print(format_stage_table(stage_rows, title=f"Stage latency summary ({backend})"))


async def run_backend(
    backend: str,
    store: Any,
    llm: Any,
    embedder: Any,
    *,
    graph_name: str,
    effective_dim: int,
    args: argparse.Namespace,
    queries: Mapping[str, str],
    artifact_document: Any = None,
) -> dict[str, Any]:
    """Run all selected stages for one backend and return its report."""
    overrides = _concurrency_kwargs(args)
    stages = list(args.stages)
    modes = list(args.modes)
    stage_report: dict[str, Any] = {}
    resolved_config = build_resolved_config(args)
    corpus_counts: dict[str, int] = {}

    should_cleanup = "ingest" in stages and not bool(getattr(args, "keep_graph", False))
    try:
        ensure_indexes(store, effective_dim)

        if "ingest" not in stages:
            if _count_entities(store, graph_name) == 0:
                raise RuntimeError(
                    f"Graph {graph_name!r} has zero entities; run the ingest stage first."
                )
            if "retrieval" in stages and "communities" not in stages:
                if _count_community_reports(store, graph_name) == 0:
                    raise RuntimeError(
                        f"Graph {graph_name!r} has zero community reports for retrieval-only mode."
                    )

        with instrument_run(store, llm, embedder) as metrics:
            if "ingest" in stages:
                ingest_samples: list[float] = []
                ingest_counts: dict[str, int] = {}
                for _ in range(args.runs):
                    cleanup_graph(store, graph_name)
                    with metrics.measure_stage("ingest") as sample:
                        if artifact_document is not None:
                            scoped_document = rescope_graph_document(artifact_document, graph_name)
                            await _ingest_artifact_once(
                                store, embedder, scoped_document, graph_name
                            )
                        else:
                            corpus = build_latency_corpus()
                            await _ingest_generated(
                                store, llm, embedder, graph_name, corpus, overrides
                            )
                    ingest_samples.append(sample.elapsed_ms)
                    ingest_counts = dict(sample.counts)
                stage_report["ingest"] = {
                    "total_ms": summarize_timings(ingest_samples),
                    "counts": ingest_counts,
                }

            if "communities" in stages:
                community_samples: list[float] = []
                community_counts: dict[str, int] = {}
                community_result: dict[str, Any] = {}
                for _ in range(args.runs):
                    with metrics.measure_stage("communities") as sample:
                        pipeline_kwargs: dict[str, Any] = {
                            "graph_store": store,
                            "llm": llm,
                            "embedder": embedder,
                            "relationship_types": None,
                            "graph_name": graph_name,
                        }
                        if "summarize_concurrency" in overrides:
                            pipeline_kwargs["summarize_concurrency"] = overrides[
                                "summarize_concurrency"
                            ]
                        pipeline = CommunityPipeline(**pipeline_kwargs)
                        community_result = await pipeline.build()
                    community_samples.append(sample.elapsed_ms)
                    community_counts = dict(sample.counts)
                stage_report["communities"] = {
                    "total_ms": summarize_timings(community_samples),
                    "result": community_result,
                    "counts": community_counts,
                }

            if "retrieval" in stages:
                if _count_entities(store, graph_name) == 0:
                    raise RuntimeError(
                        f"Graph {graph_name!r} has zero entities for retrieval."
                    )
                if _count_community_reports(store, graph_name) == 0:
                    raise RuntimeError(
                        f"Graph {graph_name!r} has zero community reports for retrieval; "
                        "include the communities stage or pre-build the graph."
                    )
                selector = parse_community_level(getattr(args, "community_level", None))
                retrieval_report: dict[str, Any] = {}
                resolved_global_retriever: Any = None
                resolved_drift_config: DriftSearchConfig | None = None
                for mode in modes:
                    query = args.query if args.query is not None else queries.get(mode, "")
                    retriever: Any
                    search_once: Any
                    if mode == "local":
                        retriever = LocalSearchRetriever(
                            store, llm, embedder, graph_name=graph_name
                        )

                        async def search_once() -> Any:
                            return await retriever.search(
                                query,
                                include_graph_evidence=bool(args.include_graph_evidence),
                                synthesize_citation_metadata=bool(
                                    args.synthesize_citation_metadata
                                ),
                            )
                    elif mode == "global":
                        global_kwargs: dict[str, Any] = {
                            "graph_store": store,
                            "llm": llm,
                            "graph_name": graph_name,
                        }
                        if getattr(args, "map_budget_tokens", None) is not None:
                            global_kwargs["map_budget_tokens"] = args.map_budget_tokens
                        if "map_concurrency" in overrides:
                            global_kwargs["map_concurrency"] = overrides["map_concurrency"]
                        retriever = GlobalSearchRetriever(**global_kwargs)
                        resolved_global_retriever = retriever
                        search_kwargs, _ = resolve_global_search_call(
                            retriever.search,
                            community_level=selector,
                            dynamic_selection=getattr(args, "dynamic_selection", None),
                            include_graph_evidence=bool(args.include_graph_evidence),
                        )

                        async def search_once() -> Any:
                            return await retriever.search(query, **search_kwargs)
                    else:
                        config_kwargs: dict[str, Any] = {}
                        if "action_concurrency" in overrides:
                            config_kwargs["action_concurrency"] = overrides[
                                "action_concurrency"
                            ]
                        drift_config = DriftSearchConfig(**config_kwargs)
                        resolved_drift_config = drift_config
                        retriever = DriftSearchRetriever(
                            store,
                            llm,
                            embedder,
                            graph_name=graph_name,
                            config=drift_config,
                        )

                        async def search_once() -> Any:
                            return await retriever.search(
                                query,
                                include_graph_evidence=bool(args.include_graph_evidence),
                                synthesize_citation_metadata=bool(
                                    args.synthesize_citation_metadata
                                ),
                            )

                    for _ in range(args.warmup):
                        await search_once()

                    mode_samples: list[float] = []
                    mode_counts: dict[str, int] = {}
                    phase_samples: dict[str, list[float]] = {}
                    for _ in range(args.runs):
                        with metrics.measure_stage(f"retrieval.{mode}") as sample:
                            result = await search_once()
                        mode_samples.append(sample.elapsed_ms)
                        mode_counts = dict(sample.counts)
                        if mode == "drift":
                            trace = getattr(result, "metadata", {}).get("drift_trace", {})
                            phase_ms = trace.get("phase_ms", {}) if isinstance(trace, dict) else {}
                            for phase, value in phase_ms.items():
                                try:
                                    phase_samples.setdefault(str(phase), []).append(float(value))
                                except (TypeError, ValueError):
                                    continue
                    mode_report: dict[str, Any] = {
                        "total_ms": summarize_timings(mode_samples),
                        "counts": mode_counts,
                    }
                    if mode == "drift" and phase_samples:
                        mode_report["phase_ms"] = {
                            phase: summarize_timings(samples)
                            for phase, samples in sorted(phase_samples.items())
                        }
                    retrieval_report[mode] = mode_report
                resolved_config = build_resolved_config(
                    args,
                    global_retriever=resolved_global_retriever,
                    drift_config=resolved_drift_config,
                )
                stage_report["retrieval"] = retrieval_report

        corpus_counts = count_corpus(store, graph_name)
        concurrency_config = resolved_concurrency(getattr(args, "concurrency", None))
        backend_report = {
            "graph_name": graph_name,
            "resolved_concurrency": concurrency_config,
            "resolved_config": resolved_config,
            "corpus": corpus_counts,
            "stages": stage_report,
        }
        print_rows: list[dict[str, Any]] = []
        for stage_name, stage_data in stage_report.items():
            if stage_name == "retrieval":
                for mode, mode_data in sort_mapping(stage_data).items():
                    print_rows.append({
                        "name": f"retrieval.{mode}",
                        "total_ms": mode_data.get("total_ms", {}),
                        "counts": mode_data.get("counts", {}),
                    })
            else:
                print_rows.append({
                    "name": stage_name,
                    "total_ms": stage_data.get("total_ms", {}),
                    "counts": stage_data.get("counts", {}),
                })
        _print_backend_summary(
            backend,
            graph_name,
            corpus_counts,
            concurrency_config,
            resolved_config,
            print_rows,
        )
        return backend_report
    finally:
        try:
            if should_cleanup:
                cleanup_graph(store, graph_name)
        finally:
            close_driver = getattr(store, "driver", None)
            if close_driver is not None and callable(getattr(close_driver, "close", None)):
                close_driver.close()


def sort_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy ordered by mode name."""
    return {key: value[key] for key in sorted(value)}


async def run_harness(args: argparse.Namespace) -> dict[str, Any]:
    """Run the live harness for every selected backend and return the report."""
    selected_backends = _expand_backends(args.backend)
    llm_provider, embedder_provider, missing = validate_live_env(
        RUN_FLAG, selected_backends
    )
    if missing:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing)}"
        )

    artifact_document = None
    if args.artifact is not None:
        artifact_path = Path(args.artifact)
        if not artifact_path.exists():
            raise RuntimeError(f"Artifact not found: {artifact_path}")
        artifact_document = load_graph_document_json(artifact_path)

    if artifact_document is not None:
        document_count = 1
        page_count = len(getattr(artifact_document, "chunks", []) or [])
    else:
        corpus_preview = build_latency_corpus()
        document_count = len(corpus_preview)
        page_count = sum(len(doc.get("pages", [])) for doc in corpus_preview)
    print(
        format_cost_warning(
            document_count, page_count, args, llm_provider, embedder_provider
        )
    )

    llm = get_llm()
    embedder = get_embedder()
    try:
        embedder, effective_dim = await _probe_and_scale_embedder(
            embedder, getattr(args, "embedding_dim", None)
        )
        queries = default_queries_for_corpus(artifact=args.artifact)
        environment = build_environment(
            llm_provider, embedder_provider, llm, embedder
        )
        config = {
            "runs": args.runs,
            "warmup": args.warmup,
            "embedding_dim": effective_dim,
            "concurrency_override": args.concurrency,
            "artifact": str(args.artifact) if args.artifact is not None else None,
            "stages": list(args.stages),
            "modes": list(args.modes),
            "include_graph_evidence": bool(args.include_graph_evidence),
            "synthesize_citation_metadata": bool(
                args.synthesize_citation_metadata
            ),
        }
        backends_report: dict[str, Any] = {}
        for backend in selected_backends:
            store = _create_store(backend)
            graph_name = args.graph_name or f"latency-{backend}"
            backends_report[backend] = await run_backend(
                backend,
                store,
                llm,
                embedder,
                graph_name=graph_name,
                effective_dim=effective_dim,
                args=args,
                queries=queries,
                artifact_document=artifact_document,
            )
        return build_report(
            environment=environment,
            config=config,
            backends=backends_report,
        )
    finally:
        await close_resource(llm)
        await close_resource(embedder)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    try:
        args = parse_cli_args(argv)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    try:
        report = asyncio.run(run_harness(args))
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.json_out is not None:
        write_report_json(report, args.json_out)
        print(f"Wrote report: {args.json_out}")

    if args.compare is not None:
        try:
            baseline = load_report(args.compare)
            comparison = compare_reports(baseline, report)
            print(format_compare_table(comparison))
        except Exception as error:
            print(f"Compare error: {error}", file=sys.stderr)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
