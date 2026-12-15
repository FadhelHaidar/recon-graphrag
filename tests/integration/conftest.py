"""Shared helpers for opt-in integration tests."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

from tests.integration.factories import get_memgraph_store, get_neo4j_store
from tests.integration.support import (
    BACKEND_ENV_REQUIREMENTS,
    cleanup_graph,
    require_integration_env,
)


@contextmanager
def scoped_store_context(
    backend: str,
    run_flag: str,
    graph_name: str,
    description: str,
    *,
    cleanup_before: bool = True,
    cleanup_after: bool = True,
    extra_cleanup: Iterable[str] = (),
) -> Iterator[Any]:
    """Open one backend store, scope cleanup, and close the driver in finally."""
    if backend not in BACKEND_ENV_REQUIREMENTS:
        raise ValueError(f"Unknown backend: {backend!r}")
    require_integration_env(
        run_flag,
        BACKEND_ENV_REQUIREMENTS[backend],
        description,
        fail_on_missing=True,
    )
    store = (
        get_neo4j_store() if backend == "neo4j" else get_memgraph_store()
    )
    cleanup_names = list(dict.fromkeys((graph_name, *extra_cleanup)))
    try:
        if cleanup_before:
            for name in cleanup_names:
                cleanup_graph(store, name)
        yield store
    finally:
        try:
            if cleanup_after:
                for name in cleanup_names:
                    cleanup_graph(store, name)
        finally:
            store.driver.close()


__all__ = ["scoped_store_context"]
