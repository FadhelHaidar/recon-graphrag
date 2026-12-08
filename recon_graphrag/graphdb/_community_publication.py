"""Community generation publication helpers serialized per graph via CommunityGeneration."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from recon_graphrag.graphdb.store_base import (
    WRITE_RETRY_ATTEMPTS, WRITE_RETRY_DELAY_SECONDS, QueryExecutor,
    is_retryable_write_error, replacement_transaction,
)

logger = logging.getLogger(__name__)
COMMUNITY_GENERATION_LABEL = "CommunityGeneration"
COMMUNITY_GENERATION_PROPERTY = "graph_name"
COMMUNITY_GENERATION_CONSTRAINT_NAME = "community_generation_unique"

HierarchyWriter = Callable[[QueryExecutor, str], None]
StatsReader = Callable[[QueryExecutor], list[dict[str, Any]]]
ConstraintVerifier = Callable[[Any], None]


def new_community_generation_token() -> str:
    """Return a unique token for one community detection run."""
    return uuid4().hex


def _property_list(value: Any) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(item) for item in value]


def _missing_constraint_error(backend: str) -> RuntimeError:
    return RuntimeError(
        f"The {COMMUNITY_GENERATION_LABEL} uniqueness constraint on '{COMMUNITY_GENERATION_PROPERTY}' "
        f"is missing for {backend}. Run store.create_indexes() before community detection; existing communities were left untouched."
    )


def verify_neo4j_community_generation_constraint(store: Any) -> None:
    """Fail unless the exact Neo4j graph_name uniqueness constraint exists."""
    try:
        rows = store.execute_query("SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties RETURN name, type, labelsOrTypes, properties")
    except Exception as error:
        raise RuntimeError(
            "Cannot verify the CommunityGeneration uniqueness constraint. Grant constraint-inspection access, "
            "run store.create_indexes(), and retry; existing communities were left untouched."
        ) from error

    matching = [row for row in rows or [] if row.get("name") == COMMUNITY_GENERATION_CONSTRAINT_NAME]
    if not matching:
        raise _missing_constraint_error("Neo4j")
    if len(matching) > 1:
        raise RuntimeError(
            f"Neo4j reports {len(matching)} constraints named '{COMMUNITY_GENERATION_CONSTRAINT_NAME}'; "
            "exactly one is required. Existing communities were left untouched."
        )
    row = matching[0]
    if (
        row.get("type") != "UNIQUENESS"
        or _property_list(row.get("labelsOrTypes")) != [COMMUNITY_GENERATION_LABEL]
        or _property_list(row.get("properties")) != [COMMUNITY_GENERATION_PROPERTY]
    ):
        raise RuntimeError(
            f"Constraint '{COMMUNITY_GENERATION_CONSTRAINT_NAME}' has an incompatible definition "
            f"(type={row.get('type')!r}, labels={row.get('labelsOrTypes')!r}, properties={row.get('properties')!r}). "
            f"Recreate UNIQUENESS FOR (g:{COMMUNITY_GENERATION_LABEL}) REQUIRE g.{COMMUNITY_GENERATION_PROPERTY} IS UNIQUE; "
            "existing communities were left untouched."
        )


def verify_memgraph_community_generation_constraint(store: Any) -> None:
    """Fail unless the exact Memgraph graph_name uniqueness constraint exists."""
    try:
        rows = store.execute_query("SHOW CONSTRAINT INFO")
    except Exception as error:
        raise RuntimeError(
            "Cannot verify the CommunityGeneration uniqueness constraint. Grant constraint-inspection access, "
            "run store.create_indexes(), and retry; existing communities were left untouched."
        ) from error

    found = False
    for row in rows or []:
        if str(row.get("label") or "").lstrip(":") != COMMUNITY_GENERATION_LABEL or _property_list(row.get("properties")) != [COMMUNITY_GENERATION_PROPERTY]:
            continue
        found = True
        ctype = str(row.get("constraint type") or row.get("type") or "").lower()
        if ctype != "unique":
            raise RuntimeError(
                f"CommunityGeneration constraint has incompatible type ({ctype!r}, expected 'unique'); "
                "existing communities were left untouched."
            )
    if not found:
        raise _missing_constraint_error("Memgraph")


def replace_community_hierarchy(
    store: Any, *, graph_name: str, token: str,
    verify_constraint: ConstraintVerifier, write_hierarchy: HierarchyWriter, read_stats: StatsReader,
) -> list[dict[str, Any]]:
    """Publish a community hierarchy under one generation token in one atomic transaction."""
    verify_constraint(store)
    for attempt in range(1, WRITE_RETRY_ATTEMPTS + 1):
        try:
            with replacement_transaction(store) as executor:
                executor.execute_query(
                    "MERGE (g:CommunityGeneration {graph_name: $graph_name}) "
                    "ON CREATE SET g.created = timestamp() SET g.token = $token, g.updated = timestamp()",
                    {"graph_name": graph_name, "token": token},
                )
                write_hierarchy(executor, token)
                return read_stats(executor)
        except Exception as error:
            if not is_retryable_write_error(error) or attempt == WRITE_RETRY_ATTEMPTS:
                raise
            logger.warning(
                "community publication rolled back: graph_name=%s attempt=%s/%s error=%s: %s",
                graph_name, attempt, WRITE_RETRY_ATTEMPTS, type(error).__name__, error,
            )
            time.sleep(WRITE_RETRY_DELAY_SECONDS * attempt)
    raise AssertionError("unreachable: retry loop exhausted without raising")
