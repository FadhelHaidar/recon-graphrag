"""Shared helpers for opt-in integration tests.

Tier run flags
--------------
RUN_PROVIDER_INTEGRATION_TESTS   - real LLM/embedder endpoint checks
RUN_DATABASE_INTEGRATION_TESTS   - real graph database checks (no real AI)
RUN_WORKFLOW_INTEGRATION_TESTS   - real database + deterministic fake AI
RUN_E2E_INTEGRATION_TESTS        - full real LLM/embedder/database workflow
RUN_ENTITY_RESOLUTION_AI_TESTS   - secondary gate for AI-assisted entity resolution
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import pytest
from dotenv import load_dotenv

ENABLED_VALUES = {"1", "true", "yes"}

BACKEND_ENV_REQUIREMENTS: dict[str, list[str]] = {
    "neo4j": ["NEO4J_URL", "NEO4J_USERNAME", "NEO4J_PASSWORD"],
    "memgraph": ["MEMGRAPH_URL"],
}

# A tuple names interchangeable settings for one required value. Keep legacy
# model requirements even though the factories also provide model defaults.
EnvRequirement = str | tuple[str, ...]

PROVIDER_REQUIREMENTS: dict[str, dict[str, list[EnvRequirement]]] = {
    "azure_openai": {
        "llm": [
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_LLM_DEPLOYMENT_NAME",
        ],
        "embedder": [
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_EMBED_MODEL_DEPLOYMENT_NAME",
        ],
    },
    "openrouter": {
        "llm": ["OPENROUTER_API_KEY", "OPENROUTER_LLM_MODEL"],
        "embedder": ["OPENROUTER_API_KEY", "OPENROUTER_EMBED_MODEL"],
    },
    "openai": {
        "llm": [
            ("LLM_API_KEY", "OPENAI_API_KEY"),
            ("LLM_MODEL", "OPENAI_LLM_MODEL"),
        ],
        "embedder": [
            ("EMBEDDING_API_KEY", "OPENAI_API_KEY"),
            ("EMBEDDING_MODEL", "OPENAI_EMBED_MODEL"),
        ],
    },
    "sentence-transformer": {
        "embedder": [],
    },
}


def _missing_env(required_env: Sequence[EnvRequirement]) -> list[str]:
    """Return variable names only, never credential values."""
    missing = set()
    for requirement in required_env:
        names = (requirement,) if isinstance(requirement, str) else requirement
        if not any(os.getenv(name) for name in names):
            missing.add(" or ".join(names))
    return sorted(missing)


def require_integration_env(
    run_flag: str,
    required_env: Sequence[EnvRequirement],
    description: str,
    *,
    fail_on_missing: bool = False,
) -> None:
    """Skip disabled integrations and validate their required environment."""
    load_dotenv()

    if os.getenv(run_flag, "").lower() not in ENABLED_VALUES:
        pytest.skip(f"Set {run_flag}=1 to run {description}.")

    missing = _missing_env(required_env)
    if not missing:
        return

    message = f"Missing required {description} env vars: {', '.join(missing)}"
    if fail_on_missing:
        pytest.fail(message)
    pytest.skip(message)


def require_selected_provider_env(
    description: str,
    *,
    fail_on_missing: bool = True,
) -> tuple[str, str]:
    """Validate the explicitly selected LLM and embedder provider settings."""
    load_dotenv()
    llm_provider = os.getenv("LLM_PROVIDER", "azure_openai").lower()
    embedder_provider = os.getenv("EMBEDDER_PROVIDER", "azure_openai").lower()

    selections = (("llm", llm_provider), ("embedder", embedder_provider))
    required: list[EnvRequirement] = []
    for role, provider in selections:
        provider_requirements = PROVIDER_REQUIREMENTS.get(provider)
        if provider_requirements is None or role not in provider_requirements:
            pytest.fail(f"Unsupported {role} provider for {description}: {provider}")
        required.extend(provider_requirements[role])

    missing = _missing_env(required)
    if missing:
        message = f"Missing required {description} env vars: {', '.join(missing)}"
        if fail_on_missing:
            pytest.fail(message)
        pytest.skip(message)

    return llm_provider, embedder_provider


def validate_live_env(run_flag: str, backends: Sequence[str]) -> tuple[str, str, list[str]]:
    """Validate live-test settings without pytest skips or secret values.

    Return the selected LLM provider, embedder provider, and missing variable
    names. Raise ``ValueError`` for unknown providers or backends.
    """
    load_dotenv()
    missing: list[str] = []
    if os.getenv(run_flag, "").lower() not in ENABLED_VALUES:
        missing.append(run_flag)

    llm_provider = os.getenv("LLM_PROVIDER", "azure_openai").lower()
    embedder_provider = os.getenv("EMBEDDER_PROVIDER", "azure_openai").lower()

    required: list[EnvRequirement] = []
    for role, provider in (("llm", llm_provider), ("embedder", embedder_provider)):
        provider_requirements = PROVIDER_REQUIREMENTS.get(provider)
        if provider_requirements is None or role not in provider_requirements:
            raise ValueError(f"Unsupported {role} provider: {provider}")
        required.extend(provider_requirements[role])

    for backend in backends:
        names = list(BACKEND_ENV_REQUIREMENTS) if backend == "all" else [backend]
        for name in names:
            if name not in BACKEND_ENV_REQUIREMENTS:
                raise ValueError(f"Unknown backend: {name}")
            required.extend(BACKEND_ENV_REQUIREMENTS[name])

    missing.extend(_missing_env(required))
    return llm_provider, embedder_provider, list(dict.fromkeys(missing))


def configured_embedding_dim(default: int = 1536) -> int:
    """Return the configured ``EMBEDDING_DIM`` or *default*."""
    raw = os.getenv("EMBEDDING_DIM")
    return int(raw) if raw else default


def ensure_indexes(store, embedding_dim: int) -> bool:
    """Create or verify indexes and return False for a reused Memgraph index."""
    from recon_graphrag import IndexManager

    try:
        IndexManager(store, embedding_dim=embedding_dim).create_indexes()
    except ValueError as error:
        message = str(error)
        if (
            "Cannot verify dimensions" not in message
            and "omits its vector configuration" not in message
        ):
            raise
        return False
    return True


def cleanup_graph(store, graph_name: str) -> None:
    """Delete only data owned by one test graph."""
    store.execute_query(
        "MATCH (n {graph_name: $graph_name}) DETACH DELETE n",
        {"graph_name": graph_name},
    )


def single_count(store, query: str, graph_name: str) -> int:
    """Run a scalar count query scoped to *graph_name* and return the integer result."""
    result = store.execute_query(query, {"graph_name": graph_name})
    if not result:
        return 0
    return int(next(iter(result[0].values())))
