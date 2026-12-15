import math
import os

import pytest

from recon_graphrag import create_embedder, create_llm
from tests.integration.support import require_integration_env


RUN_FLAG = "RUN_PROVIDER_INTEGRATION_TESTS"
REQUIRED_ENV = [
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_LLM_DEPLOYMENT_NAME",
    "AZURE_OPENAI_EMBED_MODEL_DEPLOYMENT_NAME",
]


def _azure_env_or_skip():
    require_integration_env(RUN_FLAG, REQUIRED_ENV, "Azure OpenAI integration tests")

    return {
        "api_key": os.environ["AZURE_OPENAI_API_KEY"],
        "azure_endpoint": os.environ["AZURE_OPENAI_ENDPOINT"],
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        "llm_deployment": os.environ["AZURE_OPENAI_LLM_DEPLOYMENT_NAME"],
        "embed_deployment": os.environ["AZURE_OPENAI_EMBED_MODEL_DEPLOYMENT_NAME"],
    }


@pytest.mark.integration
@pytest.mark.provider
async def test_azure_openai_llm_env_endpoint():
    env = _azure_env_or_skip()
    llm = create_llm(
        "azure_openai",
        model_name=env["llm_deployment"],
        api_key=env["api_key"],
        azure_endpoint=env["azure_endpoint"],
        api_version=env["api_version"],
    )

    try:
        response = await llm.ainvoke(
            "Reply with one short sentence confirming the endpoint works.",
            max_completion_tokens=32,
        )
    finally:
        await llm.aclose()

    assert response.content.strip()


@pytest.mark.integration
@pytest.mark.provider
async def test_azure_openai_embedding_env_endpoint():
    env = _azure_env_or_skip()
    embedder = create_embedder(
        "azure_openai",
        model=env["embed_deployment"],
        api_key=env["api_key"],
        azure_endpoint=env["azure_endpoint"],
        api_version=env["api_version"],
    )

    try:
        embedding = await embedder.async_embed_query("Azure OpenAI endpoint check")
    finally:
        close = getattr(embedder, "aclose", None)
        if callable(close):
            await close()

    assert embedding
    assert all(math.isfinite(value) for value in embedding)
