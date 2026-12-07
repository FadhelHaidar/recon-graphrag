"""LLM factory functions.

Convenience module to create LLM instances without depending on
``neo4j-graphrag`` provider wrappers.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional

from recon_graphrag.llm.base import BaseLLM, LLMResponse, LLMUsage
from recon_graphrag.providers._compat import (
    OpenAICompatibleProviderError,
    _field_value,
    _ollama_clients,
    _openai_clients,
    _response_error,
    _safe_response_summary,
    _with_azure_deployment,
    _with_openrouter_default,
)


def create_llm(provider: str, **kwargs: Any) -> BaseLLM:
    """Create an LLM instance for a supported provider.

    Args:
        provider: One of "openai", "azure_openai", "ollama", "openrouter",
            "anthropic".
        **kwargs: Passed to the underlying provider adapter.
    """
    providers = {
        "openai": OpenAIChatLLM,
        "azure_openai": _create_azure_openai_llm,
        "ollama": OllamaLLM,
        "openrouter": _create_openrouter_llm,
        "anthropic": AnthropicLLM,
    }
    if provider not in providers:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Supported: {', '.join(providers.keys())}"
        )
    return providers[provider](**kwargs)


class OpenAIChatLLM:
    """OpenAI-compatible chat-completions adapter."""

    supports_structured_output = True

    def __init__(
        self,
        model_name: str,
        model_params: Optional[dict[str, Any]] = None,
        azure: bool = False,
        **kwargs: Any,
    ):
        self.model_name = model_name
        self.model_params = model_params or {}
        self.azure = azure
        self.azure_endpoint = kwargs.get("azure_endpoint")
        self.openai, self.client, self.async_client = _openai_clients(azure, kwargs)

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        params = {**self.model_params, **kwargs}
        try:
            response = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_name,
                **params,
            )
        except Exception as exc:
            raise self._provider_error(exc) from exc
        return _openai_chat_response_to_llm_response(response)

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        params = {**self.model_params, **kwargs}
        try:
            response = await self.async_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_name,
                **params,
            )
        except Exception as exc:
            raise self._provider_error(exc) from exc
        return _openai_chat_response_to_llm_response(response)

    async def aclose(self) -> None:
        await _aclose_clients(self.client, self.async_client)

    def _provider_error(self, exc: Exception) -> Exception:
        if not self.azure or not _is_azure_deployment_not_found(exc):
            return exc

        endpoint = self.azure_endpoint or "<missing azure_endpoint>"
        return RuntimeError(
            "Azure OpenAI deployment was not found. "
            f"Requested deployment/model_name='{self.model_name}' on endpoint "
            f"'{endpoint}'. For Azure OpenAI, model_name must be the Azure "
            "deployment name, not just the base model name. Check "
            "AZURE_OPENAI_LLM_DEPLOYMENT_NAME, AZURE_OPENAI_ENDPOINT, and "
            "AZURE_OPENAI_API_VERSION."
        )


class OllamaLLM:
    """Ollama chat adapter."""

    supports_structured_output = False

    def __init__(
        self,
        model_name: str,
        model_params: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        self.model_name = model_name
        self.model_params = model_params or {}
        self.client, self.async_client = _ollama_clients(kwargs)

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        response = self.client.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            **{**self.model_params, **kwargs},
        )
        return _ollama_chat_response_to_llm_response(response)

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        response = await self.async_client.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            **{**self.model_params, **kwargs},
        )
        return _ollama_chat_response_to_llm_response(response)


def _create_azure_openai_llm(**kwargs: Any) -> BaseLLM:
    return OpenAIChatLLM(azure=True, **_with_azure_deployment(kwargs, "model_name"))


def _create_openrouter_llm(**kwargs: Any) -> BaseLLM:
    return OpenAIChatLLM(**_with_openrouter_default(kwargs))


async def _aclose_clients(sync_client: Any, async_client: Any) -> None:
    """Close a provider's synchronous and asynchronous clients."""
    close = getattr(sync_client, "close", None)
    if callable(close):
        close()
    async_close = getattr(async_client, "close", None)
    if inspect.iscoroutinefunction(async_close):
        await async_close()


class AnthropicLLM:
    """Anthropic Claude chat adapter."""

    supports_structured_output = False

    def __init__(
        self,
        model_name: str,
        model_params: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "Could not import anthropic Python client. "
                "Install it with `pip install anthropic`."
            ) from exc

        self.model_name = model_name
        self.model_params = model_params or {}
        self.client = anthropic.Anthropic(**kwargs)
        self.async_client = anthropic.AsyncAnthropic(**kwargs)

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        params = {**self.model_params, **kwargs}
        max_tokens = params.pop("max_tokens", 4096)
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            **params,
        )
        return _anthropic_response_to_llm_response(response)

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        params = {**self.model_params, **kwargs}
        max_tokens = params.pop("max_tokens", 4096)
        response = await self.async_client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            **params,
        )
        return _anthropic_response_to_llm_response(response)

    async def aclose(self) -> None:
        await _aclose_clients(self.client, self.async_client)


def _openai_chat_response_to_llm_response(response: Any) -> LLMResponse:
    error = _response_error(response)
    if error is not None:
        raise OpenAICompatibleProviderError.from_error(
            "chat",
            error,
            response,
        )

    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError(
            "OpenAI-compatible chat response did not include choices. "
            f"Response: {_safe_response_summary(response)}"
        )

    message = getattr(choices[0], "message", None)
    if message is None:
        raise ValueError(
            "OpenAI-compatible chat choice did not include a message. "
            f"Response: {_safe_response_summary(response)}"
        )

    content = getattr(message, "content", None) or ""
    usage = None
    if getattr(response, "usage", None):
        usage = LLMUsage(
            request_tokens=response.usage.prompt_tokens,
            response_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        )
    finish_reason = getattr(choices[0], "finish_reason", None)
    if getattr(message, "refusal", None):
        finish_reason = "refusal"
    return LLMResponse(content=content, usage=usage, finish_reason=finish_reason)


def _is_azure_deployment_not_found(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    code = getattr(exc, "code", None)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            code = error.get("code", code)

    message = str(exc)
    return (
        status_code == 404
        and (
            code == "DeploymentNotFound"
            or "DeploymentNotFound" in message
            or "deployment for this resource does not exist" in message
        )
    )


def _ollama_chat_response_to_llm_response(response: Any) -> LLMResponse:
    message = getattr(response, "message", None)
    if isinstance(response, dict):
        message = response.get("message", message)
    content = ""
    if isinstance(message, dict):
        content = message.get("content") or ""
    elif message is not None:
        content = getattr(message, "content", "") or ""

    request_tokens = _field_value(response, "prompt_eval_count")
    response_tokens = _field_value(response, "eval_count")
    total_tokens = None
    if request_tokens is not None and response_tokens is not None:
        total_tokens = request_tokens + response_tokens
    usage = (
        LLMUsage(
            request_tokens=request_tokens,
            response_tokens=response_tokens,
            total_tokens=total_tokens,
        )
        if request_tokens is not None or response_tokens is not None
        else None
    )
    return LLMResponse(
        content=content,
        usage=usage,
        finish_reason=_field_value(response, "done_reason"),
    )


def _anthropic_response_to_llm_response(response: Any) -> LLMResponse:
    content = ""
    for block in getattr(response, "content", []):
        if getattr(block, "type", None) == "text":
            content += block.text

    usage = None
    if getattr(response, "usage", None):
        usage = LLMUsage(
            request_tokens=response.usage.input_tokens,
            response_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
        )
    return LLMResponse(
        content=content,
        usage=usage,
        finish_reason=getattr(response, "stop_reason", None),
    )
