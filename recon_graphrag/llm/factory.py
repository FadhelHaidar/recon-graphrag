"""LLM provider adapters and factory functions."""

from __future__ import annotations

import inspect
from typing import Any, Optional

from recon_graphrag.llm.base import BaseLLM, LLMResponse, LLMUsage
from recon_graphrag.providers._compat import (
    OpenAICompatibleProviderError, _field_value, _ollama_clients,
    _openai_clients, _response_error, _safe_response_summary,
    _with_azure_deployment, _with_openrouter_default,
)


def create_llm(provider: str, **kwargs: Any) -> BaseLLM:
    """Create an LLM instance for a supported provider."""
    providers = {
        "openai": OpenAIChatLLM,
        "azure_openai": _create_azure_openai_llm,
        "ollama": OllamaLLM,
        "openrouter": _create_openrouter_llm,
        "anthropic": AnthropicLLM,
    }
    if provider not in providers:
        raise ValueError(f"Unknown LLM provider: '{provider}'. Supported: {', '.join(providers)}")
    return providers[provider](**kwargs)


class OpenAIChatLLM:
    """OpenAI-compatible chat-completions adapter."""

    supports_structured_output = True

    def __init__(self, model_name: str, model_params: Optional[dict[str, Any]] = None, azure: bool = False, **kwargs: Any):
        self.model_name = model_name
        self.model_params = model_params or {}
        self.azure = azure
        self.azure_endpoint = kwargs.get("azure_endpoint")
        self.openai, self.client, self.async_client = _openai_clients(azure, kwargs)

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            resp = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}], model=self.model_name, **{**self.model_params, **kwargs},
            )
        except Exception as exc:
            raise self._provider_error(exc) from exc
        return _openai_chat_response_to_llm_response(resp)

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            resp = await self.async_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}], model=self.model_name, **{**self.model_params, **kwargs},
            )
        except Exception as exc:
            raise self._provider_error(exc) from exc
        return _openai_chat_response_to_llm_response(resp)

    async def aclose(self) -> None:
        await _aclose_clients(self.client, self.async_client)

    def _provider_error(self, exc: Exception) -> Exception:
        if not self.azure or not _is_azure_deployment_not_found(exc):
            return exc
        endpoint = self.azure_endpoint or "<missing azure_endpoint>"
        return RuntimeError(
            "Azure OpenAI deployment was not found. "
            f"Requested deployment/model_name='{self.model_name}' on endpoint '{endpoint}'. "
            "For Azure OpenAI, model_name must be the Azure deployment name, not the base model name. "
            "Check AZURE_OPENAI_LLM_DEPLOYMENT_NAME, AZURE_OPENAI_ENDPOINT, and AZURE_OPENAI_API_VERSION."
        )


class OllamaLLM:
    """Ollama chat adapter."""

    supports_structured_output = False

    def __init__(self, model_name: str, model_params: Optional[dict[str, Any]] = None, **kwargs: Any):
        self.model_name = model_name
        self.model_params = model_params or {}
        self.client, self.async_client = _ollama_clients(kwargs)

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        resp = self.client.chat(model=self.model_name, messages=[{"role": "user", "content": prompt}], **{**self.model_params, **kwargs})
        return _ollama_chat_response_to_llm_response(resp)

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        resp = await self.async_client.chat(model=self.model_name, messages=[{"role": "user", "content": prompt}], **{**self.model_params, **kwargs})
        return _ollama_chat_response_to_llm_response(resp)


def _create_azure_openai_llm(**kwargs: Any) -> BaseLLM:
    return OpenAIChatLLM(azure=True, **_with_azure_deployment(kwargs, "model_name"))


def _create_openrouter_llm(**kwargs: Any) -> BaseLLM:
    return OpenAIChatLLM(**_with_openrouter_default(kwargs))


async def _aclose_clients(sync_client: Any, async_client: Any) -> None:
    """Close synchronous and asynchronous provider clients."""
    if callable(close := getattr(sync_client, "close", None)):
        close()
    async_close = getattr(async_client, "close", None)
    if inspect.iscoroutinefunction(async_close):
        await async_close()


class AnthropicLLM:
    """Anthropic Claude chat adapter."""

    supports_structured_output = False

    def __init__(self, model_name: str, model_params: Optional[dict[str, Any]] = None, **kwargs: Any):
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("Could not import anthropic Python client. Install it with `pip install anthropic`.") from exc
        self.model_name = model_name
        self.model_params = model_params or {}
        self.client = anthropic.Anthropic(**kwargs)
        self.async_client = anthropic.AsyncAnthropic(**kwargs)

    def _call_kwargs(self, prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        params = {**self.model_params, **kwargs}
        max_tokens = params.pop("max_tokens", 4096)
        return {"model": self.model_name, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}], **params}

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        return _anthropic_response_to_llm_response(self.client.messages.create(**self._call_kwargs(prompt, kwargs)))

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        return _anthropic_response_to_llm_response(await self.async_client.messages.create(**self._call_kwargs(prompt, kwargs)))

    async def aclose(self) -> None:
        await _aclose_clients(self.client, self.async_client)


def _openai_chat_response_to_llm_response(response: Any) -> LLMResponse:
    if (error := _response_error(response)) is not None:
        raise OpenAICompatibleProviderError.from_error("chat", error, response)
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError(f"OpenAI-compatible chat response did not include choices. Response: {_safe_response_summary(response)}")
    message = getattr(choices[0], "message", None)
    if message is None:
        raise ValueError(f"OpenAI-compatible chat choice did not include a message. Response: {_safe_response_summary(response)}")
    content = getattr(message, "content", None) or ""
    raw_usage = getattr(response, "usage", None)
    usage = (
        LLMUsage(request_tokens=raw_usage.prompt_tokens, response_tokens=raw_usage.completion_tokens, total_tokens=raw_usage.total_tokens)
        if raw_usage else None
    )
    finish_reason = "refusal" if getattr(message, "refusal", None) else getattr(choices[0], "finish_reason", None)
    return LLMResponse(content=content, usage=usage, finish_reason=finish_reason)


def _is_azure_deployment_not_found(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        code = body["error"].get("code", code)
    msg = str(exc)
    return getattr(exc, "status_code", None) == 404 and (
        code == "DeploymentNotFound" or "DeploymentNotFound" in msg or "deployment for this resource does not exist" in msg
    )


def _ollama_chat_response_to_llm_response(response: Any) -> LLMResponse:
    message = response.get("message") if isinstance(response, dict) else getattr(response, "message", None)
    content = message.get("content") or "" if isinstance(message, dict) else (getattr(message, "content", "") or "" if message is not None else "")
    req = _field_value(response, "prompt_eval_count")
    resp = _field_value(response, "eval_count")
    total = (req + resp) if (req is not None and resp is not None) else None
    usage = LLMUsage(request_tokens=req, response_tokens=resp, total_tokens=total) if (req is not None or resp is not None) else None
    return LLMResponse(content=content, usage=usage, finish_reason=_field_value(response, "done_reason"))


def _anthropic_response_to_llm_response(response: Any) -> LLMResponse:
    content = "".join(block.text for block in getattr(response, "content", []) if getattr(block, "type", None) == "text")
    raw_usage = getattr(response, "usage", None)
    usage = (
        LLMUsage(
            request_tokens=raw_usage.input_tokens,
            response_tokens=raw_usage.output_tokens,
            total_tokens=raw_usage.input_tokens + raw_usage.output_tokens,
        )
        if raw_usage else None
    )
    return LLMResponse(content=content, usage=usage, finish_reason=getattr(response, "stop_reason", None))
