"""Shared OpenAI-compatible and Ollama client compatibility helpers."""

from __future__ import annotations

from typing import Any

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenAICompatibleProviderError(RuntimeError):
    """Provider error returned inside an OpenAI-compatible response payload."""

    @classmethod
    def from_error(cls, operation: str, error: Any, response: Any) -> OpenAICompatibleProviderError:
        message = _field_value(error, "message") or repr(error)
        code = _field_value(error, "code")
        code_suffix = f" ({code})" if code is not None else ""
        return cls(
            f"OpenAI-compatible {operation} provider returned error{code_suffix}: {message}. "
            f"Response: {_safe_response_summary(response)}"
        )


def _openai_clients(azure: bool, kwargs: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Return the openai module plus sync and async client instances."""
    try:
        import openai
    except ImportError as exc:
        raise ImportError("Could not import openai Python client. Install it with `pip install openai`.") from exc
    client_cls = openai.AzureOpenAI if azure else openai.OpenAI
    async_cls = openai.AsyncAzureOpenAI if azure else openai.AsyncOpenAI
    return openai, client_cls(**kwargs), async_cls(**kwargs)


def _ollama_clients(kwargs: dict[str, Any]) -> tuple[Any, Any]:
    """Return sync and async Ollama client instances."""
    try:
        import ollama
    except ImportError as exc:
        raise ImportError("Could not import ollama Python client. Install it with `pip install ollama`.") from exc
    return ollama.Client(**kwargs), ollama.AsyncClient(**kwargs)


def _with_azure_deployment(kwargs: dict[str, Any], adapter_key: str) -> dict[str, Any]:
    """Default azure_deployment to the adapter's model parameter."""
    if deployment_name := kwargs.get("azure_deployment") or kwargs.get(adapter_key):
        kwargs.setdefault("azure_deployment", deployment_name)
    return kwargs


def _with_openrouter_default(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Default base_url to the OpenRouter endpoint."""
    kwargs.setdefault("base_url", _OPENROUTER_BASE_URL)
    return kwargs


def _response_error(response: Any) -> Any:
    payload = _response_payload(response)
    if isinstance(payload, dict) and payload.get("error"):
        return payload["error"]
    return getattr(response, "error", None)


def _response_payload(response: Any) -> Any:
    if isinstance(response, dict):
        return response
    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump()
        except Exception:
            return None
    return None


def _field_value(value: Any, key: str) -> Any:
    """Read one field from a dictionary or object payload."""
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)


def _safe_response_summary(response: Any) -> str:
    if response is None:
        return "None"
    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        try:
            return repr(model_dump())
        except Exception:
            pass
    return repr(response)
