"""Token-usage instrumentation for LLM invocations."""

from __future__ import annotations

import contextvars
import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from recon_graphrag.llm.base import BaseLLM, LLMResponse
from recon_graphrag.utils.tokens import TiktokenTokenCounter

logger = logging.getLogger(__name__)


@dataclass
class TokenUsageEvent:
    """One recorded LLM invocation."""

    ts: float
    run_id: str
    stage: str
    model: str | None
    input_tokens: int
    output_tokens: int
    estimated: bool
    latency_ms: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TokenTotals:
    """Running token totals for a run or stage."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_calls: int = 0

    def add(self, event: TokenUsageEvent) -> None:
        self.calls += 1
        self.input_tokens += event.input_tokens
        self.output_tokens += event.output_tokens
        self.total_tokens += event.input_tokens + event.output_tokens
        if event.estimated:
            self.estimated_calls += 1

    def merge(self, other: TokenTotals) -> None:
        """Add totals from another TokenTotals instance."""
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens
        self.estimated_calls += other.estimated_calls

    def to_dict(self) -> dict:
        return asdict(self)


_current_stage: contextvars.ContextVar[str] = contextvars.ContextVar("observability_stage", default="unknown")
_current_run_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("observability_run_id", default=None)


class token_stage:
    """Context manager that sets the active observability stage label."""

    def __init__(self, stage: str):
        self.stage = stage
        self._token: contextvars.Token[str] | None = None

    def __enter__(self) -> token_stage:
        self._token = _current_stage.set(self.stage)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._token is not None:
            _current_stage.reset(self._token)


class run_scope:
    """Context manager establishing an outermost-wins run boundary for token tracking."""

    def __init__(self, run_id: str | None = None):
        self.run_id = run_id
        self._active_run_id: str | None = None
        self._token: contextvars.Token[Optional[str]] | None = None
        self._reset_on_exit = False

    def __enter__(self) -> run_scope:
        if (active := _current_run_id.get()) is not None and self.run_id is None:
            self._active_run_id = active
            return self
        self._active_run_id = self.run_id or str(uuid.uuid4())
        self._token = _current_run_id.set(self._active_run_id)
        self._reset_on_exit = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._reset_on_exit and self._token is not None:
            _current_run_id.reset(self._token)
            if self._active_run_id is not None:
                get_default_ledger().forget(self._active_run_id)

    @property
    def id(self) -> str | None:
        return self._active_run_id


class TokenUsageLedger:
    """Thread-safe in-memory ledger of per-(run_id, stage) token totals."""

    def __init__(self, sinks: Optional[list[Callable[[TokenUsageEvent], None]]] = None):
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, TokenTotals]] = {}
        self.sinks = sinks or []

    def record(self, event: TokenUsageEvent) -> None:
        with self._lock:
            self._data.setdefault(event.run_id, {}).setdefault(event.stage, TokenTotals()).add(event)
        for sink in self.sinks:
            try:
                sink(event)
            except Exception as exc:
                logger.exception("usage sink failed: %s", exc)

    def run_summary(self, run_id: str) -> dict | None:
        with self._lock:
            if not (stages := self._data.get(run_id)):
                return None
            totals = TokenTotals()
            stage_dict: dict[str, dict] = {}
            for stage, stage_totals in stages.items():
                totals.merge(stage_totals)
                stage_dict[stage] = stage_totals.to_dict()
            return {"run_id": run_id, "totals": totals.to_dict(), "stages": stage_dict}

    def rollup(self) -> dict:
        with self._lock:
            totals = TokenTotals()
            stages: dict[str, TokenTotals] = {}
            for run_stages in self._data.values():
                for stage, stage_totals in run_stages.items():
                    totals.merge(stage_totals)
                    stages.setdefault(stage, TokenTotals()).merge(stage_totals)
            runs = len(self._data)
        return {"runs": runs, "totals": totals.to_dict(), "stages": {k: v.to_dict() for k, v in stages.items()}}

    def reset(self) -> None:
        with self._lock:
            self._data.clear()

    def forget(self, run_id: str) -> None:
        """Drop recorded entries for run_id."""
        with self._lock:
            self._data.pop(run_id, None)

    def _merge_summary(self, target_run_id: str, summary: dict) -> None:
        """Add stage totals from a child run summary into target_run_id."""
        stages_dict = summary.get("stages") or {}
        if not stages_dict:
            return
        with self._lock:
            target = self._data.setdefault(target_run_id, {})
            for stage, counts in stages_dict.items():
                totals = target.setdefault(stage, TokenTotals())
                totals.calls += int(counts.get("calls", 0))
                totals.input_tokens += int(counts.get("input_tokens", 0))
                totals.output_tokens += int(counts.get("output_tokens", 0))
                totals.total_tokens += int(counts.get("total_tokens", 0))
                totals.estimated_calls += int(counts.get("estimated_calls", 0))


_default_ledger: TokenUsageLedger = TokenUsageLedger()


def get_default_ledger() -> TokenUsageLedger:
    return _default_ledger


def reset_default_ledger() -> None:
    global _default_ledger
    _default_ledger = TokenUsageLedger()


def _estimate_one(text: str) -> int:
    try:
        return TiktokenTokenCounter().count(text)
    except Exception:
        logger.debug("tiktoken unavailable; recording zero estimated tokens")
        return 0


def _estimate_tokens(prompt: str, completion: str) -> tuple[int, int, bool]:
    return _estimate_one(prompt), _estimate_one(completion), True


class UsageTrackingLLM:
    """Wrapper that records token usage per stage and run."""

    def __init__(self, inner: BaseLLM, ledger: Optional[TokenUsageLedger] = None):
        self._inner = inner
        self._ledger = ledger or _default_ledger

    @property
    def inner(self) -> BaseLLM:
        return self._inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _record(self, prompt: str, response: LLMResponse, latency_ms: int) -> None:
        if (run_id := _current_run_id.get()) is None:
            return
        usage = response.usage
        if usage is None or (usage.request_tokens is None and usage.response_tokens is None):
            input_tokens, output_tokens, estimated = _estimate_tokens(prompt, response.content)
        else:
            input_tokens, output_tokens, estimated = usage.request_tokens, usage.response_tokens, False
            if input_tokens is None:
                input_tokens, estimated = _estimate_one(prompt), True
            if output_tokens is None:
                output_tokens, estimated = _estimate_one(response.content), True
        self._ledger.record(TokenUsageEvent(
            ts=time.time(), run_id=run_id, stage=_current_stage.get(),
            model=getattr(self._inner, "model_name", None),
            input_tokens=input_tokens, output_tokens=output_tokens,
            estimated=estimated, latency_ms=latency_ms,
        ))

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        start = time.monotonic()
        response = self._inner.invoke(prompt, **kwargs)
        self._record(prompt, response, int((time.monotonic() - start) * 1000))
        return response

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        start = time.monotonic()
        response = await self._inner.ainvoke(prompt, **kwargs)
        self._record(prompt, response, int((time.monotonic() - start) * 1000))
        return response


def track_usage(llm: BaseLLM, *, ledger: Optional[TokenUsageLedger] = None) -> BaseLLM:
    """Wrap llm with usage tracking when not already wrapped."""
    return llm if isinstance(llm, UsageTrackingLLM) else UsageTrackingLLM(llm, ledger=ledger)


def usage_snapshot(llm: BaseLLM | None) -> dict | None:
    """Return the active run summary for a tracked LLM, or None."""
    if isinstance(llm, UsageTrackingLLM) and (run_id := _current_run_id.get()) is not None:
        return llm._ledger.run_summary(run_id)
    return None


def usage_delta(before: dict | None, after: dict | None) -> dict:
    """Subtract before stage totals from after stage totals, clamped at zero."""
    before, after = before or {}, after or {}

    def _sub(a: dict, b: dict) -> dict:
        return {
            key: max(int(a.get(key, 0)) - int(b.get(key, 0)), 0)
            for key in ("calls", "input_tokens", "output_tokens", "total_tokens", "estimated_calls")
        }

    after_stages, before_stages = after.get("stages", {}), before.get("stages", {})
    return {
        "totals": _sub(after.get("totals", {}), before.get("totals", {})),
        "stages": {s: _sub(after_stages.get(s, {}), before_stages.get(s, {})) for s in set(after_stages) | set(before_stages)},
    }


__all__ = [
    "TokenUsageEvent", "TokenTotals", "TokenUsageLedger", "UsageTrackingLLM",
    "token_stage", "run_scope", "track_usage", "usage_snapshot", "usage_delta",
    "get_default_ledger", "reset_default_ledger",
]
