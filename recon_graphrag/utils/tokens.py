"""Token counting and greedy token-budget packing utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class TokenCounter(Protocol):
    """Protocol for token counting and truncation."""

    def count(self, text: str) -> int:
        """Return the number of tokens in text."""
        ...

    def truncate(self, text: str, max_tokens: int) -> str:
        """Return the longest prefix of text that fits in max_tokens."""
        ...


class ApproximateTokenCounter:
    """Estimate token counts from character length divided by a fixed ratio."""

    DEFAULT_RATIO = 4.0

    def __init__(self, ratio: float | None = None):
        ratio = ratio if ratio is not None else self.DEFAULT_RATIO
        if ratio <= 0:
            raise ValueError("ratio must be > 0")
        self._ratio = ratio

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self._ratio) if text else 0

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if max_tokens == 0 or not text:
            return ""
        return text[: int(max_tokens * self._ratio)]


@dataclass(frozen=True)
class PackItem:
    """Ordered item to include in a token budget."""

    id: str
    text: str
    priority: float = 0.0


@dataclass(frozen=True)
class PackResult:
    """Result of greedy token packing."""

    included: list[PackItem]
    excluded: list[PackItem]
    used_tokens: int
    max_tokens: int
    truncated_item_ids: list[str]


def pack_items(
    items: list[PackItem],
    max_tokens: int,
    counter: TokenCounter | None = None,
    *,
    truncate_oversized: bool = False,
) -> PackResult:
    """Greedily pack ordered items into max_tokens."""
    if max_tokens < 0:
        raise ValueError("max_tokens must be >= 0")
    counter = counter or ApproximateTokenCounter()
    included: list[PackItem] = []
    excluded: list[PackItem] = []
    truncated_item_ids: list[str] = []
    used_tokens = 0

    for item in items:
        item_tokens = counter.count(item.text)
        if used_tokens + item_tokens <= max_tokens:
            included.append(item)
            used_tokens += item_tokens
            continue
        remaining = max_tokens - used_tokens
        if truncate_oversized and remaining > 0:
            if truncated_text := counter.truncate(item.text, remaining):
                included.append(PackItem(id=item.id, text=truncated_text, priority=item.priority))
                used_tokens += counter.count(truncated_text)
                truncated_item_ids.append(item.id)
                continue
        excluded.append(item)

    return PackResult(
        included=included, excluded=excluded, used_tokens=used_tokens,
        max_tokens=max_tokens, truncated_item_ids=truncated_item_ids,
    )


class TiktokenTokenCounter:
    """Exact token counter backed by tiktoken."""

    def __init__(self, model: str = "cl100k_base"):
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "TiktokenTokenCounter requires 'tiktoken'. Install it or use ApproximateTokenCounter."
            ) from exc
        try:
            self._encoding = tiktoken.get_encoding(model)
        except Exception as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "TiktokenTokenCounter could not load the requested tiktoken encoding. "
                "Install or cache it, or use ApproximateTokenCounter."
            ) from exc

    def count(self, text: str) -> int:
        return len(self._encoding.encode(text)) if text else 0

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if max_tokens == 0 or not text:
            return ""
        encoded = self._encoding.encode(text)
        if len(encoded) <= max_tokens:
            return text
        # Decode prefix bytes only to locate a UTF-8 codepoint boundary in original text.
        end = min(len(self._encoding.decode_bytes(encoded[:max_tokens]).decode("utf-8", errors="ignore")), len(text))
        while end and self.count(text[:end]) > max_tokens:
            end -= 1
        return text[:end]

    def _token_boundaries(self, text: str) -> tuple[list[int], list[int]]:
        """Index token and codepoint byte offsets in UTF-8."""
        text.encode("utf-8")
        token_offsets = [0]
        for token in self.encode(text):
            token_offsets.append(token_offsets[-1] + len(self._encoding.decode_single_token_bytes(token)))
        char_offsets = [0]
        for char in text:
            char_offsets.append(char_offsets[-1] + len(char.encode("utf-8")))
        return token_offsets, char_offsets

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self._encoding.decode(tokens)


__all__ = ["TokenCounter", "ApproximateTokenCounter", "PackItem", "PackResult", "TiktokenTokenCounter", "pack_items"]
