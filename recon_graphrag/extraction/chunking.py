"""Text chunking and sliding page windows for graph extraction."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from recon_graphrag.utils.tokens import TiktokenTokenCounter, TokenCounter


@dataclass
class TextChunk:
    """Chunk of source text with sequential index and provenance metadata."""

    id: str
    text: str
    index: int
    metadata: dict


class TextChunker:
    """Split text into overlapping character- or token-bounded chunks."""

    def __init__(
        self, chunk_size: int = 1000, chunk_overlap: int = 200,
        unit: str = "characters", token_counter: TokenCounter | None = None,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")
        if unit not in ("characters", "tokens"):
            raise ValueError(f"unit must be 'characters' or 'tokens', got {unit!r}")
        if unit == "tokens" and token_counter is None:
            raise ValueError("token_counter is required when unit='tokens'")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.unit = unit
        self.token_counter = token_counter

    def chunk_text(self, text: str, document_id: str, metadata: dict | None = None) -> list[TextChunk]:
        if self.unit == "tokens":
            return self._chunk_by_tokens(text, document_id, metadata or {})
        return self._chunk_by_characters(text, document_id, metadata or {})

    def _chunk_by_characters(self, text: str, document_id: str, metadata: dict) -> list[TextChunk]:
        chunks = []
        step = self.chunk_size - self.chunk_overlap
        for start in range(0, len(text), step):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]
            if chunk_text.strip():
                idx = len(chunks)
                chunks.append(TextChunk(id=f"{document_id}:chunk:{idx}", text=chunk_text, index=idx, metadata={**metadata, "char_start": start, "char_end": end}))
            if end >= len(text):
                break
        return chunks

    def _chunk_by_tokens(self, text: str, document_id: str, metadata: dict) -> list[TextChunk]:
        counter = self.token_counter
        assert counter is not None
        boundaries: tuple[list[int], list[int]] | None = None
        if isinstance(counter, TiktokenTokenCounter) and type(counter) is TiktokenTokenCounter:
            try:
                boundaries = counter._token_boundaries(text)
            except UnicodeEncodeError:
                boundaries = None

        chunks: list[TextChunk] = []
        char_start, token_start = 0, 0
        while char_start < len(text):
            if boundaries is not None:
                token_offsets, char_offsets = boundaries
                first_tok = bisect_right(token_offsets, char_offsets[char_start]) - 1
                last_tok = min(first_tok + self.chunk_size, len(token_offsets) - 1)
                char_end = max(char_start + 1, bisect_right(char_offsets, token_offsets[last_tok]) - 1)
                while char_end > char_start and counter.count(text[char_start:char_end]) > self.chunk_size:
                    char_end -= 1
            else:
                char_end = char_start + len(_token_prefix(counter, text[char_start:], self.chunk_size))
            if char_end == char_start:
                raise ValueError(f"chunk_size={self.chunk_size} cannot fit a source prefix at character offset {char_start}")
            chunk_text = text[char_start:char_end]
            chunk_tokens = counter.count(chunk_text)
            if chunk_text.strip():
                idx = len(chunks)
                chunks.append(TextChunk(
                    id=f"{document_id}:chunk:{idx}", text=chunk_text, index=idx,
                    metadata={**metadata, "char_start": char_start, "char_end": char_end, "token_start": token_start, "token_end": token_start + chunk_tokens},
                ))
            if char_end == len(text):
                break
            if not self.chunk_overlap:
                next_start = char_end
            elif boundaries is not None:
                token_offsets, char_offsets = boundaries
                last_tok = bisect_left(token_offsets, char_offsets[char_end])
                next_start = bisect_left(char_offsets, token_offsets[max(0, last_tok - self.chunk_overlap)])
                next_start = min(char_end, max(char_start + 1, next_start))
            else:
                advance = _token_prefix(counter, chunk_text, self.chunk_size - self.chunk_overlap)
                next_start = min(char_end, char_start + max(1, len(advance)))
            while next_start < char_end and counter.count(text[next_start:char_end]) > self.chunk_overlap:
                next_start += 1
            token_start += counter.count(text[char_start:next_start])
            char_start = next_start
        return chunks


def _token_prefix(counter: TokenCounter, text: str, budget: int) -> str:
    end = min(len(counter.truncate(text, budget)), len(text))
    if not end and counter.count(text) <= budget:
        return text
    while end and counter.count(text[:end]) > budget:
        end -= 1
    return text[:end]


class PageWindowBuilder:
    """Build sliding window chunks over sequence of text pages or dicts."""

    def __init__(self, window_size: int = 2, window_overlap: int = 1):
        if window_size <= 0:
            raise ValueError("window_size must be > 0")
        if window_overlap < 0:
            raise ValueError("window_overlap must be >= 0")
        if window_overlap >= window_size:
            raise ValueError("window_overlap must be < window_size")
        self.window_size = window_size
        self.window_overlap = window_overlap

    def build_windows(self, pages: Sequence[str | dict], document_id: str, metadata: dict | None = None) -> list[TextChunk]:
        metadata = metadata or {}
        chunks = []
        step = self.window_size - self.window_overlap
        for start in range(0, len(pages), step):
            end = min(start + self.window_size, len(pages))
            window_pages = pages[start:end]
            text = "\n\n".join(_page_text(p) for p in window_pages)
            if text.strip():
                idx = len(chunks)
                chunks.append(TextChunk(
                    id=f"{document_id}:pages:{start + 1}-{end}", text=text, index=idx,
                    metadata={**metadata, **_window_metadata(window_pages), "page_start": start + 1, "page_end": end},
                ))
            if end >= len(pages):
                break
        return chunks


def _page_text(page: str | dict) -> str:
    if isinstance(page, str):
        return page
    return str(page.get("text", "")) if isinstance(page, dict) else str(page)


def _window_metadata(pages: Sequence[str | dict]) -> dict[str, Any]:
    page_metas = [m for p in pages if isinstance(p, dict) and isinstance(m := p.get("metadata"), dict) and m]
    if not page_metas:
        return {}
    out: dict[str, Any] = {}
    if rids := [str(m["record_id"]) for m in page_metas if m.get("record_id") is not None]:
        out["record_ids"] = rids
    if sids := [str(sid) for m in page_metas if (sid := m.get("source") or m.get("record_id") or m.get("id")) is not None]:
        out["source_ids"] = sids
    if cols := [str(m["collection"]) for m in page_metas if m.get("collection") is not None]:
        out["collections"] = list(dict.fromkeys(cols))
    return out
