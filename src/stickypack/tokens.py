"""Token counting: protocol, char/4 estimator, optional tiktoken."""

from __future__ import annotations

from math import ceil
from typing import Protocol, runtime_checkable


@runtime_checkable
class TokenCounter(Protocol):
    is_estimate: bool

    def count(self, text: str) -> int: ...


class CharEstimator:
    """ceil(len/4). Flagged as an estimate in explain()."""

    is_estimate: bool = True

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, ceil(len(text) / 4))


class CallableCounter:
    """Wrap any Callable[[str], int]."""

    is_estimate: bool = False

    def __init__(self, fn: object, *, is_estimate: bool = False) -> None:
        self._fn = fn
        self.is_estimate = is_estimate

    def count(self, text: str) -> int:
        result = self._fn(text)  # type: ignore[operator]
        return int(result)


class TiktokenCounter:
    is_estimate: bool = False

    def __init__(self, encoding: str = "o200k_base") -> None:
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError("tiktoken extra required: pip install stickypack[tiktoken]") from exc
        self._enc = tiktoken.get_encoding(encoding)

    def encode(self, text: str) -> list[int]:
        return list(self._enc.encode(text))

    def count(self, text: str) -> int:
        return len(self.encode(text))


def resolve_counter(count_tokens: TokenCounter | object | None) -> TokenCounter:
    if count_tokens is None:
        return CharEstimator()
    if isinstance(count_tokens, TokenCounter):
        return count_tokens
    if callable(count_tokens):
        return CallableCounter(count_tokens)
    raise TypeError("count_tokens must be a TokenCounter or Callable[[str], int]")
