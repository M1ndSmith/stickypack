"""Deterministic prefix-identity cache + invoice math. No network."""

from __future__ import annotations

from dataclasses import dataclass

from stickypack.prefix import prefix_cache_split
from stickypack.prices import PriceBook
from stickypack.tokens import TokenCounter


@dataclass(frozen=True, slots=True)
class Invoice:
    cache_read_tokens: int
    cache_write_tokens: int
    uncached_input_tokens: int
    cost_usd: float
    lcp_tokens: int
    cacheable: bool


@dataclass
class CacheSimulator:
    prices: PriceBook
    counter: TokenCounter
    last_prefix: str = ""

    def reset(self) -> None:
        self.last_prefix = ""

    def _cacheable(self, prefix_tokens: int) -> bool:
        if self.prices.cache_mode == "none":
            return False
        return prefix_tokens >= self.prices.min_cacheable_tokens

    def charge(self, prefix: str, suffix: str) -> Invoice:
        prefix_tokens = self.counter.count(prefix) if prefix else 0
        suffix_tokens = self.counter.count(suffix) if suffix else 0
        if not self._cacheable(prefix_tokens):
            uncached = prefix_tokens + suffix_tokens
            cost = uncached * self.prices.input_per_token
            # Do not record an uncached prefix as a cache write. A later
            # above-floor prefix must pay a full write, not a phantom read.
            return Invoice(
                cache_read_tokens=0,
                cache_write_tokens=0,
                uncached_input_tokens=uncached,
                cost_usd=cost,
                lcp_tokens=0,
                cacheable=False,
            )
        if not self.last_prefix:
            read = 0
            write = prefix_tokens
        else:
            read, write = prefix_cache_split(self.last_prefix, prefix, self.counter)
        uncached = suffix_tokens
        cost = (
            read * self.prices.read_per_token
            + write * self.prices.write_per_token
            + uncached * self.prices.input_per_token
        )
        self.last_prefix = prefix
        return Invoice(
            cache_read_tokens=read,
            cache_write_tokens=write,
            uncached_input_tokens=uncached,
            cost_usd=cost,
            lcp_tokens=read,
            cacheable=True,
        )
