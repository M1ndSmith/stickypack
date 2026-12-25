"""Deterministic prefix serialization and billed-cache divergence.

Providers bill prompt cache as a **token-prefix match** on the serialized
L0+L1 bytes (the same string `to_anthropic` / `to_openai` put before L2).
`cache_control` breakpoints mark where a snapshot is taken; they do not
change the billing unit. Character LCP is converted without crediting a
token that was split at the first differing byte.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from stickypack.tokens import TokenCounter
from stickypack.types import PackedItem

SEPARATOR = "\n\n"


def serialize(items: Sequence[PackedItem]) -> str:
    """Join item texts with a fixed separator. No timestamps, no dict order."""
    return SEPARATOR.join(item.text for item in items)


def serialize_layers_prefix(l0: Sequence[PackedItem], l1: Sequence[PackedItem]) -> str:
    return serialize((*l0, *l1))


def prefix_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def longest_common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def matched_prefix_tokens(prev: str, new: str, counter: TokenCounter) -> int:
    """Tokens of ``prev`` that remain a cache hit if ``new`` is emitted."""
    if not prev or not new:
        return 0
    if prev == new:
        return counter.count(prev)
    encode = getattr(counter, "encode", None)
    if callable(encode):
        a = list(encode(prev))
        b = list(encode(new))
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i
    lcp = longest_common_prefix_len(prev, new)
    if getattr(counter, "is_estimate", False):
        # Floor: a mid-token character split is not a cacheable token.
        return lcp // 4
    return counter.count(prev[:lcp]) if lcp else 0


def prefix_cache_split(prev: str, new: str, counter: TokenCounter) -> tuple[int, int]:
    """Return ``(cache_read_tokens, cache_write_tokens)`` for ``prev`` → ``new``.

    First emission of ``new`` (empty ``prev``) is a full write. Identical
    prefixes are a full read. Otherwise read is the matched token prefix and
    write is the unmatched tail of ``new``.
    """
    new_tokens = counter.count(new) if new else 0
    if not prev:
        return 0, new_tokens
    if not new:
        return 0, 0
    read = matched_prefix_tokens(prev, new, counter)
    write = max(0, new_tokens - read)
    return read, write


def divergence_tokens(prev: str, new: str, counter: TokenCounter) -> int:
    """Tokens of ``prev`` that fall off if ``new`` is emitted instead.

    Driven by the first differing token (or, for the char/4 estimator, the
    first differing byte rounded down to a whole token). Evicting a head
    item therefore costs more than evicting a tail item.
    """
    if not prev or prev == new:
        return 0
    read, _write = prefix_cache_split(prev, new, counter)
    return max(0, counter.count(prev) - read)
