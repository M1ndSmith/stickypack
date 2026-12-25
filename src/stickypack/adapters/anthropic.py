"""Anthropic Messages payload with cache_control breakpoints."""

from __future__ import annotations

from typing import Any

from stickypack.prefix import serialize
from stickypack.types import Layers

MAX_BREAKPOINTS = 4


def to_anthropic(
    layers: Layers,
    *,
    l1_cached: bool,
    min_cacheable_tokens: int = 1024,
    max_breakpoints: int = MAX_BREAKPOINTS,
) -> dict[str, Any]:
    """Pure function: Layers → Anthropic messages.create kwargs (minus model)."""
    system_blocks: list[dict[str, Any]] = []
    breakpoints = 0

    def maybe_cache(block: dict[str, Any], eligible: bool) -> dict[str, Any]:
        nonlocal breakpoints
        if eligible and breakpoints < max_breakpoints:
            block = {**block, "cache_control": {"type": "ephemeral"}}
            breakpoints += 1
        return block

    l0_text = serialize(layers.l0)
    l1_text = serialize(layers.l1)
    l2_text = serialize(layers.l2)
    l0_tokens = sum(i.tokens for i in layers.l0)
    l1_tokens = sum(i.tokens for i in layers.l1)

    if l0_text:
        system_blocks.append(
            maybe_cache(
                {"type": "text", "text": l0_text},
                l0_tokens >= min_cacheable_tokens,
            )
        )
    if l1_text:
        # Floor applies to the cumulative cached prefix (L0+L1), which is
        # what `l1_cached` already encodes. A breakpoint on L1 still covers
        # L0 because Anthropic matches from the start of the prompt.
        system_blocks.append(
            maybe_cache(
                {"type": "text", "text": l1_text},
                l1_cached and (l0_tokens + l1_tokens) >= min_cacheable_tokens,
            )
        )

    system: str | list[dict[str, Any]]
    if not system_blocks:
        system = ""
    elif len(system_blocks) == 1 and "cache_control" not in system_blocks[0]:
        system = system_blocks[0]["text"]
    else:
        system = system_blocks

    user_content = l2_text or "(empty)"
    return {
        "system": system,
        "messages": [{"role": "user", "content": user_content}],
    }
