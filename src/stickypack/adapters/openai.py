"""Official OpenAI Chat Completions stable-prefix layout."""

from __future__ import annotations

from typing import Any

from stickypack.prefix import serialize
from stickypack.types import Layers


def to_openai(layers: Layers) -> dict[str, Any]:
    """Messages in L0 → L1 → L2 order. Automatic prefix cache, no markers."""
    messages: list[dict[str, Any]] = []
    l0_text = serialize(layers.l0)
    l1_text = serialize(layers.l1)
    l2_text = serialize(layers.l2)
    if l0_text:
        messages.append({"role": "system", "content": l0_text})
    if l1_text:
        messages.append({"role": "user", "content": l1_text})
        if l2_text:
            messages.append({"role": "user", "content": l2_text})
    elif l2_text:
        messages.append({"role": "user", "content": l2_text})
    if not messages:
        messages.append({"role": "user", "content": ""})
    return {"messages": messages}
