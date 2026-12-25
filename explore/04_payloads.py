"""Print provider payloads for one packed turn. No network."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _policy import Q1, SCORES_T1, SYSTEM, TOOLS, candidates
from stickypack import (
    AnthropicPrices,
    GroqAdapter,
    OllamaAdapter,
    StickyPacker,
    to_anthropic,
    to_openai,
)


def _summarize_anthropic(payload: dict[str, object]) -> None:
    system = payload["system"]
    print("Anthropic")
    if isinstance(system, str):
        print("  system: plain string (no cache_control)")
    elif isinstance(system, list):
        for i, block in enumerate(system):
            cached = "cache_control" in block
            n = len(str(block.get("text", "")))
            print(f"  system block {i}: chars={n} cache_control={cached}")
    print("  messages roles:", [m["role"] for m in payload["messages"]])  # type: ignore[index]


def _summarize_messages(label: str, payload: dict[str, object]) -> None:
    messages = payload["messages"]
    print(label)
    for i, msg in enumerate(messages):  # type: ignore[arg-type]
        content = str(msg["content"])
        print(f"  [{i}] role={msg['role']} chars={len(content)}")


def main() -> None:
    packer = StickyPacker(
        budget=8000,
        prices=AnthropicPrices("claude-sonnet-4-20250514"),
        usd_per_score_point=0.0001,
        system=SYSTEM,
        tools=TOOLS,
    )
    result = packer.step(candidates(SCORES_T1), query=Q1)
    layers = result.layers
    print(f"l1_cached={result.l1_cached} L1 ids={[i.id for i in layers.l1]}\n")

    anth = to_anthropic(
        layers,
        l1_cached=result.l1_cached,
        min_cacheable_tokens=1024,
    )
    _summarize_anthropic(anth)
    print()
    _summarize_messages("OpenAI (stable prefix, no markers)", to_openai(layers))
    print()
    groq_adapter = GroqAdapter()
    groq = groq_adapter.payload(layers)
    _summarize_messages("Groq / OpenAI-compat", groq)
    print("  adapter:", groq_adapter.vendor, groq_adapter.cache_mode)
    print()
    ollama_adapter = OllamaAdapter()
    ollama = ollama_adapter.payload(layers)
    _summarize_messages("Ollama / OpenAI-compat (engine_prefix)", ollama)
    print("  adapter:", ollama_adapter.vendor, ollama_adapter.cache_mode)


if __name__ == "__main__":
    main()
