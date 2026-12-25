"""Dollar-denominated explanations."""

from __future__ import annotations

from stickypack.gate import GateResult
from stickypack.prices import PriceBook
from stickypack.types import Layers


def explain(
    *,
    gate: GateResult,
    layers: Layers,
    prices: PriceBook,
    l1_cached: bool,
    cache_read: int,
    cache_write: int,
    token_count_is_estimate: bool,
    min_cacheable: int,
) -> str:
    l1_tokens = sum(i.tokens for i in layers.l1)
    held = ", ".join(i.id for i in gate.l1) or "(empty)"
    appended = ", ".join(i.id for i in gate.appended) or "(none)"
    evicted = ", ".join(i.id for i in gate.evicted) or "(none)"
    estimate = " [token counts estimated, ceil(chars/4)]" if token_count_is_estimate else ""
    cache_note = (
        f"L1 is {l1_tokens} tokens, marked cacheable."
        if l1_cached
        else (
            f"L1 is {l1_tokens} tokens, below {min_cacheable}-token floor; no cache marker emitted."
        )
    )
    mode = prices.cache_mode
    if mode == "none":
        cache_note += " Provider cache_mode=none; shuffle cost from billed cache is $0."
    elif mode == "engine_prefix":
        cache_note += " Provider cache_mode=engine_prefix; freeze L1 for prefix reuse / TTFT."

    lines = [
        f"decision={gate.decision}{estimate}",
        f"L1 ids: {held}",
        f"appended: {appended}; evicted: {evicted}",
        (
            f"Δrelevance={gate.delta_relevance:.4f} → gain ${gate.gain_usd:.6f}; "
            f"broken_prefix={gate.broken_tokens} tokens → cache cost ${gate.cache_cost_usd:.6f}"
        ),
        (
            f"predicted cache read={cache_read} write={cache_write} "
            f"({prices.provider}/{prices.model}, prices {prices.source_date})"
        ),
        cache_note,
    ]
    if gate.decision == "hold" and gate.cache_cost_usd > 0:
        lines.append(
            f"Held L1. Shuffle would cost ${gate.cache_cost_usd:.6f} in write premium "
            f"for {gate.delta_relevance:+.4f} score."
        )
    if gate.decision == "append":
        lines.append("Appended to L1 tail so the previous prefix stays byte-identical.")
    if gate.decision == "rebuild":
        lines.append("Rebuilt L1; relevance gain exceeded cache-dollar cost.")
    return "\n".join(lines)
