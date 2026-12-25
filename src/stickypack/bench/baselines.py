"""Habit A (greedy restack) and habit B (suffix RAG)."""

from __future__ import annotations

from collections.abc import Sequence

from stickypack.knapsack import KnapsackItem, knapsack_greedy
from stickypack.prefix import serialize
from stickypack.tokens import TokenCounter
from stickypack.types import Candidate, Layers, PackedItem


def _pack(cands: Sequence[Candidate], counter: TokenCounter) -> list[PackedItem]:
    return [
        PackedItem(
            id=c.id,
            text=c.text,
            score=c.score,
            tokens=c.tokens if c.tokens is not None else counter.count(c.text),
        )
        for c in cands
    ]


def greedy_repack(
    l0: Sequence[Candidate],
    docs: Sequence[Candidate],
    query: str,
    budget: int,
    counter: TokenCounter,
) -> Layers:
    """Habit A: re-sort docs by density every turn; docs sit in the prefix."""
    l0_items = tuple(_pack(l0, counter))
    q_tokens = counter.count(query) if query else 0
    rest = budget - sum(i.tokens for i in l0_items) - q_tokens
    packed = _pack(docs, counter)
    ks = [KnapsackItem(index=i, value=p.score, weight=p.tokens) for i, p in enumerate(packed)]
    idxs = set(knapsack_greedy(ks, max(rest, 0)))
    # emit in score-desc order — this is what busts the cache
    selected = sorted(
        (p for i, p in enumerate(packed) if i in idxs),
        key=lambda p: p.score,
        reverse=True,
    )
    l2: tuple[PackedItem, ...] = ()
    if query:
        l2 = (PackedItem(id="query", text=query, score=0.0, tokens=q_tokens),)
    return Layers(l0=l0_items, l1=tuple(selected), l2=l2)


def suffix_rag(
    l0: Sequence[Candidate],
    docs: Sequence[Candidate],
    query: str,
    budget: int,
    counter: TokenCounter,
) -> Layers:
    """Habit B: L0 cached; all docs + query live in the uncached suffix."""
    l0_items = tuple(_pack(l0, counter))
    q_tokens = counter.count(query) if query else 0
    rest = budget - sum(i.tokens for i in l0_items) - q_tokens
    packed = sorted(_pack(docs, counter), key=lambda item: (-item.score, item.id))
    fitted: list[PackedItem] = []
    acc = 0
    for item in packed:
        if acc + item.tokens <= max(rest, 0):
            fitted.append(item)
            acc += item.tokens
    l2 = tuple(fitted)
    if query:
        l2 = l2 + (PackedItem(id="query", text=query, score=0.0, tokens=q_tokens),)
    return Layers(l0=l0_items, l1=(), l2=l2)


def layers_prefix_suffix(layers: Layers) -> tuple[str, str]:
    return serialize((*layers.l0, *layers.l1)), serialize(layers.l2)
