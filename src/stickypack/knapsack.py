"""0/1 knapsack: exact DP below a cutoff, density greedy above it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from stickypack.types import PackedItem

DP_ITEM_CUTOFF = 24
EXACT_CAPACITY = 8000
SCALED_CAPACITY = 2000


@dataclass(frozen=True, slots=True)
class KnapsackItem:
    index: int
    value: float
    weight: int


def _scale_weights(weights: Sequence[int], budget: int) -> tuple[list[int], int]:
    if budget <= SCALED_CAPACITY:
        return list(weights), budget
    scale = budget / SCALED_CAPACITY
    scaled_w = [max(1, int(round(w / scale))) if w > 0 else 0 for w in weights]
    scaled_b = SCALED_CAPACITY
    return scaled_w, scaled_b


def _free_indices(items: Sequence[KnapsackItem]) -> tuple[int, ...]:
    return tuple(it.index for it in items if it.weight == 0 and it.value > 0)


def knapsack_dp(items: Sequence[KnapsackItem], budget: int) -> tuple[int, ...]:
    """Exact 0/1 DP. Unscaled through EXACT_CAPACITY; scaled above that."""
    n = len(items)
    if n == 0 or budget < 0:
        return ()
    free = _free_indices(items)
    paid = [it for it in items if it.weight > 0]
    if not paid or budget == 0:
        return free
    weights = [it.weight for it in paid]
    values = [it.value for it in paid]
    if budget <= EXACT_CAPACITY:
        sw, sb = list(weights), budget
    else:
        sw, sb = _scale_weights(weights, budget)
    best = [0.0] * (sb + 1)
    take = [[False] * (sb + 1) for _ in range(len(paid))]
    for i, (val, w) in enumerate(zip(values, sw, strict=True)):
        if w <= 0:
            continue
        for cap in range(sb, w - 1, -1):
            cand = best[cap - w] + val
            if cand > best[cap]:
                best[cap] = cand
                take[i][cap] = True
    chosen: list[int] = []
    cap = sb
    for i in range(len(paid) - 1, -1, -1):
        w = sw[i]
        if w <= 0:
            continue
        if take[i][cap]:
            chosen.append(paid[i].index)
            cap -= w
    chosen.reverse()
    by_idx = {it.index: it for it in paid}
    selected = list(chosen)
    real_total = sum(by_idx[i].weight for i in selected)
    if real_total > budget:
        selected.sort(key=lambda i: by_idx[i].value / max(by_idx[i].weight, 1), reverse=True)
        kept: list[int] = []
        acc = 0
        for i in selected:
            w = by_idx[i].weight
            if acc + w <= budget:
                kept.append(i)
                acc += w
        selected = kept
    return free + tuple(selected)


def knapsack_greedy(items: Sequence[KnapsackItem], budget: int) -> tuple[int, ...]:
    if budget < 0:
        return ()
    free = list(_free_indices(items))
    ordered = sorted(
        (it for it in items if it.weight > 0),
        key=lambda it: (it.value / max(it.weight, 1), it.value),
        reverse=True,
    )
    chosen: list[int] = list(free)
    acc = 0
    for it in ordered:
        if acc + it.weight <= budget:
            chosen.append(it.index)
            acc += it.weight
    return tuple(chosen)


def knapsack(items: Sequence[KnapsackItem], budget: int) -> tuple[int, ...]:
    feasible = [it for it in items if 0 <= it.weight <= budget]
    paid_n = sum(1 for it in feasible if it.weight > 0)
    if paid_n <= DP_ITEM_CUTOFF:
        return knapsack_dp(feasible, budget)
    return knapsack_greedy(feasible, budget)


def select_packed(
    packed: Sequence[PackedItem],
    budget: int,
    *,
    boosts: dict[str, float] | None = None,
) -> tuple[PackedItem, ...]:
    """Select a feasible subset maximizing score (+ optional per-id boost)."""
    boosts = boosts or {}
    ks = [
        KnapsackItem(
            index=i,
            value=item.score + boosts.get(item.id, 0.0),
            weight=item.tokens,
        )
        for i, item in enumerate(packed)
    ]
    idxs = set(knapsack(ks, budget))
    return tuple(item for i, item in enumerate(packed) if i in idxs)
