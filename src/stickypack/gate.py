"""Dollar gate: shuffle L1 only when relevance gain beats cache-write premium."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from stickypack.prefix import divergence_tokens, serialize
from stickypack.prices import PriceBook
from stickypack.tokens import TokenCounter
from stickypack.types import PackedItem

Decision = Literal["hold", "append", "rebuild"]


@dataclass(frozen=True, slots=True)
class GateResult:
    decision: Decision
    gain_usd: float
    cache_cost_usd: float
    broken_tokens: int
    delta_relevance: float
    l1: tuple[PackedItem, ...]
    appended: tuple[PackedItem, ...]
    evicted: tuple[PackedItem, ...]


def relevance(items: Sequence[PackedItem]) -> float:
    return sum(item.score for item in items)


def is_append_only(incumbent: Sequence[PackedItem], proposed: Sequence[PackedItem]) -> bool:
    inc_ids = [item.id for item in incumbent]
    prop_ids = [item.id for item in proposed]
    if len(prop_ids) < len(inc_ids):
        return False
    return prop_ids[: len(inc_ids)] == inc_ids


def dollar_gate(
    incumbent: Sequence[PackedItem],
    proposed: Sequence[PackedItem],
    prices: PriceBook,
    counter: TokenCounter,
    *,
    usd_per_score_point: float,
) -> GateResult:
    """Compare proposed L1 to incumbent. Append is preferred over rebuild.

    Cache cost is prefix *divergence*, so a tail append is cheap and a head
    eviction is expensive.
    """
    inc = tuple(incumbent)
    prop = tuple(proposed)
    if not inc:
        return GateResult(
            decision="rebuild" if prop else "hold",
            gain_usd=0.0,
            cache_cost_usd=0.0,
            broken_tokens=0,
            delta_relevance=relevance(prop),
            l1=prop,
            appended=prop,
            evicted=(),
        )

    prev_s = serialize(inc)
    new_s = serialize(prop)
    broken = divergence_tokens(prev_s, new_s, counter)
    cache_cost = broken * prices.write_read_delta
    delta = relevance(prop) - relevance(inc)
    gain_usd = usd_per_score_point * delta

    if prev_s == new_s and [i.id for i in inc] == [i.id for i in prop]:
        return GateResult(
            decision="hold",
            gain_usd=0.0,
            cache_cost_usd=0.0,
            broken_tokens=0,
            delta_relevance=delta,
            l1=prop,
            appended=(),
            evicted=(),
        )

    if is_append_only(inc, prop):
        appended = prop[len(inc) :]
        if not appended:
            return GateResult(
                decision="hold",
                gain_usd=gain_usd,
                cache_cost_usd=0.0,
                broken_tokens=broken,
                delta_relevance=delta,
                l1=inc,
                appended=(),
                evicted=(),
            )
        # Append keeps the old prefix; broken should be ~0. Always take append
        # when cache cost is zero. If somehow costly, still apply the dollar test.
        if cache_cost <= 0.0 or gain_usd > cache_cost or delta >= 0:
            return GateResult(
                decision="append",
                gain_usd=gain_usd,
                cache_cost_usd=cache_cost,
                broken_tokens=broken,
                delta_relevance=delta,
                l1=prop,
                appended=appended,
                evicted=(),
            )

    if gain_usd > cache_cost:
        inc_ids = {i.id for i in inc}
        prop_ids = {i.id for i in prop}
        evicted = tuple(i for i in inc if i.id not in prop_ids)
        appended = tuple(i for i in prop if i.id not in inc_ids)
        return GateResult(
            decision="rebuild",
            gain_usd=gain_usd,
            cache_cost_usd=cache_cost,
            broken_tokens=broken,
            delta_relevance=delta,
            l1=prop,
            appended=appended,
            evicted=evicted,
        )

    return GateResult(
        decision="hold",
        gain_usd=gain_usd,
        cache_cost_usd=cache_cost,
        broken_tokens=broken,
        delta_relevance=delta,
        l1=inc,
        appended=(),
        evicted=(),
    )
