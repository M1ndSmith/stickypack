"""StickyPacker: L0 / sticky L1 / volatile L2 under a billed cache gate.

Incumbent stickiness lives only in the dollar gate. The knapsack proposes
an unconstrained score-feasible set; the gate decides whether breaking the
cached prefix is worth the relevance gain. Applying an eviction-cost boost
in score-space *and* the dollar test would charge the same write premium
twice.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Literal

from stickypack.explain import explain as render_explain
from stickypack.gate import dollar_gate
from stickypack.knapsack import select_packed
from stickypack.prefix import prefix_cache_split, prefix_hash, serialize_layers_prefix
from stickypack.prices import PriceBook
from stickypack.tokens import TokenCounter, resolve_counter
from stickypack.types import Candidate, Layers, PackedItem, StepResult

Decision = Literal["hold", "append", "rebuild", "fill"]


def _materialize(candidates: Sequence[Candidate], counter: TokenCounter) -> list[PackedItem]:
    out: list[PackedItem] = []
    for c in candidates:
        tokens = c.tokens if c.tokens is not None else counter.count(c.text)
        out.append(PackedItem(id=c.id, text=c.text, score=c.score, tokens=int(tokens)))
    return out


def _is_l0(c: Candidate, pin: set[str]) -> bool:
    return c.pin or c.layer_hint == "l0" or c.id in pin


def _dedupe(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Keep the higher-score candidate for each id; first-seen order on ties."""
    best: dict[str, Candidate] = {}
    order: list[str] = []
    for cand in candidates:
        prev = best.get(cand.id)
        if prev is None:
            best[cand.id] = cand
            order.append(cand.id)
        elif cand.score > prev.score:
            best[cand.id] = cand
    return [best[i] for i in order]


def _rank(items: Sequence[PackedItem]) -> tuple[PackedItem, ...]:
    return tuple(sorted(items, key=lambda item: (-item.score, item.id)))


def _refresh_incumbent(
    incumbent: Sequence[PackedItem],
    current: Sequence[PackedItem],
) -> tuple[PackedItem, ...]:
    by_id = {item.id: item for item in current}
    return tuple(by_id.get(item.id, item) for item in incumbent)


def _refit_l1(l1: Sequence[PackedItem], room: int) -> tuple[PackedItem, ...]:
    """Drop tail items until L1 fits in ``room`` tokens, preserving prefix order."""
    items = list(l1)
    while items and sum(item.tokens for item in items) > room:
        items.pop()
    return tuple(items)


class StickyPacker:
    def __init__(
        self,
        budget: int,
        prices: PriceBook,
        *,
        count_tokens: TokenCounter | Callable[[str], int] | None = None,
        pin: Iterable[str] | None = None,
        min_cacheable_tokens: int | None = None,
        usd_per_score_point: float = 0.02,
        system: str = "",
        tools: str = "",
    ) -> None:
        if budget <= 0:
            raise ValueError("budget must be positive")
        self.budget = budget
        self.prices = prices
        self.counter = resolve_counter(count_tokens)
        self.pin = set(pin or ("system", "tools"))
        self.min_cacheable_tokens = (
            min_cacheable_tokens
            if min_cacheable_tokens is not None
            else prices.min_cacheable_tokens
        )
        self.usd_per_score_point = usd_per_score_point
        self.system = system
        self.tools = tools
        self._l0: tuple[PackedItem, ...] = ()
        self._l1: tuple[PackedItem, ...] = ()
        self._prefix: str = ""
        self._prefix_cached: bool = False

    def reset(self) -> None:
        self._l0 = ()
        self._l1 = ()
        self._prefix = ""
        self._prefix_cached = False

    def step(
        self,
        candidates: Sequence[Candidate],
        query: str = "",
        *,
        system: str | None = None,
        tools: str | None = None,
    ) -> StepResult:
        sys_text = self.system if system is None else system
        tool_text = self.tools if tools is None else tools
        extra: list[Candidate] = []
        if sys_text:
            extra.append(
                Candidate(id="system", text=sys_text, score=1e9, pin=True, layer_hint="l0")
            )
        if tool_text:
            extra.append(
                Candidate(id="tools", text=tool_text, score=1e9, pin=True, layer_hint="l0")
            )
        all_cands = _dedupe((*extra, *candidates))

        l0_c = [c for c in all_cands if _is_l0(c, self.pin)]
        rest_c = [c for c in all_cands if not _is_l0(c, self.pin)]
        l0 = tuple(_materialize(l0_c, self.counter))
        rest = _materialize(rest_c, self.counter)

        query_tokens = self.counter.count(query) if query else 0
        l0_tokens = sum(i.tokens for i in l0)
        remaining = self.budget - l0_tokens - query_tokens
        if remaining < 0:
            raise ValueError(
                "L0 plus the question exceeds the token budget "
                f"({l0_tokens + query_tokens} > {self.budget})"
            )

        # Leave room for one overflow doc in L2. Filling L1 to the last token
        # makes the documented "hold and put the new chunk in L2" path impossible.
        largest = max((i.tokens for i in rest), default=0)
        l1_budget = remaining - largest if remaining > largest else remaining
        proposed = select_packed(rest, l1_budget)
        proposed_by_id = {i.id: i for i in proposed}
        incumbent = _refresh_incumbent(self._l1, rest)
        if not incumbent:
            ordered_proposed = _rank(proposed)
        else:
            kept = tuple(i for i in incumbent if i.id in proposed_by_id)
            kept = tuple(proposed_by_id.get(i.id, i) for i in kept)
            new_ids = {i.id for i in proposed if i.id not in {k.id for k in kept}}
            appended = _rank(tuple(i for i in proposed if i.id in new_ids))
            ordered_proposed = kept + appended

        gate = dollar_gate(
            incumbent,
            ordered_proposed,
            self.prices,
            self.counter,
            usd_per_score_point=self.usd_per_score_point,
        )
        l1 = gate.l1
        if gate.decision == "rebuild":
            l1 = _rank(l1)
        room_for_l1 = self.budget - l0_tokens - query_tokens
        fitted = _refit_l1(l1, room_for_l1)
        refit_evicted = tuple(i for i in l1 if i.id not in {x.id for x in fitted})
        l1 = fitted

        l1_ids = {i.id for i in l1}
        l2_docs = tuple(
            sorted(
                (i for i in rest if i.id not in l1_ids),
                key=lambda item: (-item.score, item.id),
            )
        )
        leftover = self.budget - l0_tokens - sum(i.tokens for i in l1) - query_tokens
        l2_fitted: list[PackedItem] = []
        acc = 0
        for item in l2_docs:
            if acc + item.tokens <= leftover:
                l2_fitted.append(item)
                acc += item.tokens
        l2_items = tuple(l2_fitted)
        if query:
            l2_items = l2_items + (
                PackedItem(id="query", text=query, score=0.0, tokens=query_tokens),
            )

        layers = Layers(l0=l0, l1=l1, l2=l2_items)
        l1_tokens = sum(i.tokens for i in l1)
        prefix_tokens = l0_tokens + l1_tokens
        l1_cached = prefix_tokens >= self.min_cacheable_tokens and self.prices.cache_mode != "none"

        new_prefix = serialize_layers_prefix(l0, l1)
        prev_prefix = self._prefix
        prev_cached = self._prefix_cached
        new_total = self.counter.count(new_prefix)
        if not l1_cached:
            cache_read = 0
            cache_write = 0
        elif not prev_prefix or not prev_cached:
            cache_read = 0
            cache_write = new_total
        else:
            cache_read, cache_write = prefix_cache_split(prev_prefix, new_prefix, self.counter)

        self._l0 = l0
        self._l1 = l1
        self._prefix = new_prefix
        self._prefix_cached = l1_cached

        decision: Decision = gate.decision
        if decision == "rebuild" and not prev_prefix:
            decision = "fill"
        elif refit_evicted and decision == "hold":
            decision = "rebuild"

        held_ids = tuple(i.id for i in l1)
        evicted_ids = tuple(i.id for i in gate.evicted) + tuple(i.id for i in refit_evicted)
        text = render_explain(
            gate=gate,
            layers=layers,
            prices=self.prices,
            l1_cached=l1_cached,
            cache_read=cache_read,
            cache_write=cache_write,
            token_count_is_estimate=self.counter.is_estimate,
            min_cacheable=self.min_cacheable_tokens,
        )
        return StepResult(
            layers=layers,
            prefix_hash=prefix_hash(new_prefix),
            predicted_cache_read_tokens=cache_read,
            predicted_cache_write_tokens=cache_write,
            shuffle_cost_usd=0.0 if decision == "hold" else gate.cache_cost_usd,
            held_ids=held_ids,
            evicted_ids=evicted_ids,
            appended_ids=tuple(i.id for i in gate.appended),
            l1_cached=l1_cached,
            token_count_is_estimate=self.counter.is_estimate,
            explanation=text,
            decision=decision,
        )
