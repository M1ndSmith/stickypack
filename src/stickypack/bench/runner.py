"""Run sticky vs habit A vs habit B on a multi-turn trace."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from stickypack.bench.baselines import greedy_repack, layers_prefix_suffix, suffix_rag
from stickypack.bench.qasper import is_l0_candidate
from stickypack.bench.simulator import CacheSimulator
from stickypack.bench.traces import SYSTEM, TOOLS, Turn, synthetic_trace
from stickypack.packer import StickyPacker
from stickypack.prefix import serialize
from stickypack.prices import PriceBook
from stickypack.tokens import TokenCounter, resolve_counter
from stickypack.types import Candidate

_UNSET = object()

Strategy = Literal["sticky", "greedy_repack", "suffix_rag"]

# Sticky must beat suffix-RAG by at least this fraction of billed input cost.
MIN_COST_REDUCTION = 0.20


@dataclass
class StrategyMetrics:
    name: str
    cost_usd: float = 0.0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    uncached_input_tokens: int = 0
    relevance_sum: float = 0.0
    needles_present: int = 0
    needles_total: int = 0
    l1_churn: float | None = 0.0
    turns: int = 0
    prefix_hashes: list[str] = field(default_factory=list)

    @property
    def answer_in_context(self) -> float:
        if self.needles_total == 0:
            return 1.0
        return self.needles_present / self.needles_total

    def as_dict(self) -> dict[str, Any]:
        churn: float | None
        if self.l1_churn is None:
            churn = None
        else:
            churn = round(self.l1_churn, 4)
        return {
            "name": self.name,
            "cost_usd": round(self.cost_usd, 6),
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "relevance_sum": round(self.relevance_sum, 4),
            "answer_in_context": round(self.answer_in_context, 4),
            "needles_present": self.needles_present,
            "needles_total": self.needles_total,
            "l1_churn": churn,
            "turns": self.turns,
        }


def _needle_hit(blob: str, needles: tuple[str, ...]) -> int:
    return sum(1 for n in needles if n in blob)


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    prev_row = [0] * (m + 1)
    for i in range(1, n + 1):
        row = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                row[j] = prev_row[j - 1] + 1
            else:
                row[j] = row[j - 1] if row[j - 1] >= prev_row[j] else prev_row[j]
        prev_row = row
    return prev_row[m]


def sequence_churn(prev: tuple[str, ...], curr: tuple[str, ...]) -> float:
    """0 if identical order, 1 if no ordered overlap. Empty vs empty is 0."""
    if not prev and not curr:
        return 0.0
    if not prev or not curr:
        return 1.0
    lcs = _lcs_len(prev, curr)
    return 1.0 - lcs / max(len(prev), len(curr))


def _l0_texts(turn: Turn) -> tuple[str, str]:
    pinned = [c for c in turn.candidates if is_l0_candidate(c)]
    if not pinned:
        return SYSTEM, TOOLS
    tools = next((c.text for c in pinned if c.id == "tools"), "")
    system = "\n\n".join(c.text for c in pinned if c.id != "tools")
    return system, tools


def _l0_candidates(turn: Turn) -> tuple[Candidate, ...]:
    pinned = tuple(c for c in turn.candidates if is_l0_candidate(c))
    if pinned:
        return pinned
    return (
        Candidate(id="system", text=SYSTEM, score=1e9, pin=True, layer_hint="l0"),
        Candidate(id="tools", text=TOOLS, score=1e9, pin=True, layer_hint="l0"),
    )


def _doc_candidates(turn: Turn) -> tuple[Candidate, ...]:
    docs = tuple(c for c in turn.candidates if not is_l0_candidate(c))
    return docs if docs else turn.candidates


def _falsifier(
    sticky: StrategyMetrics,
    suffix: StrategyMetrics,
    prices: PriceBook,
    greedy: StrategyMetrics | None = None,
) -> dict[str, Any]:
    quality_ok = sticky.answer_in_context >= suffix.answer_in_context
    if greedy is not None:
        quality_ok = quality_ok and sticky.answer_in_context >= greedy.answer_in_context
    rates_unknown = prices.requires_override and prices.input_per_mtok == 0.0
    no_billed_lever = prices.input_per_mtok == 0.0
    if prices.cache_mode == "none" or rates_unknown or no_billed_lever:
        if rates_unknown:
            reason = "requires_override and input_per_mtok=0; pass --override-input-per-mtok"
        elif no_billed_lever:
            reason = "input_per_mtok=0; billed cache is not a lever"
        else:
            reason = "cache_mode=none; billed cache is not a lever"
        return {
            "sticky_beats_suffix_on_cost": None,
            "sticky_quality_at_least_suffix": sticky.answer_in_context >= suffix.answer_in_context,
            "sticky_quality_at_least_greedy": (
                None if greedy is None else sticky.answer_in_context >= greedy.answer_in_context
            ),
            "cost_reduction": None,
            "min_cost_reduction": MIN_COST_REDUCTION,
            "pass": None,
            "verdict": "not_applicable",
            "reason": reason,
        }
    if suffix.cost_usd <= 0:
        reduction = None
        wins_cost = False
    else:
        reduction = 1.0 - (sticky.cost_usd / suffix.cost_usd)
        wins_cost = reduction >= MIN_COST_REDUCTION
    passed = bool(wins_cost and quality_ok)
    return {
        "sticky_beats_suffix_on_cost": wins_cost,
        "sticky_quality_at_least_suffix": sticky.answer_in_context >= suffix.answer_in_context,
        "sticky_quality_at_least_greedy": (
            None if greedy is None else sticky.answer_in_context >= greedy.answer_in_context
        ),
        "cost_reduction": None if reduction is None else round(reduction, 4),
        "min_cost_reduction": MIN_COST_REDUCTION,
        "pass": passed,
        "verdict": "pass" if passed else "fail",
    }


def run_strategy(
    strategy: Strategy,
    turns: list[Turn],
    prices: PriceBook,
    counter: TokenCounter,
    budget: int,
    usd_per_score_point: float,
) -> StrategyMetrics:
    sim = CacheSimulator(prices=prices, counter=counter)
    metrics = StrategyMetrics(name=strategy)
    first_system, first_tools = _l0_texts(turns[0]) if turns else (SYSTEM, TOOLS)
    packer: StickyPacker | None = None
    if strategy == "sticky":
        packer = StickyPacker(
            budget=budget,
            prices=prices,
            count_tokens=counter,
            usd_per_score_point=usd_per_score_point,
            system=first_system,
            tools=first_tools,
        )
    prev_l1: tuple[str, ...] = ()
    prev_session: object = _UNSET
    churn_acc = 0.0
    churn_n = 0
    for turn in turns:
        if prev_session is not _UNSET and turn.session != prev_session:
            sim.reset()
            prev_l1 = ()
            if packer is not None:
                packer.reset()
                system, tools = _l0_texts(turn)
                packer.system = system
                packer.tools = tools
        prev_session = turn.session
        docs = _doc_candidates(turn)
        l0 = _l0_candidates(turn)
        if strategy == "sticky":
            assert packer is not None
            result = packer.step(docs, query=turn.query)
            layers = result.layers
            metrics.prefix_hashes.append(result.prefix_hash)
        elif strategy == "greedy_repack":
            layers = greedy_repack(l0, docs, turn.query, budget, counter)
        else:
            layers = suffix_rag(l0, docs, turn.query, budget, counter)
        prefix, suffix = layers_prefix_suffix(layers)
        inv = sim.charge(prefix, suffix)
        metrics.cost_usd += inv.cost_usd
        metrics.cache_read_tokens += inv.cache_read_tokens
        metrics.cache_write_tokens += inv.cache_write_tokens
        metrics.uncached_input_tokens += inv.uncached_input_tokens
        blob = serialize(layers.all_items())
        metrics.needles_present += _needle_hit(blob, turn.needles)
        metrics.needles_total += len(turn.needles)
        metrics.relevance_sum += sum(i.score for i in layers.l1) + sum(
            i.score for i in layers.l2 if i.id != "query"
        )
        l1_ids = tuple(i.id for i in layers.l1)
        if strategy != "suffix_rag":
            if prev_l1 or l1_ids:
                if metrics.turns > 0:
                    churn_acc += sequence_churn(prev_l1, l1_ids)
                    churn_n += 1
            prev_l1 = l1_ids
        metrics.turns += 1
    if strategy == "suffix_rag":
        metrics.l1_churn = None
    elif churn_n:
        metrics.l1_churn = churn_acc / churn_n
    else:
        metrics.l1_churn = 0.0
    return metrics


def run_bench(
    *,
    turns: int = 15,
    budget: int = 4000,
    prices: PriceBook,
    count_tokens: TokenCounter | object | None = None,
    usd_per_score_point: float = 0.02,
    trace: list[Turn] | None = None,
) -> dict[str, Any]:
    counter = resolve_counter(count_tokens)
    data = trace if trace is not None else synthetic_trace(turns)
    rows = [
        run_strategy(name, data, prices, counter, budget, usd_per_score_point)
        for name in ("sticky", "greedy_repack", "suffix_rag")
    ]
    sticky = rows[0]
    greedy = rows[1]
    suffix = rows[2]
    docs = _doc_candidates(data[0]) if data else ()
    doc_n = len(docs)
    doc_tokens = sum(c.tokens if c.tokens is not None else counter.count(c.text) for c in docs)
    return {
        "turns": len(data),
        "budget": budget,
        "provider": prices.provider,
        "model": prices.model,
        "prices_source_date": prices.source_date,
        "token_count_is_estimate": counter.is_estimate,
        "doc_candidates": doc_n,
        "doc_tokens": doc_tokens,
        "strategies": [m.as_dict() for m in rows],
        "falsifier": _falsifier(sticky, suffix, prices, greedy),
    }
