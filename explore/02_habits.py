"""Same two queries through sticky, greedy restack, and suffix-RAG."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _policy import (
    Q1,
    Q2,
    SCORES_T1,
    SCORES_T2,
    SYSTEM,
    TOOLS,
    candidates,
    l0_candidates,
)
from stickypack import AnthropicPrices, StickyPacker
from stickypack.bench.baselines import greedy_repack, layers_prefix_suffix, suffix_rag
from stickypack.bench.simulator import CacheSimulator
from stickypack.tokens import CharEstimator


def _run_sticky(prices: object, counter: CharEstimator) -> tuple[float, int, int, int]:
    packer = StickyPacker(
        budget=8000,
        prices=prices,  # type: ignore[arg-type]
        count_tokens=counter,
        usd_per_score_point=0.0001,
        system=SYSTEM,
        tools=TOOLS,
    )
    sim = CacheSimulator(prices=prices, counter=counter)  # type: ignore[arg-type]
    cost = read = write = uncached = 0
    for scores, query in ((SCORES_T1, Q1), (SCORES_T2, Q2)):
        result = packer.step(candidates(scores), query=query)
        prefix, suffix = layers_prefix_suffix(result.layers)
        inv = sim.charge(prefix, suffix)
        cost += inv.cost_usd
        read += inv.cache_read_tokens
        write += inv.cache_write_tokens
        uncached += inv.uncached_input_tokens
        print(f"  sticky {query!r}: L1={[i.id for i in result.layers.l1]} hash={result.prefix_hash[:8]}")
    return cost, read, write, uncached


def _run_baseline(
    name: str,
    fn: object,
    prices: object,
    counter: CharEstimator,
) -> tuple[float, int, int, int]:
    sim = CacheSimulator(prices=prices, counter=counter)  # type: ignore[arg-type]
    l0 = l0_candidates()
    cost = read = write = uncached = 0
    for scores, query in ((SCORES_T1, Q1), (SCORES_T2, Q2)):
        layers = fn(l0, candidates(scores), query, 8000, counter)  # type: ignore[operator]
        prefix, suffix = layers_prefix_suffix(layers)
        inv = sim.charge(prefix, suffix)
        cost += inv.cost_usd
        read += inv.cache_read_tokens
        write += inv.cache_write_tokens
        uncached += inv.uncached_input_tokens
        print(f"  {name} {query!r}: L1={[i.id for i in layers.l1]} L2_docs={[i.id for i in layers.l2 if i.id != 'query']}")
    return cost, read, write, uncached


def main() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    counter = CharEstimator()
    print("Habit A restacks the board. Habit B never sets it. Sticky keeps mise en place.\n")
    rows = [
        ("sticky", *_run_sticky(prices, counter)),
        ("greedy_repack", *_run_baseline("greedy_repack", greedy_repack, prices, counter)),
        ("suffix_rag", *_run_baseline("suffix_rag", suffix_rag, prices, counter)),
    ]
    print()
    print(f"{'name':<16} {'cost_usd':>10} {'read':>8} {'write':>8} {'uncached':>10}")
    print("-" * 56)
    for name, cost, read, write, uncached in rows:
        print(f"{name:<16} {cost:10.6f} {read:8d} {write:8d} {uncached:10d}")


if __name__ == "__main__":
    main()
