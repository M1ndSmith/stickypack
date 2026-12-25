"""After a stable L1, a reshuffle with a tiny score bump should fail the dollar gate."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _policy import Q1, SCORES_T1, SYSTEM, TOOLS, candidates
from stickypack import AnthropicPrices, PackedItem, StickyPacker
from stickypack.gate import dollar_gate
from stickypack.tokens import CharEstimator


def main() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    counter = CharEstimator()
    packer = StickyPacker(
        budget=8000,
        prices=prices,
        count_tokens=counter,
        usd_per_score_point=0.0001,
        system=SYSTEM,
        tools=TOOLS,
    )
    result = packer.step(candidates(SCORES_T1), query=Q1)
    incumbent = result.layers.l1
    print("incumbent L1 order:", [i.id for i in incumbent])
    print()

    # Reverse order and add a 0.01 score bump — greedy would restack; the gate should not.
    proposed = tuple(
        PackedItem(id=item.id, text=item.text, score=item.score + 0.01, tokens=item.tokens)
        for item in reversed(incumbent)
    )
    print("proposed L1 order:", [i.id for i in proposed])
    gate = dollar_gate(
        incumbent,
        proposed,
        prices,
        counter,
        usd_per_score_point=0.0001,
    )
    print()
    print(f"decision      {gate.decision}")
    print(f"Δrelevance    {gate.delta_relevance:.4f}")
    print(f"gain_usd      ${gate.gain_usd:.6f}")
    print(f"broken_tokens {gate.broken_tokens}")
    print(f"cache_cost    ${gate.cache_cost_usd:.6f}")
    print()
    if gate.decision == "hold":
        print("Held. The write premium of breaking the prefix is larger than the score bump.")
    else:
        print("Unexpected: gate did not hold. Check usd_per_score_point / chunk sizes.")


if __name__ == "__main__":
    main()
