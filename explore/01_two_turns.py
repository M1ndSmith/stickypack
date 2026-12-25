"""Turn 1 packs L1. Turn 2 should hold it — same prefix_hash."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _policy import Q1, Q2, SCORES_T1, SCORES_T2, SYSTEM, TOOLS, candidates
from stickypack import AnthropicPrices, StickyPacker


def _show(label: str, result: object) -> None:
    layers = result.layers  # type: ignore[attr-defined]
    print(f"=== {label}  decision={result.decision} ===")  # type: ignore[attr-defined]
    print("L0", [i.id for i in layers.l0])
    print("L1", [i.id for i in layers.l1])
    print("L2", [i.id for i in layers.l2])
    print("prefix_hash", result.prefix_hash)  # type: ignore[attr-defined]
    print()
    print(result.explain())  # type: ignore[attr-defined]
    print()


def main() -> None:
    packer = StickyPacker(
        budget=8000,
        prices=AnthropicPrices("claude-sonnet-4-20250514"),
        usd_per_score_point=0.0001,
        system=SYSTEM,
        tools=TOOLS,
    )
    r1 = packer.step(candidates(SCORES_T1), query=Q1)
    _show("turn 1 — return window", r1)
    r2 = packer.step(candidates(SCORES_T2), query=Q2)
    _show("turn 2 — opened box", r2)
    same = r1.prefix_hash == r2.prefix_hash
    print(f"L1 held (prefix_hash unchanged): {same}")
    print(f"turn 2 decision: {r2.decision}")


if __name__ == "__main__":
    main()
