from stickypack.packer import StickyPacker
from stickypack.prices import AnthropicPrices
from stickypack.types import Candidate


def _cands(n: int = 8) -> list[Candidate]:
    return [Candidate(id=f"c{i}", text=f"chunk-{i}-" * 80, score=1.0 - i * 0.05) for i in range(n)]


def test_frozen_order_across_turns() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    packer = StickyPacker(budget=8000, prices=prices, system="sys-" * 200)
    r1 = packer.step(_cands(), query="return window?")
    order1 = tuple(i.id for i in r1.layers.l1)
    assert order1
    hash1 = r1.prefix_hash
    jittered = [
        Candidate(id=c.id, text=c.text, score=c.score + (0.01 if i % 2 else -0.01))
        for i, c in enumerate(_cands())
    ]
    r2 = packer.step(jittered, query="opened box?")
    order2 = tuple(i.id for i in r2.layers.l1)
    assert order2 == order1
    assert r2.prefix_hash == hash1
    assert r2.decision == "hold"
    assert r2.shuffle_cost_usd == 0.0


def test_budget_respected() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    packer = StickyPacker(budget=500, prices=prices)
    r = packer.step(_cands(12), query="q")
    assert r.layers.token_total() <= 500


def test_explain_mentions_dollars() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    packer = StickyPacker(budget=8000, prices=prices, system="S" * 400)
    packer.step(_cands(), query="q1")
    r2 = packer.step(_cands(), query="q2")
    text = r2.explain()
    assert "cache cost $" in text or "gain $" in text


def test_below_floor_predicts_no_cache() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    packer = StickyPacker(budget=8000, prices=prices, system="sys")
    r = packer.step([Candidate(id="a", text="short", score=1.0)], query="q")
    assert not r.l1_cached
    assert r.predicted_cache_read_tokens == 0
    assert r.predicted_cache_write_tokens == 0


def test_l1_cached_uses_cumulative_prefix() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    # L0 alone clears the 1024-token floor; L1 is a few tokens.
    packer = StickyPacker(budget=8000, prices=prices, system="S" * 4200)
    r = packer.step([Candidate(id="a", text="tiny", score=1.0)], query="q")
    assert sum(i.tokens for i in r.layers.l1) < prices.min_cacheable_tokens
    assert r.l1_cached


def test_rebuild_when_relevance_gain_beats_cache() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    packer = StickyPacker(budget=8000, prices=prices, system="S" * 400)
    weak = [Candidate(id=f"w{i}", text=("W" * 200) + str(i), score=0.01) for i in range(8)]
    first = packer.step(weak, query="q1")
    assert first.decision == "fill"
    strong = [Candidate(id=f"s{i}", text=("S" * 200) + str(i), score=10.0) for i in range(8)]
    second = packer.step(strong, query="q2")
    assert second.decision == "rebuild"
    assert second.evicted_ids
    assert set(second.held_ids) == {f"s{i}" for i in range(8)}
