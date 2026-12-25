from stickypack.bench.simulator import CacheSimulator
from stickypack.prefix import matched_prefix_tokens, prefix_cache_split
from stickypack.prices import AnthropicPrices
from stickypack.tokens import CharEstimator


def test_simulator_below_floor_is_uncached() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    sim = CacheSimulator(prices=prices, counter=CharEstimator())
    inv = sim.charge("hello", "question")
    assert inv.cacheable is False
    assert inv.cache_read_tokens == 0
    assert inv.cache_write_tokens == 0
    assert inv.uncached_input_tokens == CharEstimator().count("hello") + CharEstimator().count(
        "question"
    )


def test_simulator_above_floor_second_turn_is_read() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    sim = CacheSimulator(prices=prices, counter=CharEstimator())
    big = "x" * 5000
    inv1 = sim.charge(big, "q1")
    assert inv1.cacheable
    assert inv1.cache_write_tokens > 0
    assert inv1.cache_read_tokens == 0
    inv2 = sim.charge(big, "q2")
    assert inv2.cacheable
    assert inv2.cache_read_tokens > 0
    assert inv2.cache_write_tokens == 0


def test_uncached_prefix_does_not_create_phantom_read() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    sim = CacheSimulator(prices=prices, counter=CharEstimator())
    small = "y" * 100
    first = sim.charge(small, "q1")
    assert first.cacheable is False
    big = small + ("z" * 5000)
    second = sim.charge(big, "q2")
    assert second.cacheable
    assert second.cache_read_tokens == 0
    assert second.cache_write_tokens == CharEstimator().count(big)


def test_matched_prefix_does_not_credit_partial_token() -> None:
    counter = CharEstimator()
    # 6-char LCP → 1 full estimated token (4 chars), not ceil(6/4)=2.
    assert matched_prefix_tokens("abcdefZZ", "abcdefYY", counter) == 1
    read, write = prefix_cache_split("abcdefZZ", "abcdefYY", counter)
    assert read == 1
    assert write == max(0, counter.count("abcdefYY") - 1)
