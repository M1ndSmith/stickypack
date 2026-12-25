from stickypack.gate import dollar_gate, is_append_only
from stickypack.prices import AnthropicPrices
from stickypack.tokens import CharEstimator
from stickypack.types import PackedItem


def _p(i: str, text: str, score: float) -> PackedItem:
    c = CharEstimator()
    return PackedItem(id=i, text=text, score=score, tokens=c.count(text))


def test_append_only_detected() -> None:
    a = _p("a", "aaaa" * 20, 1.0)
    b = _p("b", "bbbb" * 20, 1.0)
    c = _p("c", "cccc" * 20, 1.0)
    assert is_append_only((a, b), (a, b, c))
    assert not is_append_only((a, b), (a, c, b))


def test_hold_when_tiny_gain_big_break() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    counter = CharEstimator()
    inc = (
        _p("a", "A" * 800, 1.00),
        _p("b", "B" * 800, 0.90),
        _p("c", "C" * 800, 0.80),
    )
    # reshuffle order + tiny score bump — huge prefix break
    prop = (
        _p("c", "C" * 800, 0.81),
        _p("a", "A" * 800, 1.01),
        _p("b", "B" * 800, 0.91),
    )
    g = dollar_gate(inc, prop, prices, counter, usd_per_score_point=0.0001)
    assert g.decision == "hold"
    assert g.cache_cost_usd > g.gain_usd


def test_rebuild_when_gain_beats_cache_cost() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    counter = CharEstimator()
    inc = (
        _p("a", "A" * 800, 0.10),
        _p("b", "B" * 800, 0.10),
    )
    prop = (
        _p("x", "X" * 800, 5.0),
        _p("y", "Y" * 800, 5.0),
    )
    g = dollar_gate(inc, prop, prices, counter, usd_per_score_point=0.02)
    assert g.decision == "rebuild"
    assert g.gain_usd > g.cache_cost_usd
