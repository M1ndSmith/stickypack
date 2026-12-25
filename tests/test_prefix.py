from hypothesis import given, settings
from hypothesis import strategies as st

from stickypack.prefix import (
    divergence_tokens,
    longest_common_prefix_len,
    prefix_hash,
    serialize,
)
from stickypack.tokens import CharEstimator
from stickypack.types import PackedItem


def _item(i: str, text: str) -> PackedItem:
    return PackedItem(id=i, text=text, score=1.0, tokens=CharEstimator().count(text))


def test_hash_stable() -> None:
    items = (_item("a", "hello"), _item("b", "world"))
    s = serialize(items)
    assert prefix_hash(s) == prefix_hash(serialize(items))


def test_head_eviction_breaks_more_than_tail() -> None:
    counter = CharEstimator()
    a = _item("a", "AAA" * 40)
    b = _item("b", "BBB" * 40)
    c = _item("c", "CCC" * 40)
    full = serialize((a, b, c))
    drop_head = serialize((b, c))
    drop_tail = serialize((a, b))
    head_cost = divergence_tokens(full, drop_head, counter)
    tail_cost = divergence_tokens(full, drop_tail, counter)
    assert head_cost > tail_cost


@given(st.text(max_size=40), st.text(max_size=40))
@settings(max_examples=40)
def test_lcp_is_prefix(a: str, b: str) -> None:
    n = longest_common_prefix_len(a, b)
    assert a[:n] == b[:n]
