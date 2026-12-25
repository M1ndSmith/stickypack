from itertools import combinations

from hypothesis import given, settings
from hypothesis import strategies as st

from stickypack.knapsack import KnapsackItem, knapsack, knapsack_dp


def brute(items: list[KnapsackItem], budget: int) -> float:
    best = 0.0
    n = len(items)
    for r in range(n + 1):
        for combo in combinations(items, r):
            w = sum(i.weight for i in combo)
            if 0 <= w <= budget:
                best = max(best, sum(i.value for i in combo))
    return best


def test_never_exceeds_budget() -> None:
    items = [
        KnapsackItem(0, 3.0, 10),
        KnapsackItem(1, 4.0, 20),
        KnapsackItem(2, 5.0, 30),
        KnapsackItem(3, 8.0, 40),
    ]
    selected = set(knapsack(items, 50))
    total = sum(items[i].weight for i in selected)
    assert total <= 50


@given(
    st.lists(
        st.tuples(
            st.floats(min_value=0.1, max_value=10, allow_nan=False, allow_infinity=False),
            st.integers(min_value=1, max_value=12),
        ),
        min_size=1,
        max_size=8,
    ),
    st.integers(min_value=1, max_value=40),
)
@settings(max_examples=50)
def test_dp_matches_brute(pairs: list[tuple[float, int]], budget: int) -> None:
    items = [KnapsackItem(i, v, w) for i, (v, w) in enumerate(pairs)]
    idxs = knapsack_dp(items, budget)
    got = sum(items[i].value for i in idxs)
    weight = sum(items[i].weight for i in idxs)
    assert weight <= budget
    assert got == brute(items, budget) or abs(got - brute(items, budget)) < 1e-6
