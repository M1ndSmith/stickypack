from stickypack.knapsack import knapsack_dp


def test_empty() -> None:
    assert knapsack_dp([], 10) == ()
