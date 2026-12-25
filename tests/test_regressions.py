import random

import pytest

from stickypack.bench.baselines import suffix_rag
from stickypack.bench.runner import run_bench, run_strategy
from stickypack.bench.traces import POLICY_CHUNKS, synthetic_trace, topic_shift_trace
from stickypack.cli import main
from stickypack.knapsack import KnapsackItem, knapsack, knapsack_dp
from stickypack.packer import StickyPacker
from stickypack.prices import AnthropicPrices
from stickypack.tokens import CharEstimator
from stickypack.types import Candidate


def _prices() -> AnthropicPrices:
    return AnthropicPrices("claude-sonnet-4-20250514")


def test_shuffle_stable_prefix_hash() -> None:
    prices = _prices()
    cands = [
        Candidate(id=f"c{i}", text=f"chunk-{i}-" * 80, score=1.0 - i * 0.05) for i in range(8)
    ]
    hashes = set()
    orders = set()
    for seed in range(5):
        shuffled = list(cands)
        random.Random(seed).shuffle(shuffled)
        packer = StickyPacker(budget=8000, prices=prices, system="sys-" * 200)
        result = packer.step(shuffled, query="return window?")
        hashes.add(result.prefix_hash)
        orders.add(tuple(item.id for item in result.layers.l1))
    assert len(hashes) == 1
    assert len(orders) == 1


def test_held_l1_refits_when_query_grows() -> None:
    prices = _prices()
    packer = StickyPacker(budget=4000, prices=prices, system="sys")
    docs = [
        Candidate(id=f"c{i}", text=("policy text " * 40) + str(i), score=1.0 - i * 0.01)
        for i in range(20)
    ]
    first = packer.step(docs, query="short?")
    assert first.layers.token_total() <= 4000
    long_query = "why " * 400
    second = packer.step(docs, query=long_query)
    assert second.layers.token_total() <= 4000


def test_l0_plus_query_over_budget_raises() -> None:
    prices = _prices()
    packer = StickyPacker(budget=5, prices=prices, system="You are a returns-policy assistant.")
    with pytest.raises(ValueError, match="exceeds the token budget"):
        packer.step([], query="what is the return window for opened boxes?")


def test_duplicate_ids_keep_higher_score() -> None:
    prices = _prices()
    packer = StickyPacker(budget=8000, prices=prices)
    result = packer.step(
        [
            Candidate(id="dup", text="low score copy " * 40, score=0.1),
            Candidate(id="dup", text="high score copy " * 40, score=0.9),
            Candidate(id="other", text="other chunk " * 40, score=0.5),
        ],
        query="q",
    )
    ids = [item.id for item in result.layers.l1]
    assert ids.count("dup") == 1
    kept = next(item for item in result.layers.l1 if item.id == "dup")
    assert kept.score == 0.9
    assert "high score copy" in kept.text


def test_current_scores_used_by_gate() -> None:
    prices = _prices()
    packer = StickyPacker(budget=400, prices=prices, system="S" * 40, usd_per_score_point=0.02)
    first_docs = [
        Candidate(id=f"a{i}", text=("A" * 200) + str(i), score=5.0) for i in range(6)
    ]
    packer.step(first_docs, query="q1")
    stale_scores = tuple(item.score for item in packer._l1)
    dropped = [
        Candidate(id=f"a{i}", text=("A" * 200) + str(i), score=0.01) for i in range(6)
    ]
    newcomers = [
        Candidate(id=f"b{i}", text=("B" * 200) + str(i), score=4.0) for i in range(6)
    ]
    second = packer.step(dropped + newcomers, query="q2")
    assert stale_scores
    assert all(score == 5.0 for score in stale_scores)
    assert second.decision == "rebuild"
    assert set(second.held_ids) <= {f"b{i}" for i in range(6)}
    assert second.held_ids


def test_zero_token_items_are_selected() -> None:
    items = [
        KnapsackItem(0, 10.0, 0),
        KnapsackItem(1, 3.0, 5),
    ]
    assert 0 in knapsack_dp(items, 5)
    assert 0 in knapsack(items, 5)
    packer = StickyPacker(budget=8000, prices=_prices())
    result = packer.step(
        [
            Candidate(id="free", text="", score=10.0, tokens=0),
            Candidate(id="paid", text="paid chunk " * 40, score=1.0),
        ],
        query="q",
    )
    assert "free" in {item.id for item in result.layers.l1}


def test_exact_dp_at_budget_4000() -> None:
    items = [
        KnapsackItem(0, 10.0, 2500),
        KnapsackItem(1, 6.0, 1500),
        KnapsackItem(2, 6.0, 1500),
        KnapsackItem(3, 5.0, 1000),
    ]
    chosen = set(knapsack_dp(items, 4000))
    value = sum(items[i].value for i in chosen)
    weight = sum(items[i].weight for i in chosen)
    assert weight <= 4000
    # Exact optimum is items 1+2+3 = 17, not the single 10-value item.
    assert value == 17.0
    assert chosen == {1, 2, 3}


def test_cli_bad_args_exit_2(capsys: object) -> None:
    cases = [
        ["bench", "--budget", "-5"],
        ["bench", "--budget", "0"],
        ["bench", "--turns", "0"],
        ["bench", "--turns", "30"],
        ["bench", "--trace", "missing-trace.jsonl"],
        ["bench", "--model", "not-a-real-model"],
    ]
    for argv in cases:
        code = main(argv)
        captured = capsys.readouterr()  # type: ignore[attr-defined]
        assert code == 2, argv
        assert captured.err.startswith("error:")
        assert "Traceback" not in captured.err


def test_cli_malformed_trace_exit_2(tmp_path, capsys: object) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    code = main(["bench", "--trace", str(path)])
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert code == 2
    assert captured.err.startswith("error:")


def test_ttl_1h_uses_double_write_rate() -> None:
    five = AnthropicPrices("claude-sonnet-4-20250514", ttl="5m")
    hour = AnthropicPrices("claude-sonnet-4-20250514", ttl="1h")
    assert five.write_multiplier == 1.25
    assert hour.write_multiplier == 2.0
    assert hour.ttl == "1h"


def test_suffix_rag_ranks_by_score() -> None:
    counter = CharEstimator()
    docs = [
        Candidate(id="low", text="low " * 40, score=0.1),
        Candidate(id="high", text="high " * 40, score=0.9),
        Candidate(id="mid", text="mid " * 40, score=0.5),
    ]
    layers = suffix_rag((), docs, "q", budget=80, counter=counter)
    ids = [item.id for item in layers.l2 if item.id != "query"]
    assert ids[0] == "high"


def test_synthetic_scores_have_no_needle_boost() -> None:
    from stickypack.bench.traces import _score

    turns = synthetic_trace(1)
    needle_chunk = next(c for c in turns[0].candidates if c.id == "c1")
    query = turns[0].query
    scored = _score(query, needle_chunk.text, 0, 1)
    without_needle = needle_chunk.text.replace("NEEDLE_RETURN_WINDOW_30_DAYS", "").strip()
    scored_plain = _score(query, without_needle, 0, 1)
    assert needle_chunk.score == scored
    assert abs(scored - scored_plain) < 0.05


def test_topic_shift_trace_changes_needles() -> None:
    turns = topic_shift_trace()
    assert len(turns) == 8
    assert turns[0].needles != turns[3].needles
    report = run_bench(
        budget=4000,
        prices=_prices(),
        usd_per_score_point=0.02,
        trace=turns,
    )
    names = [row["name"] for row in report["strategies"]]
    assert names == ["sticky", "greedy_repack", "suffix_rag"]
    assert "sticky_quality_at_least_greedy" in report["falsifier"]


def test_falsifier_requires_greedy_recall() -> None:
    report = run_bench(
        turns=15,
        budget=4000,
        prices=_prices(),
        usd_per_score_point=0.02,
    )
    fals = report["falsifier"]
    sticky = next(row for row in report["strategies"] if row["name"] == "sticky")
    greedy = next(row for row in report["strategies"] if row["name"] == "greedy_repack")
    suffix = next(row for row in report["strategies"] if row["name"] == "suffix_rag")
    assert fals["sticky_quality_at_least_suffix"] == (
        sticky["answer_in_context"] >= suffix["answer_in_context"]
    )
    assert fals["sticky_quality_at_least_greedy"] == (
        sticky["answer_in_context"] >= greedy["answer_in_context"]
    )
    if fals["verdict"] == "pass":
        assert sticky["answer_in_context"] >= greedy["answer_in_context"]
        assert sticky["answer_in_context"] >= suffix["answer_in_context"]


def test_headline_is_not_the_stale_score_pass() -> None:
    prices = _prices()
    sticky = run_strategy(
        "sticky",
        synthetic_trace(15),
        prices,
        CharEstimator(),
        4000,
        0.02,
    )
    # The old stale-score headline was $0.043346. Current scores must not reproduce it.
    assert sticky.cost_usd > 0.10
    report = run_bench(turns=15, budget=4000, prices=prices, usd_per_score_point=0.02)
    assert report["falsifier"]["verdict"] == "fail"


def test_policy_chunk_count_unchanged() -> None:
    assert len(POLICY_CHUNKS) == 60
