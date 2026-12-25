from stickypack.bench.runner import (
    MIN_COST_REDUCTION,
    _doc_candidates,
    run_bench,
    run_strategy,
    sequence_churn,
)
from stickypack.bench.traces import synthetic_trace
from stickypack.cli import main
from stickypack.prices import AnthropicPrices, GroqPrices, NimPrices, OllamaPrices
from stickypack.tokens import CharEstimator


def test_bench_report_has_falsifier_fields() -> None:
    report = run_bench(
        turns=5,
        budget=4000,
        prices=AnthropicPrices("claude-sonnet-4-20250514"),
        usd_per_score_point=0.02,
    )
    fals = report["falsifier"]
    assert set(fals) >= {
        "sticky_beats_suffix_on_cost",
        "sticky_quality_at_least_suffix",
        "min_cost_reduction",
        "pass",
        "verdict",
    }
    assert fals["min_cost_reduction"] == MIN_COST_REDUCTION
    assert fals["verdict"] in ("pass", "fail")
    names = [row["name"] for row in report["strategies"]]
    assert names == ["sticky", "greedy_repack", "suffix_rag"]
    suffix = next(row for row in report["strategies"] if row["name"] == "suffix_rag")
    assert suffix["l1_churn"] is None
    assert report["doc_candidates"] > report["budget"] / 500


def test_groq_falsifier_is_not_applicable() -> None:
    report = run_bench(turns=3, budget=4000, prices=GroqPrices())
    assert report["falsifier"]["verdict"] == "not_applicable"
    assert report["falsifier"]["pass"] is None


def test_nim_without_override_is_not_applicable() -> None:
    report = run_bench(turns=2, budget=4000, prices=NimPrices())
    assert report["falsifier"]["verdict"] == "not_applicable"


def test_ollama_falsifier_is_not_applicable() -> None:
    report = run_bench(turns=2, budget=4000, prices=OllamaPrices())
    assert report["falsifier"]["verdict"] == "not_applicable"
    assert report["falsifier"]["pass"] is None
    assert report["falsifier"]["reason"] == "input_per_mtok=0; billed cache is not a lever"


def test_cli_explain(capsys: object) -> None:
    code = main(["explain", "--turn", "2", "--budget", "4000"])
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "decision=" in captured.out


def test_cli_bench_json_structure(capsys: object) -> None:
    code = main(["bench", "--turns", "3", "--json", "--budget", "4000"])
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "sticky" in captured.out
    assert "verdict" in captured.out
    assert code in (0, 1)


def test_cli_nim_requires_override(capsys: object) -> None:
    code = main(["bench", "--provider", "nim", "--turns", "1"])
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert code == 2
    assert "--override-input-per-mtok" in captured.err


def test_cli_ollama_exits_zero_without_override(capsys: object) -> None:
    code = main(["bench", "--provider", "ollama", "--turns", "1", "--json"])
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert code == 0
    assert "not_applicable" in captured.out


def test_synthetic_l1_clears_floor_and_budget_binds() -> None:
    prices = AnthropicPrices("claude-sonnet-4-20250514")
    counter = CharEstimator()
    turns = synthetic_trace(15)
    docs = _doc_candidates(turns[0])
    corpus = sum(counter.count(c.text) for c in docs)
    assert corpus > 4000
    sticky = run_strategy("sticky", turns, prices, counter, 4000, 0.02)
    assert sticky.cache_write_tokens >= prices.min_cacheable_tokens
    assert sticky.uncached_input_tokens > 0
    greedy = run_strategy("greedy_repack", turns, prices, counter, 4000, 0.02)
    assert greedy.l1_churn is not None and sticky.l1_churn is not None
    packed = sticky.cache_read_tokens + sticky.cache_write_tokens + sticky.uncached_input_tokens
    assert packed > 0


def test_sequence_churn_is_order_sensitive() -> None:
    ids = ("a", "b", "c")
    assert sequence_churn(ids, ids) == 0.0
    assert sequence_churn(ids, ("c", "b", "a")) > 0.0
    assert sequence_churn((), ()) == 0.0
