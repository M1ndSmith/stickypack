from pathlib import Path

from stickypack.bench.qasper import load_qasper_json
from stickypack.bench.runner import run_bench, run_strategy
from stickypack.cli import main
from stickypack.prices import AnthropicPrices
from stickypack.tokens import CharEstimator

FIXTURE = Path(__file__).parent / "fixtures" / "qasper_mini.json"


def test_qasper_converter_skips_unanswerable_and_floats() -> None:
    turns = load_qasper_json(FIXTURE, min_questions=2, max_papers=1, max_paragraphs=40)
    assert len(turns) == 2
    assert all(t.session == "paper_mini" for t in turns)
    ids = {c.id for t in turns for c in t.candidates}
    assert "p_abstract" in ids
    texts = [c.text for t in turns for c in t.candidates]
    assert all(not t.upper().startswith("FLOAT SELECTED") for t in texts)
    assert "What color is the dataset license?" not in [t.query for t in turns]
    assert turns[0].needles == ("Prompt caches bill a write premium when the prefix bytes change.",)


def test_qasper_run_bench_reports_three_strategies() -> None:
    turns = load_qasper_json(FIXTURE, min_questions=2, max_papers=1, max_paragraphs=40)
    report = run_bench(
        budget=8000,
        prices=AnthropicPrices("claude-sonnet-4-20250514"),
        usd_per_score_point=0.02,
        trace=turns,
    )
    names = [row["name"] for row in report["strategies"]]
    assert names == ["sticky", "greedy_repack", "suffix_rag"]
    assert report["turns"] == 2
    assert "falsifier" in report


def test_qasper_session_reset_runs_two_papers() -> None:
    turns = load_qasper_json(FIXTURE, min_questions=2, max_papers=2, max_paragraphs=40)
    assert [t.session for t in turns] == [
        "paper_mini",
        "paper_mini",
        "paper_two",
        "paper_two",
    ]
    metrics = run_strategy(
        "sticky",
        turns,
        AnthropicPrices("claude-sonnet-4-20250514"),
        CharEstimator(),
        8000,
        0.02,
    )
    assert metrics.turns == 4
    # Mini fixture prefixes sit under the 1024-token floor, so nothing is cached.
    assert metrics.cache_write_tokens == 0
    assert metrics.cache_read_tokens == 0


def test_cli_dataset_and_trace_conflict(capsys: object) -> None:
    code = main(["bench", "--dataset", "qasper", "--trace", "x.jsonl"])
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert code == 2
    assert "--dataset and --trace" in captured.err
