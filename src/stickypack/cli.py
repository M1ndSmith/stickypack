"""CLI: bench and explain. argparse only (zero required deps)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stickypack.bench.qasper import load_qasper
from stickypack.bench.runner import run_bench
from stickypack.bench.traces import QUERIES, SYSTEM, TOOLS, load_jsonl, synthetic_trace
from stickypack.packer import StickyPacker
from stickypack.prices import (
    AnthropicPrices,
    GroqPrices,
    NimPrices,
    OllamaPrices,
    OpenAICompatPrices,
    OpenAIPrices,
    PriceBook,
)

PROVIDERS = ("anthropic", "openai", "groq", "nim", "ollama", "openai-compat")


def _prices(args: argparse.Namespace) -> PriceBook:
    provider = args.provider
    override_in = args.override_input_per_mtok
    if provider == "anthropic":
        return AnthropicPrices(args.model or "claude-sonnet-4-20250514")
    if provider == "openai":
        return OpenAIPrices(args.model or "gpt-4o")
    if provider == "groq":
        return GroqPrices(args.model or "llama-3.3-70b-versatile")
    if provider == "nim":
        book = NimPrices(
            args.model or "meta/llama-3.1-70b-instruct",
            base_url=args.base_url,
        )
        if override_in is not None:
            return book.with_override(input_per_mtok=override_in)
        return book
    if provider == "ollama":
        book = OllamaPrices(args.model or "llama3.2", base_url=args.base_url)
        if override_in is not None:
            return book.with_override(input_per_mtok=override_in)
        return book
    if override_in is None:
        raise ValueError(
            "openai-compat requires --override-input-per-mtok (rates are deployment-specific)"
        )
    return OpenAICompatPrices(
        args.model or "gpt-4o",
        vendor="generic",
        base_url=args.base_url,
        override={"input_per_mtok": override_in},
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value)


def _require_rate_override(args: argparse.Namespace) -> int | None:
    if args.provider in ("nim", "openai-compat") and args.override_input_per_mtok is None:
        print(
            f"error: --provider {args.provider} requires --override-input-per-mtok "
            "(rates are deployment-specific)",
            file=sys.stderr,
        )
        return 2
    return None


def _print_table(report: dict[str, Any]) -> None:
    rows = report["strategies"]
    cols = (
        "name",
        "cost_usd",
        "cache_read_tokens",
        "cache_write_tokens",
        "answer_in_context",
        "l1_churn",
    )
    widths = {c: max(len(c), *(len(_fmt(r[c])) for r in rows)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(_fmt(r[c]).ljust(widths[c]) for c in cols))
    fals = report["falsifier"]
    print()
    verdict = fals.get("verdict", "fail" if not fals.get("pass") else "pass")
    extra = ""
    if fals.get("cost_reduction") is not None:
        extra += f" cost_reduction={fals['cost_reduction']}"
    if fals.get("reason"):
        extra += f" reason={fals['reason']}"
    print(
        "falsifier: sticky_beats_suffix_on_cost="
        f"{fals['sticky_beats_suffix_on_cost']} "
        f"quality_ok={fals['sticky_quality_at_least_suffix']} "
        f"verdict={verdict}{extra}"
    )


def _validate_budget(args: argparse.Namespace) -> int | None:
    if args.budget <= 0:
        print("error: --budget must be positive", file=sys.stderr)
        return 2
    return None


def cmd_bench(args: argparse.Namespace) -> int:
    missing = _require_rate_override(args)
    if missing is not None:
        return missing
    bad_budget = _validate_budget(args)
    if bad_budget is not None:
        return bad_budget
    if args.turns < 1:
        print("error: --turns must be >= 1", file=sys.stderr)
        return 2
    prices = _prices(args)
    if getattr(args, "dataset", None) and args.trace:
        print("error: --dataset and --trace cannot be used together", file=sys.stderr)
        return 2
    trace = None
    if args.trace:
        trace = load_jsonl(Path(args.trace))
    elif getattr(args, "dataset", None) == "qasper":
        try:
            trace = load_qasper(
                split=args.split,
                max_papers=args.papers,
                min_questions=args.min_questions,
                max_paragraphs=args.max_paragraphs,
            )
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.turns:
            trace = trace[: args.turns]
    elif args.turns > len(QUERIES):
        print(
            f"error: --turns {args.turns} exceeds the synthetic trace length {len(QUERIES)}",
            file=sys.stderr,
        )
        return 2
    report = run_bench(
        turns=args.turns,
        budget=args.budget,
        prices=prices,
        usd_per_score_point=args.usd_per_score_point,
        trace=trace,
    )
    if args.live:
        from stickypack.bench.live import live_complete

        turns = trace if trace is not None else synthetic_trace(min(args.turns, 3))
        packer = StickyPacker(
            budget=args.budget,
            prices=prices,
            usd_per_score_point=args.usd_per_score_point,
            system=SYSTEM,
            tools=TOOLS,
        )
        live_rows = []
        for turn in turns[:3]:
            result = packer.step(turn.candidates, query=turn.query)
            live_rows.append(
                live_complete(
                    result,
                    prices,
                    provider=args.provider if args.provider != "openai-compat" else "openai",
                    base_url=args.base_url,
                )
            )
        report["live"] = live_rows
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)
        if "live" in report:
            print(json.dumps(report["live"], indent=2))
    verdict = report["falsifier"].get("verdict")
    if verdict == "not_applicable":
        return 0
    return 0 if report["falsifier"]["pass"] else 1


def cmd_explain(args: argparse.Namespace) -> int:
    missing = _require_rate_override(args)
    if missing is not None:
        return missing
    bad_budget = _validate_budget(args)
    if bad_budget is not None:
        return bad_budget
    prices = _prices(args)
    turns = load_jsonl(Path(args.trace)) if args.trace else synthetic_trace(max(args.turn, 1))
    if args.turn < 1 or args.turn > len(turns):
        print(f"error: --turn {args.turn} out of range 1..{len(turns)}", file=sys.stderr)
        return 2
    packer = StickyPacker(
        budget=args.budget,
        prices=prices,
        usd_per_score_point=args.usd_per_score_point,
        system=SYSTEM,
        tools=TOOLS,
    )
    result = None
    for i, turn in enumerate(turns[: args.turn], start=1):
        result = packer.step(turn.candidates, query=turn.query)
        if i == args.turn:
            break
    assert result is not None
    if args.json:
        print(
            json.dumps(
                {
                    "decision": result.decision,
                    "prefix_hash": result.prefix_hash,
                    "predicted_cache_read_tokens": result.predicted_cache_read_tokens,
                    "predicted_cache_write_tokens": result.predicted_cache_write_tokens,
                    "shuffle_cost_usd": result.shuffle_cost_usd,
                    "held_ids": list(result.held_ids),
                    "evicted_ids": list(result.evicted_ids),
                    "appended_ids": list(result.appended_ids),
                    "l1_cached": result.l1_cached,
                    "explain": result.explain(),
                },
                indent=2,
            )
        )
    else:
        print(result.explain())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stickypack",
        description="Pack multi-turn LLM context under a billed prompt-cache constraint.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--budget", type=int, default=4000)
        sp.add_argument("--provider", choices=PROVIDERS, default="anthropic")
        sp.add_argument("--model", default=None)
        sp.add_argument("--base-url", dest="base_url", default=None)
        sp.add_argument("--usd-per-score-point", type=float, default=0.02)
        sp.add_argument("--trace", default=None, help="JSONL trace path")
        sp.add_argument("--json", action="store_true")
        sp.add_argument(
            "--override-input-per-mtok",
            type=float,
            default=None,
            help="Required for live NIM; optional otherwise.",
        )

    bench = sub.add_parser("bench", help="run sticky vs greedy_repack vs suffix_rag")
    add_common(bench)
    bench.add_argument("--turns", type=int, default=15)
    bench.add_argument("--live", action="store_true", help="call a real provider (needs API keys)")
    bench.add_argument(
        "--dataset",
        choices=("qasper",),
        default=None,
        help="named public corpus (downloads on first use; not used in CI)",
    )
    bench.add_argument("--split", default="dev", help="dataset split (Qasper: train, dev, test)")
    bench.add_argument("--papers", type=int, default=1, help="max Qasper papers after filters")
    bench.add_argument(
        "--min-questions",
        type=int,
        default=5,
        dest="min_questions",
        help="skip Qasper papers with fewer answerable questions",
    )
    bench.add_argument(
        "--max-paragraphs",
        type=int,
        default=40,
        dest="max_paragraphs",
        help="cap paragraphs per Qasper paper",
    )
    bench.set_defaults(func=cmd_bench)

    expl = sub.add_parser("explain", help="print dollar-gate explanation for one turn")
    add_common(expl)
    expl.add_argument("--turn", type=int, default=2)
    expl.set_defaults(func=cmd_explain)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
