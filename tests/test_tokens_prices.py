import json
from importlib import resources

import pytest

from stickypack.bench.live import compare_cache_prediction
from stickypack.prices import AnthropicPrices, NimPrices, OllamaPrices, OpenAICompatPrices
from stickypack.tokens import CallableCounter, CharEstimator, resolve_counter


def test_char_estimator_is_estimate() -> None:
    c = CharEstimator()
    assert c.is_estimate
    assert c.count("abcd") == 1
    assert c.count("abcdefgh") == 2
    assert c.count("") == 0


def test_callable_wrapper() -> None:
    c = resolve_counter(lambda s: len(s))
    assert isinstance(c, CallableCounter)
    assert c.count("hey") == 3


def test_anthropic_prices_not_hardcoded_in_logic() -> None:
    book = AnthropicPrices("claude-sonnet-4-20250514")
    assert book.source_date
    assert book.source_url
    assert book.write_multiplier == 1.25
    assert book.read_multiplier == 0.1
    assert abs(book.write_per_token - book.input_per_token * 1.25) < 1e-12
    assert book.write_read_delta > 0


def test_published_rates_pinned() -> None:
    raw = json.loads(
        resources.files("stickypack").joinpath("prices.json").read_text(encoding="utf-8")
    )
    assert raw["source_date"] == "2026-08-22"
    assert "anthropic" in raw["sources"]
    sonnet = raw["providers"]["anthropic"]["models"]["claude-sonnet-4-20250514"]
    assert sonnet["input_per_mtok"] == 3.0
    assert sonnet["cache_write_multiplier"] == 1.25
    assert sonnet["cache_read_multiplier"] == 0.1
    assert sonnet["min_cacheable_tokens"] == 1024
    nim = raw["providers"]["nim"]
    assert nim["requires_override"] is True
    assert nim["models"]["meta/llama-3.1-70b-instruct"]["input_per_mtok"] == 0.0
    book = NimPrices()
    assert book.requires_override
    assert book.input_per_mtok == 0.0
    ollama = raw["providers"]["ollama"]
    assert ollama["base_url"] == "http://localhost:11434/v1"
    assert ollama["models"]["llama3.2"]["input_per_mtok"] == 0.0
    assert ollama["models"]["llama3.2"]["cache_mode"] == "engine_prefix"
    assert ollama["models"]["llama3.2"]["min_cacheable_tokens"] == 256
    assert "ollama" in raw["sources"]


def test_ollama_prices_any_model_tag() -> None:
    book = OllamaPrices()
    assert book.model == "llama3.2"
    assert book.input_per_mtok == 0.0
    assert book.cache_mode == "engine_prefix"
    assert book.base_url == "http://localhost:11434/v1"
    assert not book.requires_override
    tagged = OllamaPrices("qwen2.5", base_url="http://127.0.0.1:11434/v1")
    assert tagged.model == "qwen2.5"
    assert tagged.input_per_mtok == 0.0
    assert tagged.cache_mode == "engine_prefix"
    assert tagged.base_url == "http://127.0.0.1:11434/v1"


def test_generic_compat_requires_override() -> None:
    with pytest.raises(ValueError, match="input_per_mtok"):
        OpenAICompatPrices("my-local-model", vendor="generic")
    book = OpenAICompatPrices(
        "my-local-model",
        vendor="generic",
        override={"input_per_mtok": 1.25},
    )
    assert book.model == "my-local-model"
    assert book.input_per_mtok == 1.25
    assert book.cache_mode == "none"


def test_compare_cache_prediction_deltas() -> None:
    parsed = {
        "cache_fields": "present",
        "cache_read_tokens": 100,
        "cache_write_tokens": 20,
    }
    out = compare_cache_prediction(90, 25, parsed)
    assert out["read_delta"] == 10
    assert out["write_delta"] == -5
    absent = compare_cache_prediction(
        90, 25, {"cache_read_tokens": None, "cache_write_tokens": None}
    )
    assert absent["read_delta"] is None
    assert absent["prefix_model"] == "token_prefix_match"
