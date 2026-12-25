"""Opt-in live provider calls. Never imported by CI bench."""

from __future__ import annotations

import os
import time
from typing import Any

from stickypack.adapters.anthropic import to_anthropic
from stickypack.adapters.openai import to_openai
from stickypack.adapters.openai_compat import GROQ_BASE_URL, NIM_INTEGRATE_URL, OLLAMA_BASE_URL
from stickypack.prices import PriceBook
from stickypack.types import Layers, StepResult


def _cache_fields_from_usage(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {"cache_fields": "absent", "cache_read_tokens": None, "cache_write_tokens": None}
    data = usage if isinstance(usage, dict) else getattr(usage, "model_dump", lambda: {})()
    if not data and usage is not None:
        data = {
            k: getattr(usage, k)
            for k in dir(usage)
            if not k.startswith("_") and not callable(getattr(usage, k, None))
        }
    read = data.get("cache_read_input_tokens") or data.get("cached_tokens")
    write = data.get("cache_creation_input_tokens")
    details = data.get("prompt_tokens_details") or {}
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        read = details["cached_tokens"]
    elif hasattr(details, "cached_tokens"):
        read = details.cached_tokens
    present = read is not None or write is not None
    return {
        "cache_fields": "present" if present else "absent",
        "cache_read_tokens": read,
        "cache_write_tokens": write,
        "raw_usage": {
            k: data[k]
            for k in data
            if k
            in (
                "input_tokens",
                "output_tokens",
                "prompt_tokens",
                "completion_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
                "prompt_tokens_details",
            )
        },
    }


def compare_cache_prediction(
    predicted_read: int,
    predicted_write: int,
    parsed: dict[str, Any],
) -> dict[str, Any]:
    """Compare token-prefix predictions to provider usage fields.

    Anthropic/OpenAI bill a token-prefix match. ``cache_control`` breakpoints
    mark snapshots; they are not a separate billing unit. When usage fields
    are absent the deltas are left null instead of inventing a discount.
    """
    actual_read = parsed.get("cache_read_tokens")
    actual_write = parsed.get("cache_write_tokens")
    read_delta = None
    write_delta = None
    if isinstance(actual_read, int | float):
        read_delta = int(actual_read) - predicted_read
    if isinstance(actual_write, int | float):
        write_delta = int(actual_write) - predicted_write
    return {
        "predicted_cache_read": predicted_read,
        "predicted_cache_write": predicted_write,
        "actual_cache_read": actual_read,
        "actual_cache_write": actual_write,
        "read_delta": read_delta,
        "write_delta": write_delta,
        "prefix_model": "token_prefix_match",
    }


def live_complete(
    result: StepResult,
    prices: PriceBook,
    *,
    provider: str,
    base_url: str | None = None,
    max_tokens: int = 32,
) -> dict[str, Any]:
    """Send one packed turn to a live API. Requires env keys. Never call from CI."""
    layers = result.layers
    t0 = time.perf_counter()
    if provider == "anthropic":
        return _live_anthropic(layers, result, prices, max_tokens, t0)
    return _live_openai_family(layers, result, prices, provider, base_url, max_tokens, t0)


def _live_anthropic(
    layers: Layers,
    result: StepResult,
    prices: PriceBook,
    max_tokens: int,
    t0: float,
) -> dict[str, Any]:
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError("pip install stickypack[anthropic]") from exc
    client = anthropic.Anthropic()
    payload = to_anthropic(
        layers,
        l1_cached=result.l1_cached,
        min_cacheable_tokens=prices.min_cacheable_tokens,
        max_breakpoints=prices.max_breakpoints,
    )
    resp = client.messages.create(
        model=prices.model,
        max_tokens=max_tokens,
        **payload,
    )
    ttft_ms = (time.perf_counter() - t0) * 1000
    usage = getattr(resp, "usage", None)
    parsed = _cache_fields_from_usage(usage)
    compared = compare_cache_prediction(
        result.predicted_cache_read_tokens,
        result.predicted_cache_write_tokens,
        parsed,
    )
    return {
        "provider": "anthropic",
        "ttft_ms": round(ttft_ms, 2),
        **parsed,
        **compared,
    }


def _live_openai_family(
    layers: Layers,
    result: StepResult,
    prices: PriceBook,
    provider: str,
    base_url: str | None,
    max_tokens: int,
    t0: float,
) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("pip install stickypack[openai]") from exc
    url = base_url or prices.base_url
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if provider == "groq":
        url = url or GROQ_BASE_URL
        api_key = os.environ.get("GROQ_API_KEY", api_key)
    elif provider == "nim":
        url = url or prices.base_url or NIM_INTEGRATE_URL
        api_key = os.environ.get("NVIDIA_API_KEY", api_key)
    elif provider == "ollama":
        url = url or prices.base_url or OLLAMA_BASE_URL
        api_key = os.environ.get("OLLAMA_API_KEY", "ollama")
    kwargs: dict[str, Any] = {}
    if url:
        kwargs["base_url"] = url
    if api_key:
        kwargs["api_key"] = api_key
    client = OpenAI(**kwargs)
    payload = to_openai(layers)
    resp = client.chat.completions.create(
        model=prices.model,
        max_tokens=max_tokens,
        **payload,
    )
    ttft_ms = (time.perf_counter() - t0) * 1000
    usage = getattr(resp, "usage", None)
    parsed = _cache_fields_from_usage(usage)
    compared = compare_cache_prediction(
        result.predicted_cache_read_tokens,
        result.predicted_cache_write_tokens,
        parsed,
    )
    return {
        "provider": provider,
        "base_url": url,
        "ttft_ms": round(ttft_ms, 2),
        **parsed,
        **compared,
    }
