"""Price books are data, never hardcoded rates in logic."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from typing import Any, cast

from stickypack.types import CacheMode

_DEFAULT_JSON = "prices.json"


@dataclass(frozen=True, slots=True)
class PriceBook:
    provider: str
    model: str
    vendor: str
    source_date: str
    input_per_mtok: float
    output_per_mtok: float
    write_multiplier: float
    read_multiplier: float
    min_cacheable_tokens: int
    max_breakpoints: int
    cache_mode: CacheMode
    ttl: str | None = None
    base_url: str | None = None
    latency_usd_per_token: float = 0.0
    requires_override: bool = False
    source_url: str | None = None

    @property
    def input_per_token(self) -> float:
        return self.input_per_mtok / 1_000_000

    @property
    def write_per_token(self) -> float:
        if self.cache_mode == "engine_prefix" and self.latency_usd_per_token:
            return self.input_per_token + self.latency_usd_per_token
        return self.input_per_token * self.write_multiplier

    @property
    def read_per_token(self) -> float:
        if self.cache_mode == "none":
            return self.input_per_token
        if self.cache_mode == "engine_prefix" and self.latency_usd_per_token:
            return self.input_per_token
        return self.input_per_token * self.read_multiplier

    @property
    def write_read_delta(self) -> float:
        return max(0.0, self.write_per_token - self.read_per_token)

    def with_override(self, **kwargs: Any) -> PriceBook:
        return replace(self, **kwargs)


def _load_raw(path: Path | None = None) -> dict[str, Any]:
    if path is not None:
        return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    data = resources.files("stickypack").joinpath(_DEFAULT_JSON).read_text(encoding="utf-8")
    return cast(dict[str, Any], json.loads(data))


def load_price_book(
    provider: str,
    model: str,
    *,
    ttl: str | None = None,
    path: Path | None = None,
    override: Mapping[str, Any] | None = None,
    base_url: str | None = None,
    vendor: str | None = None,
) -> PriceBook:
    raw = _load_raw(path)
    source_date = str(raw.get("source_date", "unknown"))
    sources = raw.get("sources", {})
    providers = raw["providers"]
    if provider not in providers:
        known = ", ".join(sorted(providers))
        raise KeyError(f"unknown provider {provider!r}; known: {known}")
    block = providers[provider]
    models: dict[str, Any] = block["models"]
    if model not in models:
        known = ", ".join(sorted(models))
        raise KeyError(f"unknown model {model!r} for {provider}; known: {known}")
    entry = dict(models[model])
    if override:
        entry.update(dict(override))
    cache_mode = str(entry.get("cache_mode", block.get("default_cache_mode", "billed_prefix")))
    if cache_mode not in ("billed_prefix", "engine_prefix", "none"):
        raise ValueError(f"invalid cache_mode {cache_mode!r}")
    ttl_value = ttl or entry.get("ttl")
    write_multiplier = float(entry.get("cache_write_multiplier", 1.0))
    if provider == "anthropic" and ttl_value == "1h":
        write_multiplier = 2.0
    book = PriceBook(
        provider=provider,
        model=model,
        vendor=vendor or provider,
        source_date=source_date,
        input_per_mtok=float(entry["input_per_mtok"]),
        output_per_mtok=float(entry.get("output_per_mtok", 0.0)),
        write_multiplier=write_multiplier,
        read_multiplier=float(entry.get("cache_read_multiplier", 1.0)),
        min_cacheable_tokens=int(entry.get("min_cacheable_tokens", 1024)),
        max_breakpoints=int(entry.get("max_breakpoints", 1)),
        cache_mode=cache_mode,  # type: ignore[arg-type]
        ttl=ttl_value,
        base_url=base_url or block.get("base_url"),
        latency_usd_per_token=float(entry.get("latency_usd_per_token", 0.0)),
        requires_override=bool(block.get("requires_override", False)),
        source_url=entry.get("source_url") or sources.get(provider),
    )
    return book


def AnthropicPrices(model: str, ttl: str = "5m", **kwargs: Any) -> PriceBook:
    return load_price_book("anthropic", model, ttl=ttl, **kwargs)


def OpenAIPrices(model: str, **kwargs: Any) -> PriceBook:
    return load_price_book("openai", model, **kwargs)


def OpenAICompatPrices(
    model: str,
    vendor: str = "generic",
    *,
    base_url: str | None = None,
    **kwargs: Any,
) -> PriceBook:
    if vendor == "generic":
        override = dict(kwargs.pop("override", {}) or {})
        if "input_per_mtok" not in override:
            raise ValueError(
                "generic OpenAI-compat rates are deployment-specific; "
                "pass override={'input_per_mtok': ...}"
            )
        override.setdefault("cache_mode", "none")
        template = model if model in ("gpt-4o", "gpt-4o-mini") else "gpt-4o"
        return load_price_book(
            "openai",
            template,
            vendor="generic",
            base_url=base_url,
            override=override,
            **kwargs,
        ).with_override(
            model=model,
            vendor="generic",
            cache_mode=str(override.get("cache_mode", "none")),
            base_url=base_url,
        )
    if vendor not in ("groq", "nim", "openai", "ollama"):
        raise ValueError(
            f"unknown OpenAI-compat vendor {vendor!r}; "
            "use groq, nim, ollama, openai, or generic with override={'input_per_mtok': ...}"
        )
    if vendor == "ollama":
        template = "llama3.2"
        book = load_price_book(
            "ollama",
            template,
            vendor="ollama",
            base_url=base_url,
            **kwargs,
        )
        if model != template:
            return book.with_override(model=model)
        return book
    return load_price_book(vendor, model, vendor=vendor, base_url=base_url, **kwargs)


def GroqPrices(model: str = "llama-3.3-70b-versatile", **kwargs: Any) -> PriceBook:
    return OpenAICompatPrices(model, vendor="groq", **kwargs)


def NimPrices(
    model: str = "meta/llama-3.1-70b-instruct",
    *,
    base_url: str | None = None,
    **kwargs: Any,
) -> PriceBook:
    return OpenAICompatPrices(model, vendor="nim", base_url=base_url, **kwargs)


def OllamaPrices(
    model: str = "llama3.2",
    *,
    base_url: str | None = None,
    **kwargs: Any,
) -> PriceBook:
    return OpenAICompatPrices(model, vendor="ollama", base_url=base_url, **kwargs)
