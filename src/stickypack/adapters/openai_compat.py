"""One Chat Completions adapter for Groq, NVIDIA NIM, Ollama, and clones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from stickypack.adapters.openai import to_openai
from stickypack.types import CacheMode, Layers

Vendor = Literal["groq", "nim", "ollama", "generic"]

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
NIM_INTEGRATE_URL = "https://integrate.api.nvidia.com/v1"
OLLAMA_BASE_URL = "http://localhost:11434/v1"


@dataclass(frozen=True, slots=True)
class OpenAICompatAdapter:
    base_url: str
    vendor: Vendor = "generic"
    cache_mode: CacheMode = "none"

    def payload(self, layers: Layers) -> dict[str, Any]:
        return to_openai(layers)


def GroqAdapter(*, cache_mode: CacheMode = "none") -> OpenAICompatAdapter:
    return OpenAICompatAdapter(base_url=GROQ_BASE_URL, vendor="groq", cache_mode=cache_mode)


def NimAdapter(base_url: str, *, cache_mode: CacheMode = "engine_prefix") -> OpenAICompatAdapter:
    return OpenAICompatAdapter(base_url=base_url, vendor="nim", cache_mode=cache_mode)


def OllamaAdapter(
    base_url: str = OLLAMA_BASE_URL,
    *,
    cache_mode: CacheMode = "engine_prefix",
) -> OpenAICompatAdapter:
    return OpenAICompatAdapter(base_url=base_url, vendor="ollama", cache_mode=cache_mode)


def GenericCompatAdapter(
    base_url: str,
    *,
    cache_mode: CacheMode = "none",
) -> OpenAICompatAdapter:
    return OpenAICompatAdapter(base_url=base_url, vendor="generic", cache_mode=cache_mode)
