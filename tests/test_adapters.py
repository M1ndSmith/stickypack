from stickypack.adapters.anthropic import to_anthropic
from stickypack.adapters.openai import to_openai
from stickypack.adapters.openai_compat import (
    GROQ_BASE_URL,
    OLLAMA_BASE_URL,
    GroqAdapter,
    NimAdapter,
    OllamaAdapter,
)
from stickypack.types import Layers, PackedItem


def _layers() -> Layers:
    l0 = (PackedItem("system", "you are helpful " * 80, 1.0, 400),)
    l1 = (
        PackedItem("a", "doc a " * 200, 0.9, 300),
        PackedItem("b", "doc b " * 200, 0.8, 300),
    )
    l2 = (PackedItem("query", "what if opened?", 0.0, 10),)
    return Layers(l0, l1, l2)


def test_anthropic_cache_control_when_large() -> None:
    payload = to_anthropic(_layers(), l1_cached=True, min_cacheable_tokens=100)
    system = payload["system"]
    assert isinstance(system, list)
    cached = [b for b in system if "cache_control" in b]
    assert cached
    assert payload["messages"][0]["role"] == "user"


def test_openai_order_l0_l1_l2() -> None:
    payload = to_openai(_layers())
    roles = [m["role"] for m in payload["messages"]]
    assert roles[0] == "system"
    assert "what if opened?" in payload["messages"][-1]["content"]


def test_groq_is_openai_compat() -> None:
    adapter = GroqAdapter()
    assert adapter.base_url == GROQ_BASE_URL
    body = adapter.payload(_layers())
    assert "messages" in body
    assert "stickypack" not in body
    assert adapter.vendor == "groq"


def test_nim_requires_base_url() -> None:
    adapter = NimAdapter("https://example.nim.internal/v1")
    assert adapter.vendor == "nim"
    assert adapter.cache_mode == "engine_prefix"


def test_ollama_defaults_local_v1() -> None:
    adapter = OllamaAdapter()
    assert adapter.base_url == OLLAMA_BASE_URL
    assert adapter.vendor == "ollama"
    assert adapter.cache_mode == "engine_prefix"
    body = adapter.payload(_layers())
    assert "messages" in body
    assert "stickypack" not in body
    assert adapter.vendor == "ollama"
    assert adapter.cache_mode == "engine_prefix"
