"""Frozen data types for stickypack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CacheMode = Literal["billed_prefix", "engine_prefix", "none"]
LayerName = Literal["l0", "l1", "l2"]


@dataclass(frozen=True, slots=True)
class Candidate:
    """One item the packer may place in L0, L1, or L2."""

    id: str
    text: str
    score: float = 0.0
    tokens: int | None = None
    pin: bool = False
    layer_hint: LayerName | None = None


@dataclass(frozen=True, slots=True)
class PackedItem:
    id: str
    text: str
    score: float
    tokens: int


@dataclass(frozen=True, slots=True)
class Layers:
    l0: tuple[PackedItem, ...]
    l1: tuple[PackedItem, ...]
    l2: tuple[PackedItem, ...]

    def all_items(self) -> tuple[PackedItem, ...]:
        return self.l0 + self.l1 + self.l2

    def token_total(self) -> int:
        return sum(item.tokens for item in self.all_items())


@dataclass(frozen=True, slots=True)
class StepResult:
    layers: Layers
    prefix_hash: str
    predicted_cache_read_tokens: int
    predicted_cache_write_tokens: int
    shuffle_cost_usd: float
    held_ids: tuple[str, ...]
    evicted_ids: tuple[str, ...]
    appended_ids: tuple[str, ...]
    l1_cached: bool
    token_count_is_estimate: bool
    explanation: str
    decision: Literal["hold", "append", "rebuild", "fill"]

    def explain(self) -> str:
        return self.explanation
