"""Shared fake returns-policy corpus for the explore scripts."""

from stickypack.types import Candidate

# Pad so L1 is above Anthropic's 1024-token cache floor (char/4 estimator).
_PAD = " Policy detail. " * 80

SYSTEM = (
    "You are a returns-policy assistant. Quote only the provided policy chunks. "
    + "Be concise. " * 350
)
TOOLS = '{"tools":[{"name":"lookup_order","description":"unused in explore scripts"}]}'

CHUNKS: tuple[tuple[str, str], ...] = (
    (
        "c_window",
        "Standard returns are accepted within 30 days of delivery." + _PAD,
    ),
    (
        "c_opened",
        "Opened boxes may be returned if the item is unused and all parts are present." + _PAD,
    ),
    (
        "c_eu",
        "EU customers have a statutory 14-day cooling-off period that cannot be waived." + _PAD,
    ),
    (
        "c_damage",
        "Damaged goods are replaced at no cost if reported within 48 hours of delivery." + _PAD,
    ),
)

Q1 = "What's the return window?"
Q2 = "What if the box is opened?"

# Turn 1: window chunk ranks first. Turn 2: opened-box ranks first (greedy restacks).
SCORES_T1 = {"c_window": 0.95, "c_opened": 0.70, "c_eu": 0.55, "c_damage": 0.50}
SCORES_T2 = {"c_window": 0.72, "c_opened": 0.96, "c_eu": 0.56, "c_damage": 0.51}


def candidates(scores: dict[str, float]) -> list[Candidate]:
    return [
        Candidate(id=cid, text=text, score=scores[cid]) for cid, text in CHUNKS
    ]


def l0_candidates() -> list[Candidate]:
    return [
        Candidate(id="system", text=SYSTEM, score=1e9, pin=True, layer_hint="l0"),
        Candidate(id="tools", text=TOOLS, score=1e9, pin=True, layer_hint="l0"),
    ]
