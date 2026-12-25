"""Synthetic multi-turn same-corpus traces with planted needles.

Chunks are padded so a 4000-token budget cannot hold the whole corpus and a
packed L1 clears typical provider cache floors (1024 tokens on Sonnet-class).
Queries drift across topics so the knapsack proposes swaps and the dollar
gate has something to accept or refuse.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stickypack.types import Candidate, LayerName

NEEDLE_A = "NEEDLE_RETURN_WINDOW_30_DAYS"
NEEDLE_B = "NEEDLE_OPENED_BOX_EXCEPTION"
NEEDLE_C = "NEEDLE_EU_CONSUMER_RIGHTS"

# ~50 chars × 12 ≈ 150 tokens (char/4) on top of the body sentence.
_PAD = (" Additional policy text applies to all domestic orders. ") * 12


def _padded(body: str, needle: str = "") -> str:
    text = body + _PAD
    if needle:
        text = f"{text} {needle}"
    return text


@dataclass(frozen=True, slots=True)
class Turn:
    query: str
    candidates: tuple[Candidate, ...]
    needles: tuple[str, ...]
    session: str | None = None


POLICY_CHUNKS: tuple[tuple[str, str], ...] = (
    ("c0", _padded("Store credit is issued within 14 days of inspection.")),
    ("c1", _padded("Standard returns are accepted within 30 days of delivery.", NEEDLE_A)),
    ("c2", _padded("Items must include the original packing slip.")),
    ("c3", _padded("Opened boxes may be returned if unused.", NEEDLE_B)),
    ("c4", _padded("Final sale items are marked on the invoice and cannot be returned.")),
    ("c5", _padded("Refunds go to the original payment method.")),
    ("c6", _padded("Gift returns require a gift receipt for store credit.")),
    ("c7", _padded("EU customers have a statutory 14-day cooling-off period.", NEEDLE_C)),
    ("c8", _padded("Damaged goods are replaced at no cost if reported within 48 hours.")),
    ("c9", _padded("International shipping fees are non-refundable.", NEEDLE_C)),
    ("c10", _padded("Holiday purchases bought in December may be returned through January 31.")),
    ("c11", _padded("Electronics over $200 require an RMA number.")),
    ("c12", _padded("Restocking fee of 15% applies to opened software.")),
    ("c13", _padded("Warehouse processing takes 3-5 business days after receipt.")),
    ("c14", _padded("Contact support@example.com for exceptions.")),
    ("c15", _padded("Price adjustments are allowed within 7 days of purchase.")),
    ("c16", _padded("Memberships are not refundable after the first billing cycle.")),
    ("c17", _padded("Hazardous materials cannot be shipped back.")),
    ("c18", _padded("The returns portal is returns.example.com.")),
    ("c19", _padded("A prepaid label is emailed after the return is approved.")),
    ("c20", _padded("Carrier pickup for oversized parcels is available Tuesdays only.")),
    ("c21", _padded("Signature on delivery waives the damaged-on-arrival window.")),
    ("c22", _padded("Store-brand warranties are separate from the returns policy.")),
    ("c23", _padded("Outlet inventory is final sale even if the box is unopened.")),
    ("c24", _padded("Pre-order cancellations must be requested before shipment.")),
    ("c25", _padded("Loyalty points expire 12 months after they are earned.")),
    ("c26", _padded("Photo evidence is required for claims of missing accessories.")),
    ("c27", _padded("Refurbished units carry a 90-day replacement guarantee.")),
    ("c28", _padded("Customs duties on inbound returns are billed to the customer.")),
    ("c29", _padded("Split shipments may arrive on different days; the clock starts on the last.")),
    ("c30", _padded("Software license keys are voided on an opened-software return.")),
    ("c31", _padded("EU distance-selling rules override the 30-day store window.")),
    ("c32", _padded("RMA labels for laptops must be printed by the customer.")),
    ("c33", _padded("Mattresses cannot be returned after the hygiene seal is broken.")),
    ("c34", _padded("Gift cards are never refundable for cash.")),
    ("c35", _padded("Same-day dispatch cut-off is 14:00 local warehouse time.")),
    ("c36", _padded("Undeliverable packages returned to sender incur a restocking fee.")),
    ("c37", _padded("The opened-box exception does not cover personal-care items.")),
    ("c38", _padded("Consumer-rights cooling-off in the EEA is counted in calendar days.")),
    ("c39", _padded("Damaged cartons photographed at the doorstep accelerate replacement.")),
    ("c40", _padded("International orders cannot use the prepaid domestic label.")),
    ("c41", _padded("A $300 laptop return always needs the RMA barcode on the carton.")),
    ("c42", _padded("Opened software on a gift receipt is store credit only.")),
    ("c43", _padded("December purchases marked holiday-hold follow the January 31 date.")),
    ("c44", _padded("Warehouse inspection rejects returns with missing serial numbers.")),
    ("c45", _padded("EU buyers who opened the box still keep the 14-day cooling-off.")),
    ("c46", _padded("Support escalations for damaged goods skip the standard 48-hour form.")),
    ("c47", _padded("Restocking of opened software is 15 percent of the paid price.")),
    ("c48", _padded("The returns portal rejects international tracking numbers.")),
    ("c49", _padded("Store credit from an opened box cannot be transferred.")),
    ("c50", _padded("RMA numbers expire 21 days after they are issued.")),
    ("c51", _padded("Cooling-off for EU digital content ends when download begins.")),
    ("c52", _padded("Prepaid labels are void if the opened-box photos are missing.")),
    ("c53", _padded("Holiday return traffic adds two days to warehouse processing.")),
    ("c54", _padded("Damaged electronics over $200 still require an RMA before pickup.")),
    ("c55", _padded("Gift returns without a receipt are denied at the warehouse door.")),
    ("c56", _padded("International shipping non-refundable fees include fuel surcharges.")),
    ("c57", _padded("Opened boxes of clothing are accepted if tags remain attached.")),
    ("c58", _padded("The 30-day window is paused while a damaged-goods claim is open.")),
    ("c59", _padded("EU statutory rights are quoted in the order confirmation email.")),
)

SYSTEM = "You are a returns-policy assistant. Quote only the provided policy chunks."
TOOLS = json.dumps({"tools": [{"name": "lookup_order", "desc": "unused in this bench"}]})

QUERIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("What's the return window?", (NEEDLE_A,)),
    ("What if the box is opened?", (NEEDLE_A, NEEDLE_B)),
    ("Does that change for EU customers?", (NEEDLE_C,)),
    ("Show me the exception for damaged goods.", (NEEDLE_B,)),
    ("Can I get store credit instead?", (NEEDLE_A,)),
    ("What about opened software?", (NEEDLE_B,)),
    ("Is there a restocking fee?", (NEEDLE_B,)),
    ("How long does warehouse processing take?", (NEEDLE_A,)),
    ("What if I bought it in December?", (NEEDLE_A,)),
    ("Do I need an RMA for a $300 laptop?", (NEEDLE_A,)),
    ("Are shipping fees refundable internationally?", (NEEDLE_C,)),
    ("Gift return without a receipt?", (NEEDLE_A,)),
    ("Opened box, EU buyer, 10 days later.", (NEEDLE_B, NEEDLE_C)),
    ("Damaged on arrival yesterday.", (NEEDLE_B,)),
    ("Where do I start the return?", (NEEDLE_A,)),
)


def _score(query: str, text: str, turn_idx: int, chunk_idx: int) -> float:
    q = set(query.lower().split())
    t = set(text.lower().split())
    overlap = len(q & t) / max(len(q), 1)
    # per-turn jitter that does not change identity of the corpus
    jitter = ((turn_idx * 3 + chunk_idx * 7) % 11) * 0.004
    topic_boost = 0.0
    q_l = query.lower()
    t_l = text.lower()
    for word in (
        "return",
        "opened",
        "eu",
        "damaged",
        "software",
        "rma",
        "gift",
        "warehouse",
        "international",
        "december",
        "holiday",
        "credit",
        "laptop",
    ):
        if word in q_l and word in t_l:
            topic_boost += 0.35
    return overlap + jitter + topic_boost + 0.05


def synthetic_trace(turns: int = 15) -> list[Turn]:
    n = min(turns, len(QUERIES))
    out: list[Turn] = []
    for i in range(n):
        query, needles = QUERIES[i]
        cands = tuple(
            Candidate(id=cid, text=text, score=_score(query, text, i, j))
            for j, (cid, text) in enumerate(POLICY_CHUNKS)
        )
        out.append(Turn(query=query, candidates=cands, needles=needles))
    return out


TOPIC_SHIFT_QUERIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("What's the return window?", (NEEDLE_A,)),
    ("What's the return window?", (NEEDLE_A,)),
    ("What's the return window?", (NEEDLE_A,)),
    ("Do I need an RMA for a $300 laptop?", (NEEDLE_B,)),
    ("Gift return without a receipt?", (NEEDLE_B,)),
    ("Are shipping fees refundable internationally?", (NEEDLE_C,)),
    ("Show me the exception for damaged goods.", (NEEDLE_B,)),
    ("How long does warehouse processing take?", (NEEDLE_A,)),
)


def topic_shift_trace() -> list[Turn]:
    """Same corpus, queries jump topics so a sticky L1 can miss later needles."""
    out: list[Turn] = []
    for i, (query, needles) in enumerate(TOPIC_SHIFT_QUERIES):
        cands = tuple(
            Candidate(id=cid, text=text, score=_score(query, text, i, j))
            for j, (cid, text) in enumerate(POLICY_CHUNKS)
        )
        out.append(Turn(query=query, candidates=cands, needles=needles))
    return out


def _candidate_from_row(c: dict[str, Any]) -> Candidate:
    hint_raw = c.get("layer_hint")
    layer_hint: LayerName | None = hint_raw if hint_raw in ("l0", "l1", "l2") else None
    raw_tokens = c.get("tokens")
    tokens = int(raw_tokens) if isinstance(raw_tokens, int) else None
    return Candidate(
        id=str(c["id"]),
        text=str(c["text"]),
        score=float(c.get("score", 0.0)),
        tokens=tokens,
        pin=bool(c.get("pin", False)),
        layer_hint=layer_hint,
    )


def load_jsonl(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cands = tuple(_candidate_from_row(c) for c in row["candidates"])
        session = row.get("session")
        turns.append(
            Turn(
                query=str(row["query"]),
                candidates=cands,
                needles=tuple(row.get("needles", ())),
                session=str(session) if session is not None else None,
            )
        )
    return turns


def iter_turns(turns: int = 15, path: Path | None = None) -> Iterator[Turn]:
    data = load_jsonl(path) if path else synthetic_trace(turns)
    yield from data
