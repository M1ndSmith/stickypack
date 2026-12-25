# Prerequisites

Read this before stickypack. Each item is the same shape: what it is, why it matters here, what goes wrong if you skip it.

---

## 1. A prompt is a packed lunch

**What it is.** The model does not browse your files. It sees one blob: system rules + retrieved text + the user question, concatenated.

**Why it matters here.** Stickypack does not “talk to the model.” It decides what goes in that blob, in what order.

**Mistake if you skip it.** Thinking the library is a chatbot or a retriever. It is a packer.

---

## 2. Tokens are the billable unit

**What it is.** Models chop text into tokens (pieces of words). You pay per token in and per token out. A page of English is roughly a few hundred tokens, not “one page.”

**Why it matters here.** Budgets, cache savings, and the dollar gate are all in tokens, then converted to money with a price book.

**Mistake if you skip it.** Comparing “number of documents” instead of “number of tokens.” A short relevant paragraph can beat a long mediocre chapter.

---

## 3. The context window is the box size

**What it is.** Each model has a hard cap (the window). If the lunch does not fit, something is dropped or the API errors.

**Why it matters here.** Packing is “fill the box with the highest-value food that still fits.” Stickypack adds a second constraint: do not restack the box if restacking costs more than it earns.

**Mistake if you skip it.** Pasting everything. Long-context models still bill every token. Fit is not the same as free.

---

## 4. RAG

**What it is.** Retrieval-Augmented Generation: search your docs for passages that match the question, then paste those passages into the lunch. Each passage is a **chunk**.

**Why it matters here.** The expensive, repeating part of a multi-turn session is usually those chunks, not the system prompt.

**Mistake if you skip it.** Mixing up “finding documents” (retrieval, not this library) with “which found documents stay in the prompt, in what order” (this library). You bring your own scores.

---

## 5. Multi-turn

**What it is.** The same person asks follow-ups. “What’s the return window?” then “What if the box is opened?” You typically resend the whole lunch every turn.

**Why it matters here.** Single-turn RAG does not need a sticky working set. The product exists because turn 2 often needs almost the same chunks as turn 1.

**Mistake if you skip it.** Judging the idea on one-shot Q&A. There the old “docs at the end” habit is fine.

---

## 6. Prompt cache

**What it is.** The provider can remember the **start** of the prompt (the prefix) if the bytes are identical to a recent call. Same prefix → discounted input. One changed character near the front → the discount dies for everything after the change.

**Why it matters here.** Cache is not “remember the conversation.” It is “this exact prefix, in this exact order.” Frozen order is the product, not a style choice.

**Mistake if you skip it.** Sorting chunks by relevance every turn. That restacks the prefix. You paid to cache it, then threw it away.

---

## 7. Write vs read

**What it is.** The first time a prefix is cached you may pay a **write** (sometimes *more* than a normal input token). Later identical prefixes are **reads** (much cheaper, often ~0.1×). Illustrative Anthropic-class numbers: write ~1.25×, read ~0.1×. Check the current price book; the shape of the lever does not change.

**Why it matters here.** That gap *is* the economic lever. Reshuffling a 12k-token doc block can cost more than leaving a slightly worse chunk in place.

**Mistake if you skip it.** Treating “cache hit” as a boolean. Writes and reads are different invoices.

---

## 8. The two old habits

**What they are.**

- **A — restack every ticket.** Re-sort docs by score each turn. Prefix bytes change. Cache write, then miss, then write again.
- **B — never set the board.** Put docs after the cache breakpoint (the suffix). System+tools stay cached. The expensive 12k of policy text is billed at full price every turn.

**Why it matters here.** Stickypack is the third habit: keep a stable middle block of docs, put only the new question (and leftover scraps) in the suffix.

**Mistake if you skip it.** Calling B “solved caching.” B caches the cheap part and rebuys the expensive part.

---

## 9. L0 / L1 / L2

**What it is.** Three regions of the same prompt, kitchen terms in parentheses:

| Layer | What lives there | Cache | Kitchen |
| --- | --- | --- | --- |
| **L0** | System rules, tool schemas | Cache it. Almost never changes. | Menu on the wall |
| **L1** | Session working set of chunks, **frozen order** | Cache it if it is big enough. Change only when the dollar gate says so. | Mise en place |
| **L2** | This turn’s question + new one-off chunks | Never cache. | Ticket on the pass |

**Why it matters here.** Layout libraries already do L0. They park retrieved docs in L2. L1 is the gap.

**Mistake if you skip it.** Putting new retrieval into L1 on every turn. That is habit A with extra steps.

---

## 10. Dollar gate

**What it is.** Before breaking L1, compare:

- **Gain:** extra relevance if you swap/add chunks.
- **Cost:** tokens that would fall off the cached prefix, times (write price − read price).

Shuffle L1 only if gain is worth more than that invoice. Otherwise hold L1 and put the new chunk in L2 for this turn. If the user stays on that topic, you may append it to L1 **once**, at the end, so the old prefix stays intact.

**Why it matters here.** Hysteresis is not a magic `0.20`. It is invoice math.

**Mistake if you skip it.** Holding stale chunks after the topic actually moved, or reshuffling for a 0.04 score bump that costs a write premium.

---

## You are ready when you can explain

1. Why sorting chunks by score each turn kills the cache.
2. Why putting all docs in the suffix still leaves money on the table in a 15-turn deep-dive.
3. What L1 is allowed to do that L0 and L2 are not.
4. Why L1 order is frozen even when scores shuffle.
5. What the dollar gate compares (relevance gain vs write-minus-read on broken prefix tokens).

---

## Kill switches

These kill the product, not your understanding:

- **Provider minimum.** Anthropic only caches a block if it is large enough (1024 tokens on many models). If typical L1 sits under that, L1 never caches. The idea is dead for that workload.
- **Must beat suffix-RAG.** On a same-corpus multi-turn deep-dive, sticky L1 must win on **billed cache-read tokens** at equal answer quality vs habit B. If it does not, do not ship.
