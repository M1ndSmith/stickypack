# stickypack

Incremental LLM context packing under a billed prompt-cache constraint.

Keep a frozen, cacheable working set of retrieved chunks (**L1**). Put the new question in the uncached suffix (**L2**). Reshuffle L1 only when extra relevance is worth more than the prompt-cache write premium.

The Python package is `stickypack`. The workspace directory may be named `deepfab`.

## Status

This project is closed and unpublished. Local bug-list fixes are in this tree. See [CLOSED.md](CLOSED.md). The dollar figures below come from the 2026-12-24 simulator retest. They are not billed Anthropic dollars.

This project is not on PyPI yet. From a checkout:

```bash
uv sync --extra dev
pip install -e ".[tiktoken]"     # exact OpenAI-family counts
pip install -e ".[openai]"       # live OpenAI / Groq / NIM / Ollama
pip install -e ".[anthropic]"    # live Anthropic
```

```python
from stickypack import StickyPacker, Candidate, AnthropicPrices

packer = StickyPacker(
    budget=8000,
    prices=AnthropicPrices(model="claude-sonnet-4-20250514", ttl="5m"),
    usd_per_score_point=0.02,
)
result = packer.step(
    [Candidate(id="doc1", text="Opened boxes may be returned if unused.", score=0.81)],
    query="what if the box is opened?",
)
print(result.prefix_hash)
print(result.explain())
```

OpenAI-compatible hosts (Groq, NVIDIA NIM, Ollama, vLLM HTTP) use the same frozen Chat Completions layout:

```python
from stickypack import GroqPrices, NimPrices, OllamaPrices, GroqAdapter, NimAdapter, OllamaAdapter

prices = GroqPrices("llama-3.3-70b-versatile")
# prices = NimPrices("meta/llama-3.1-70b-instruct", base_url="https://your-nim/v1")
# prices = OllamaPrices("llama3.2")  # local KV prefix reuse; billed cost is $0
```

Generic OpenAI-compat and NIM books need an explicit input rate (`override={"input_per_mtok": ...}` or `--override-input-per-mtok`). Those hosts do not have a single public rate. Ollama defaults to `$0` and `cache_mode=engine_prefix`: freeze L1 for llama.cpp KV / TTFT. The cost falsifier is `not_applicable`.

Read [prerequisites.md](prerequisites.md) first if prompt cache / L0–L2 is new.

## CLI

```bash
stickypack bench --turns 15 --provider anthropic
stickypack explain --turn 2
stickypack bench --provider groq --model llama-3.3-70b-versatile
stickypack bench --provider nim --base-url https://integrate.api.nvidia.com/v1 --override-input-per-mtok 0.35
stickypack bench --provider ollama --model llama3.2
stickypack bench --provider ollama --live
```

Optional **Qasper** (Dasigi et al., NAACL 2021, CC-BY-4.0): one paper’s paragraphs as the corpus, its questions as turns, gold evidence as needles. Quality is still answer-in-context (was the evidence packed?), not an LLM grade. First run downloads the official dev split into `~/.cache/stickypack/qasper/`. Not used in CI. `--turns` still caps how many questions are replayed. Paragraphs are longer than the synthetic chunks, so raise the budget.

```bash
stickypack bench --dataset qasper --papers 1 --budget 8000
```

Token counts stay `ceil(chars/4)` unless `tiktoken` is installed.

`--live` calls a real API (needs `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, or `NVIDIA_API_KEY`; Ollama uses a dummy key and `http://localhost:11434/v1`). Never runs in CI. If the host does not return cache usage fields, the report says `cache_fields=absent` instead of inventing a discount. When fields are present, the report compares them to the token-prefix prediction (`read_delta` / `write_delta`).

## Kill switches

- Anthropic (and similar) will not cache a block below the provider floor (1024 tokens on Sonnet-class; 2048 on some Haiku). If typical L1 sits under that, L1 never caches. The simulator bills that prefix as uncached input.
- Ship criterion: on a 15-turn same-corpus deep-dive, sticky L1 must beat suffix-RAG on **billed input cost** by at least 20%, at equal or better answer-in-context than both suffix-RAG and greedy restack.
- If L0 plus the question already exceeds the token budget, `StickyPacker.step` raises `ValueError`. The packer does not truncate the question.

## Simulator falsifier (2026-12-24)

Synthetic 15-turn returns-policy trace. **60 chunks, 11001 estimated tokens**, budget 4000. Packed **L1 is 3682 tokens** (L0 37; prefix 3721), above the 1024-token Anthropic floor. Token counts are `ceil(chars/4)` estimates. No live API. Needle chunks no longer get a score boost. Suffix-RAG ranks by score. The dollar gate uses this turn’s scores. The falsifier requires ≥20% billed-input cost reduction at equal or better needle recall than both baselines. `cache_mode=none` (e.g. Groq) and `$0` local books (Ollama) are `not_applicable`, not a pass.

| strategy | cost_usd | cache_read | cache_write | uncached | answer-in-context | L1 churn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sticky | 0.215584 | 504 | 55132 | 2896 | 0.6471 | 0.8429 |
| greedy_repack (habit A) | 0.217617 | 504 | 57890 | 126 | 0.6471 | 0.8265 |
| suffix_rag (habit B) | 0.175650 | 0 | 0 | 58550 | 0.6471 | n/a |

**Fail.** Sticky is more expensive than score-ranked suffix-RAG (`cost_reduction -0.2274`) at equal recall 0.6471. The old ~4× figure (`sticky $0.043346`) compared stale incumbent scores with current proposal scores and used an unranked suffix baseline plus a needle score boost. Reproduce: `stickypack bench --turns 15 --json`.

Limits that still hold after the local bug fixes:

- A single turn costs more than suffix-RAG: sticky `$0.014524` vs suffix `$0.011736` on turn 1 of this trace.
- Budget 2000 also fails: sticky `$0.101922` vs suffix `$0.084669`, recall 0.3529 for all three.
- These numbers are the repo simulator, not a billed Anthropic invoice.

## Wins

These rows are simulated cost wins at equal or better answer-in-context recall. Reproduce Qasper with `stickypack bench --dataset qasper --papers 1 --budget 8000` and `--papers 20`.

| trace | sticky | suffix / llmbuffer | cachemaxxing | recall |
| --- | ---: | ---: | ---: | ---: |
| Qasper 1, char/4, budget 8000 | 0.031618 | 0.095355 | 0.095205 | 0.7143 |
| Qasper 1, tiktoken, budget 8000 | 0.027641 | 0.083439 | 0.083439 | 0.7143 |
| Qasper 20, char/4, budget 8000 | 0.544401 | 1.858809 | 1.855443 | 0.7382 |
| Qasper 20, tiktoken, budget 8000 | 0.434911 | 1.518642 | 1.518627 | 0.7382 |

On these traces the same paper stays packed across questions, so later turns read a cached prefix. Layouts that put retrieved text in the uncached tail pay full input price every question.

Caching the paper prefix creates that saving. On Qasper 1, append-only and cache-all match sticky exactly (`$0.031618` char/4, `$0.027641` tiktoken). On Qasper 20 char/4, append-only costs `$0.532623` at recall `0.7350`. On Qasper 20 tiktoken, append-only and cache-all cost `$0.434928`.

## Losses

These rows are simulated cost losses. Sticky recall is equal to the named baseline unless noted.

- Headline 15-turn char/4, budget 4000: sticky `$0.215584` vs suffix `$0.175650`, recall `0.6471`. Falsifier fail, `cost_reduction -0.2274`.
- Headline tiktoken: sticky `$0.219700` vs suffix `$0.178116`, recall `0.7059`.
- Single turn of the synthetic trace: sticky `$0.014524` vs suffix `$0.011736`.
- Budget 2000, 15 turns: sticky `$0.101922` vs suffix `$0.084669`, recall `0.3529` for sticky, greedy, and suffix.
- Topic shift, 8 turns: sticky `$0.112523` vs suffix `$0.093681`, recall `0.625`.
- GitHub matrix vs llmbuffer and cachemaxxing: sticky loses synthetic, shuffle, no-boost, and topic-shift. Synthetic char/4: sticky `$0.215584`, llmbuffer `$0.175629`, cachemaxxing `$0.175380`, recall `0.6471`. Topic-shift char/4: sticky `$0.112523`, llmbuffer `$0.093675`, cachemaxxing `$0.093540`, recall `0.625`. Topic-shift tiktoken: sticky recall `0.750` vs GitHub `0.875`.
- Live Ollama, Groq, and NIM checks accepted the packed payloads. Those checks show host acceptance only. Cold Ollama turns 2 and 3 reused about 42 cached tokens. Groq reported no cache fields.

## Dev

```bash
uv sync --extra dev
uv run pytest
uv run stickypack bench --turns 15
```

Local `.python-version` is 3.12. CI tests 3.11, 3.12, and 3.13. If pytest collection fails on `launch_testing`, a ROS plugin is installed in that environment; run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.

Walk through one session with no API keys: [explore/](explore/).

## Out of scope

Retrieval, embeddings, rerankers, vLLM/SGLang native plugins, LangChain adapters, DAG/must-link constraints.
