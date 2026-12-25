# Explore stickypack

Four scripts, one returns-policy session, no API keys. Same story as [prerequisites.md](../prerequisites.md).

```bash
uv run python explore/01_two_turns.py
uv run python explore/02_habits.py
uv run python explore/03_dollar_gate.py
uv run python explore/04_payloads.py
```

1. **Two turns.** Pack L1 on the return-window question, then ask about an opened box. Turn 2 should **hold** — same `prefix_hash`, same L1 insertion order.
2. **Habits.** The same two queries through sticky, `greedy_repack` (habit A), and `suffix_rag` (habit B). Habit A pays write-spam on the restack. Habit B pays full input on the docs every turn.
3. **Dollar gate.** After a held L1, offer the same chunks reversed with a 0.01 score bump. `gain_usd` should lose to `cache_cost_usd`, so the gate holds.
4. **Payloads.** `to_anthropic` / `to_openai` / `GroqAdapter().payload` / `OllamaAdapter().payload` on the packed layers. Anthropic gets `cache_control` on cacheable blocks. OpenAI/Groq/Ollama get a stable message order and no markers. Ollama is `engine_prefix` (KV / TTFT). Nothing is sent on the network.
