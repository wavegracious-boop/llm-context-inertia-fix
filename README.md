# llm-context-inertia-fix

A lightweight, deterministic context-window management pattern for mitigating **context inertia** (stale conversational anchors, prompt drift, and topic bleed) in multi-turn LLM pipelines.

## Architecture
- **Topic-Shift Boundary Detection:** Compares incoming turn embeddings against recent conversational state via cosine similarity.
- **Selective State Reset:** Automatically prunes stale conversational turns when semantic drift crosses `similarity_threshold` while preserving pinned system invariants.
- **Sliding Window Cap:** Bounds active context length (`max_active_turns`) to maintain low latency and high signal-to-noise ratio.
