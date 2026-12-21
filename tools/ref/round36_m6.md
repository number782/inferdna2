### 2.40 Round 36: qwen35moe cache default 4096 MiB + real chat template rendering

**What landed.**
- qwen35moe expert cache default raised from 3072 to **4096 MiB** (87
  slots/layer = 4078.1 MiB on this model) and made allocation-safe: if
  `alloc_bytes` fails the target halves (`cache_mb /= 2`) and recomputes
  cap/bytes/tab_word until it fits, down to the 8-slot minimum; a warning is
  printed per retry and the table/cache initialization uses the final layout.
  `INF_Q35MOE_CACHE_MB` still overrides (0 → minimum 8 slots/layer; values that
  push the cache over 4 GiB are halved before allocation).
- Chat-template compatibility: `rewrite_py_str_methods` in the tokenizer now
  generically rewrites `ident.startswith(...)` / `ident.endswith(...)` (any
  simple identifier receiver) into the minijinja functions already registered
  by `render_chat`, instead of only the two hard-coded ERNIE/Qwen3.5 patterns.
  qwen35moe's GGUF template (`_rc.startswith('<tool_response>')` at line 256)
  now renders natively; the built-in ChatML fallback remains for templates that
  use unsupported Python string methods (e.g. chained `split/rstrip/lstrip` on
  assistant think text).

**Measured (qwen35moe 35B-A3B, greedy; cache 4096 MiB = 87 slots/layer):**
- Raw `"The capital of France is"`, 16-gen: ids unchanged exact
  `[11751,13,198,760,6511,314,9338,369] x2`; prompt 5 tok 900.1 ms (5.6 tok/s),
  gen 16 tok **1324.9 ms (12.1 tok/s, 82.8 ms/tok)** — same as 3072 MiB
  (1328.0 ms) within noise; whole process ~5.4 s (table-only init).
- p2 raw 55-token prompt, 8-gen: `" The quick brown fox jumps over the lazy"`
  (ids `[561,3841,13477,37550,33075,888,279,15217]`, unchanged); prompt
  **4418.7 ms (12.4 tok/s)** vs 4500.6 ms at 3072 / 7533.6 ms round 32; gen
  **426.2 ms (18.8 tok/s, 53.3 ms/tok)** vs 463.9 ms at 3072 (17.2 tok/s) and
  876.3 ms round 32 (9.1 tok/s). 4096 MiB gives ~9% gen gain on the long prompt;
  16-gen short prompt is unchanged (cache not full yet).
- Chat template: `inferdna2 tok qwen35moe --chat hi` now renders the real
  template (**192 tokens**, includes the model's built-in ~180-token system
  prompt) instead of the 13-token ChatML fallback. `inferdna2 run qwen35moe
  --prompt hi --max-new 8 --ctx 256` with the real template:
  `"Hi. What do you need?"` (7 tokens, stop); prompt 192 tok **12075.5 ms
  (15.9 tok/s, cold)**, gen 7 tok 404.0 ms (17.3 tok/s, 57.7 ms/tok).
  Dense qwen35 `tok --chat hi` remains 13 tokens.
- `cargo build --release` clean; tests pass (gguf 3, engine 4, serve 2,
  tokenizer 1).

**Notes/limits.** The real qwen35moe chat prompt is much longer (built-in
system prompt), so first-turn chat is slower; state-snapshot reuse (round 35)
makes follow-up turns cheap when the prefix matches exactly. MTP `blk.40`,
qwen4exp + split-GGUF, and qwen35moe copy/compute overlap remain open.

'''
