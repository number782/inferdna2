### 2.43 Round 39: multi-turn chat prompt reuse via assistant-header boundary snapshots

**Problem.** Round 38's dual snapshots only matched the end-of-generation state or
the full prompt length. Multi-turn chat never hit either: the generation prompt
ends with the assistant header **plus the thinking scaffold**
(`<|im_start|>assistant\n thinking\n\n</think>\n\n`), while assistant messages in the
history are rendered without that scaffold, so the LCP with `kv_tokens` ends at
the assistant header (`<|im_start|>assistant\n`, 3 tokens) — before any snapshot
position. Serve tests showed `cached_tokens = 0` on every chat turn.

**What landed.** Session now records assistant-header boundaries while
prefilling:
- `assistant_header_ends(tok, prompt)` scans `prompt` for the 3-token
  `<|im_start|>assistant\n` sequence (`tok.encode(...)`) and returns the index
  right after each header.
- `Runner::prefill_with_snapshots(ids, snap_after)` (implemented in
  `Qwen35Engine`/`Qwen35MoeEngine`, fallback to plain prefill for other
  backends) saves a full state snapshot after the selected token counts during
  the suffix prefill. Session keeps at most the **last 4** header-boundary
  snapshots from the current prompt (no logits — they are only used for partial
  prefixes; a full-prompt match is still handled by the prefill/end snapshot
  which carry logits).
- Snapshot selection order: `end_snapshot` → `prefill_snapshot` →
  boundary snapshots (newest data, at most 4); restore when the snapshot
  position equals `lcp` (or legacy `reuse`). All snapshot sets are cleared on
  reset/error, and boundary snapshots are replaced by each prefill. Snapshot
  captures are included in the reported prompt time when they happen during the
  suffix prefill.

**Validation (`inferdna2 serve`, greedy `/v1/chat/completions`).**
- Qwen3.5-4B dense (port 8094, ctx 512) — 3-turn chat `hi` → `What is 2+2?` →
  `And 3+3?`:
  - turn1: 13 prompt tok, 0 cached / 13 new, 735 ms prompt, 240 ms gen; reply
    `Hello! How can I help you today`.
  - turn2: 38 prompt tok, **9 cached / 29 new**, 1239 ms prompt, 240 ms gen;
    reply `2 + 2 = **4**`.
  - turn3: 62 prompt tok, **34 cached / 28 new**, 1228 ms prompt, 240 ms gen;
    reply `3 + 3 = **6**` (was 1928 ms prompt with 0 cached before this round;
    ~1.57x faster prompt on turn 3).
- qwen35moe 35B-A3B (port 8093, ctx 512) — same 3-turn chat (real 192-token
  template):
  - turn1: 192 prompt tok, 0 cached, **11730 ms prompt**, 386 ms gen (18.2 t/s);
    reply `Hi. What do you need?`.
  - turn2: 220 prompt tok, **199 cached / 21 new**, **1503 ms prompt**, 110 ms
    gen; reply `4.` (no-reuse would be ~220 prompt tokens).
  - turn3: 242 prompt tok, **222 cached / 20 new**, **1352 ms prompt**, 88 ms
    gen; reply `6.`.
- `cargo build --release` clean; tests pass (gguf 3, engine 5, serve 2,
  tokenizer 1).

**Limits/notes.** Boundary snapshots are tied to exact assistant-header
positions; arbitrary prefix rollback is still unsupported (mismatch → reset).
Memory: up to 4 boundary + prefill + end snapshots per session (fixed
conv+delta state dominates, ~70 MiB per snapshot for qwen35moe at short context;
up to ~340 MiB each for qwen35 at ctx 4096 near full context). Snapshot
capture/restore runs synchronously and is not free; for short chat turns the
capture cost is visible in prompt time. MTP `blk.40`/`blk.32`, qwen4exp +
split-GGUF, and qwen35moe copy/compute overlap remain open.

'''
