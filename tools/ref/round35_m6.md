### 2.39 Round 35: hybrid prompt-prefix reuse via full state snapshots (qwen35 / qwen35moe)

**What landed.** Hybrid engines keep f32 KV (full-attention layers) plus conv and
delta state; they had prefix reuse disabled because arbitrary rollback is not
implemented. Now `Session::generate` saves a full state snapshot at the end of
each generation and restores it when the next prompt's reused prefix length
equals the snapshot position exactly (typical multi-turn chat / repeated
completion prompts):
- `Runner::{supports_state_snapshot, snapshot_state, restore_state}`; engine
  methods on `Qwen35Engine` and `Qwen35MoeEngine`.
- Snapshot format (helpers in `lib.rs`, magic `Q35S`): header
  `[magic, pos, n_slots, kv_n, conv_elems, delta_elems]`, then per full-attention
  slot the used KV region (`pos * kv_n` floats K and V, copied from
  `slot * max_ctx * kv_n`), then the whole conv state and delta state. Only the
  used KV prefix is copied (not the full max_ctx cache). A host-visible coherent
  `snap_buf` (max of conv/delta/full-KV-slot size) stages each region with
  `COMPUTE→TRANSFER` barriers; restore copies the regions back and finishes with
  a `TRANSFER_WRITE→SHADER_READ` barrier. Snapshot bytes are verified against the
  engine layout and `pos <= max_ctx`; mismatch → fallback reset.
- `Session` has `state_snapshot: Option<(u32, Vec<u8>)>`; cleared on reset and
  errors. Reuse logic: if `reuse > 0` and snapshot position == reuse, restore
  (no reset, no `set_pos`); otherwise for arch `qwen35`/`qwen35moe` force
  reuse=0 (rebuild from position 0; CPU fallback `Qwen35Cpu` has no snapshot and
  keeps replaying via `set_pos` when not forced, but Session forces reuse=0 for
  the family when not restored).
- Cost: one snapshot per generate (only used KV + conv/delta state; e.g.
  qwen35moe at pos 12 is ~70 MiB → a few tens of ms), stored in host RAM for the
  session. No disk persistence; snapshot is overwritten after the next
  generation; partial/shorter prefixes do not restore (exact position only).

**Validation (via `inferdna2 serve`, greedy, `/v1/completions`).**
- Qwen3.5-4B dense (`--port 8099 --ctx 128`):
  - req1 prompt `"The capital of France is"` (5 tok), 8 gen: `" Paris.\nA. True\nB"`;
    log `5 prompt tok (0 cached, 5 new), 8 gen tok, 158 ms prompt, 238 ms gen
    (33.7 tok/s)`.
  - req2 prompt `"The capital of France is Paris.\nA. True\nB"` (13 tok = previous
    fed 12 + `B`), 4 gen: `". False\nAnswer"`; log `13 prompt tok (12 cached, 1
    new), 4 gen tok, **34 ms prompt** (vs 158 ms for 5 tokens), 102 ms gen
    (39.2 tok/s)`; response `cached_tokens: 12`.
- qwen35moe 35B-A3B (`--port 8098 --ctx 128`):
  - req1 prompt `"The capital of France is"` (5 tok), 8 gen:
    `" Paris.\nThe capital of France is"`; log `5 prompt tok (0 cached, 5 new),
    808 ms prompt, 636 ms gen (12.6 tok/s)`.
  - req2 prompt `"The capital of France is Paris.\nThe capital of France is"`
    (13 tok = previous fed 12 + ` is`), 8 gen: `" Paris.\nThe capital of France
    is"`; log `13 prompt tok (12 cached, 1 new), **68 ms prompt** (vs 808 ms),
    483 ms gen (16.6 tok/s, warm cache)`; response `cached_tokens: 12`.
- Both outputs match the un-cached greedy continuation; `cargo build --release`
  clean; tests pass (gguf 3, engine 4, serve 2, tokenizer 1).

**Limits:** snapshot matches only the exact previous generation-end position
(prefix shorter/longer or the identical prompt with reuse = len-1 falls back to
a full reset); no disk persistence / multiple snapshots; snapshot restore is not
used with speculative decoding (spec is rejected for the qwen35 family anyway);
CPU fallback still re-prefills from 0. MTP `blk.40`, qwen4exp + split-GGUF, and
qwen35moe copy/compute overlap remain open.

'''
