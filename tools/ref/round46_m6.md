### 2.50 Round 46: batched dense qwen35 prefill (chunked forward + count-parameterized shaders)

**Goal.** Dense qwen35 (`Qwen3.5-4B`) processed prompt tokens one at a time
(~30 ms/token); batching the weight-bound GEMMs is also the prerequisite for a
useful MTP verify path later.

**What landed.**
- **Shaders parameterized by token count**: `q35_conv` (20 B push),
  `q35_delta` (32 B), `q35_gnorm` (20 B), `q35_qprep` (24 B), `q35_kprep`
  (28 B), `q35_vstore` (12 B) and `q35_attn` (28 B) now take a trailing `count`
  and loop over batch tokens. GDN state (conv window / delta matrix) and full-
  attention KV positions advance token-by-token inside each workgroup
  (`base_pos + t`), preserving the sequential recurrence exactly; existing
  token-by-token callers pass `count = 1`. (Shared-memory reductions in delta/
  gnorm gained an end-of-token barrier.)
- **`Batch` buffers + descriptor sets** (`BATCH_MAX = 16`, matches
  `GEMM_TILE_M`) added to `Qwen35Engine`: batched activations (`bx/bxn/bproj/
  bdown`, Q/K/V/gate/attn, GDN `qkv/z/alpha/beta/conv/delta/gn`, FFN gate/up/gu)
  and all per-op descriptor sets.
- **`Qwen35Engine::forward_batch(tokens, want_last_logits)`**: embeddings dequant
  m rows; per layer: batched RMSNorm (count=m), projections/FFN via
  `dispatch_gemm` (Q4_K/Q5_K/Q6_K/Q8_0; `gemm_f32` for alpha/beta), count-m
  GDN/attention prep/attend/store shaders, batched SiLU/residual adds; head for
  the last token only (single rmsnorm offset + GEMV). Whole batch is one
  command buffer, one submit; `pos += m`.
- **Prefill chunking**: `Qwen35Engine::prefill_with_snapshots` now feeds chunks
  up to `INF_Q35_BATCH` tokens (default 16, `0` = token-by-token), always
  breaking chunks at requested snapshot positions so periodic/header snapshots
  remain exact. `prefill` delegates to it.

**Validation.**
- Token-path parity with `count=1`: dense raw 8-gen ids
  `[11751,13,198,32,13,2912,198,33]` (`" Paris.\nA. True\nB"`) and qwen35moe p2
  8-gen ids `[561,3841,13477,37550,33075,888,279,15217]` unchanged.
- Dense p2 54-token prompt, greedy 8-gen:
  - batched (default): ids `[561,3841,13477,37550,33075,888,279,15217]`, text
    `" The quick brown fox jumps over the lazy"`, prompt **1119.8 ms (48.2 t/s)**,
    gen 240.9 ms (33.2 t/s).
  - token-by-token (`INF_Q35_BATCH=0`): identical ids/text, prompt **1828.7 ms
    (29.5 t/s)**, gen 241.8 ms. Batched prompt **1.64x** faster.
- Short 5-token prompt: batched 160.2 ms vs 158.0 ms token-by-token (no gain at
  m=5; gen 237.9 ms / 33.6 t/s, ids exact).
- Serve branch reuse with batched prefill + periodic snapshots (dense, ctx 512):
  A(54) prompt **1137 ms** (was 1862 before batching), C(shares 48) 48 cached /
  6 new **170 ms**, B(shares 40) 32 cached / 14 new **249 ms** (was 438);
  outputs unchanged.
- `cargo build --release` clean; `cargo test --workspace` passes (gguf 4,
  engine 5, serve 3, tokenizer 1; others 0).

**Notes.** `INF_Q35_BATCH=0` restores the token-by-token path (also the fallback
for MTP catch-up/verify work). qwen35moe remains token-by-token. MTP (`blk.N`)
is still not executed; batch verify + MTP drafting are the next step.

'''
