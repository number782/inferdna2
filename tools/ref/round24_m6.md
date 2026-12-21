### 2.28 Round 24: speculative decoding v1 (prompt-lookup + dense draft) + Stage-0 spikes

**Stage-0 spikes (measured first, then implemented/decided).**

- **Draft acceptance / draft cost (own engine, greedy):** Qwen3-30B-A3B-IQ3_XXS
  target + Qwen3-0.6B-IQ3_XXS dense draft, p2 ctx4096 kv f16 64-gen, k=4:
  proposed 55 tokens, accepted 50 (**90.9 %**), greedy ids identical to the
  no-draft baseline. Draft generation costs 25-29 ms per 4-token block
  (~6-7 ms/token; 0.6B dense decode is ~5.9 ms/token). Loading the draft first
  lets the target MoE auto-fit react to the draft's VRAM use; on this card the
  target fell from 54 to 45 slots/layer (ctx4096 f16), which worsened target
  misses (hit 86.2 -> 82.3 %, upload 36.0 -> 51.5 MB/tok overall).
- **CPU expert GEMV vs PCIe upload** (`tools/ref/cpu_spike*.rs`, AVX2+FMA Q4_K
  GEMV, Ryzen 7 5700X 8C/16T, upload at 6.9 GB/s, 96 GB host RAM):
  * one-thread scalar Q4_K: 2.86 ms (30B expert 2.53 MB) / 7.18 ms (ERNIE-like
    6.33 MB) vs 0.385 / 0.962 ms upload -> **7.4x slower than upload** (why a
    naive CPU-share is pointless).
  * one-thread AVX2: 0.593 / 1.449 ms vs 0.385 / 0.962 ms -> **1.5x slower**.
  * **batched experts with amortized threads** (16x30B experts / 8xERNIE
    experts per batch): 2 threads 0.81-0.84x upload, 4 threads **0.44x**, 8
    threads **0.36-0.37x** upload time. => CPU-share is positive only as a
    persistent multi-thread pool computing a batch of missed experts while the
    GPU works; per-expert thread spawning and single-thread execution are
    negative.
  * **Decision:** do not wire CPU-share into the engine in round 24. The spike
    is positive for batched multi-thread Q4_K, but upload already overlaps
    compute through the transfer queue, ERNIE's mixed IQ3_S/IQ3_XXS/IQ4_XS
    experts need additional CPU kernels, and the exposed-stall fraction must be
    measured first. Recorded as the next optimization candidate after the
    architecture work.
- **Bench matrix + hygiene** (new in this round; full numbers in section 3.5):
  * `inf bench` clears KV/position per run but **not the expert cache**. Run 0
    is therefore cold: 30B IQ3_XXS p2 hit 86.2 % on run 0 vs 91.9 % on runs 1-2;
    ERNIE p2 hit 40.1 % vs 65.4-66.7 %. Use medians of warm runs (or an explicit
    warmup) and report the cold run separately.
  * The table's `MB/tok` column divides all upload bytes of a generate call
    (prompt + decode) by generated tokens only; for long prompts it overstates
    decode bytes. The `[moe]` summary reports bytes over all processed tokens.
    Keep both columns, labelled correctly: table = upload per generated token
    including prefill; summary = bytes per processed token.
  * ERNIE at `S:\qwen4` has no calibrated profile checked in/next to it, so the
    matrix ran without hot preload (34 slots/layer, hit 61.7 % overall).
  * Qwen3-30B-A3B-Q4_K_M bench failed in the current GPU window in the
    slot-allocation fallback (40 -> 39 slots/layer, then a small 11 KiB
    host-visible allocation failed; both f16 and q8 KV). The earlier-window
    baseline was p2 64-gen 16.9 t/s (59.3 ms/tok); not re-measured this round,
    and not caused by an obvious code change (the round-24 capture buffers add
    < 6 MB). Treat as a VRAM-window/auto-fit stability caveat.

**Speculative decoding v1 (implemented; default off).**

- Engine capture path: `SPEC_MAX_DRAFTS = 8`; each engine allocates
  `[8][vocab]` f32 device/host capture buffers and exposes
  `verify_drafts(&[u32]) -> Vec<Vec<f32>>` (Runner dispatches to dense Engine /
  MoeEngine). Dense: one batched `rmsnorm(count=m)` over `xn` + batched lm_head
  GEMM (`dispatch_gemm`, 16-token tile; m <= 8) + one host copy. MoE (Qwen3 and
  ERNIE): `verify_drafts` forces the **sequential grouped** prefill chunk path
  (`prefill_grouped_chunk` / `prefill_grouped_chunk_ernie`, even when the
  overlap pipeline is default, and even below `MOE_GROUP_MIN`), and at the last
  layer replaces the last-token head with `rmsnorm(count=m)` + batched lm_head
  GEMM into the capture buffer. Existing decode/prefill head paths are
  unchanged (`want_logits` vs new `capture_logits` flag).
- Session/CLI:
  * `SpecMode { Off, Prompt, Draft, Auto }`; `--spec off|prompt|draft|auto`
    (default off), `--draft <gguf>` (alias `--draft-model`), `--spec-k` (alias
    `--spec-draft-k`, clamped 1..=8, default 4), `--spec-ngram` (default 3).
    Available on run/chat/bench/serve through the shared model flags.
  * Prompt mode: `prompt_lookup_draft(history, ngram, k)` finds the most recent
    earlier occurrence of the last `ngram` history tokens and copies up to `k`
    following tokens (overlap with the current suffix is allowed, so repeated
    patterns can extend through several blocks).
  * Draft mode: dense draft model loaded before the target; requires equal
    vocab and probe-encode-identical tokenizer (Qwen3-0.6B vs Qwen3-30B
    passes); draft Engine uses target `--ctx`/`--kv`/`--chunk` and YaRN. Draft
    KV is kept in lockstep with the target on prefill (prompt-prefix reuse
    reset/set_pos + suffix prefill), accepted drafts (fed by `verify_drafts`),
    emitted tokens and rollbacks (`set_pos`), so draft KV content always equals
    `kv_tokens`. The draft is synced even in non-spec/non-greedy runs of a
    session opened with `--draft`.
  * Greedy-only verification (pure greedy `SamplingParams::is_greedy`): draft
    block d[0..k] is verified in one target `verify_drafts` pass producing
    target logits Ld after each draft; first mismatch r is found comparing
    L0/Ld[i-1] argmax with d[i]; emitted sequence is d[0..r] + target token
    (replacement at mismatch, bonus token when all accepted). Target/draft KV
    is rolled back to `base + min(emitted, r)`, `kv_tokens` truncated to match
    and accepted drafts appended; when continuing, the replacement token is
    fed to both target and draft. Stop ids / EOS emit nothing and stop; stop
    strings emit the token, trim text and stop; `max_new` can cut a block
    short; rollback in all stop cases keeps KV equal to `kv_tokens`.
  * Non-greedy (`is_greedy` false; e.g. chat/serve default temp 0.7) or
    `--spec off` runs the original loop unchanged (no spec, no behavioral
    change); a loaded draft is still fed each decoded token so its KV stays
    valid if a later call is greedy.
  * `GenResult` gains `spec_drafted` / `spec_accepted`; CLI prints `[spec]
    drafted N, accepted M (P%)`; `INF_SPEC_DEBUG=1` prints per-step base,
    drafts, Ld argmax, r, next and draft/verify/step timings.
- **Correctness validation (greedy ids / text identical to `--spec off`):**
  * 30B IQ3_XXS p2 ctx4096 f16 64-gen, draft k=4: ids identical (64/64).
  * 30B IQ3_XXS p2 16-gen prompt-lookup: ids identical.
  * `--stop-id 3974`: both emit only `[576]`; max-new=3: both emit
    `[576,3974,13876]`; non-greedy `--temp 0.7 --seed 1` 8-gen with draft
    loaded: ids identical `[576,3974,13876,38835,34208,916,279,15678]`.
  * dense 0.6B numeric-pattern prompt 32-gen prompt-lookup: ids identical;
    repetitive-sentence prompt 64-gen: ids identical.
  * ERNIE numeric-pattern prompt 24-gen prompt-lookup (exercises
    `prefill_grouped_chunk_ernie` capture): ids identical.
  * `cargo test --workspace` passes, including 2 new `spec_tests`
    (`prompt_lookup_draft` most-recent match, overlap/miss/edge cases).
- **Measured performance - NOT a speed win with the current verifier:**
  * 30B IQ3_XXS ctx4096 f16 p2 64-gen: baseline **30.7 t/s** (2085 ms,
    32.6 ms/tok, 54 slots, hit 86.2 %) vs draft k=4 **13.8 t/s** (4632 ms,
    72.4 ms/tok, 45 slots, hit 82.3 %, accepted 50/55). `INF_SPEC_DEBUG`:
    each 5-token step = draft 25-29 ms + verify 249-270 ms + rest 35-38 ms;
    `INF_MOE_PROF` on the verify chunk m=4: attn+router 42.7 ms, FFN+copies
    264.6 ms, uploaded 590 MB (DMA ~88 ms). Compare ~163 ms for 4 baseline
    decode steps. The grouped small-m FFN path pads each expert group into an
    8- or 16-token tile (counts 1-4 here) and runs with very low occupancy;
    it is ~2x slower per token than decode, not faster.
  * 30B IQ p2 16-gen: baseline 28.7 t/s (556.8 ms, 34.8 ms/tok) vs prompt
    lookup 17.3 t/s (923.4 ms, 57.7 ms/tok).
  * ERNIE numeric prompt 24-gen (no profile, kv f16): baseline 25.4 t/s
    (944.9 ms, 39.4 ms/tok) vs prompt lookup 11.7 t/s (2044.8 ms, 85.2 ms/tok),
    drafted 28 / accepted 16 (57.1 %), ids identical.
  * dense 0.6B numeric prompt 32-gen: baseline 146.2 t/s (218.9 ms, 6.8 ms/tok)
    vs prompt lookup 92.0 t/s (348.0 ms, 10.9 ms/tok), drafted 41 / accepted 22
    (53.7 %), ids identical. Dense verify m=4 takes 24.2 ms for 4 tokens vs
    ~27 ms for 4 decode steps (the 16-token GEMM tile wastes 4x at m=4);
    draft/verify setup and rejected-draft work dominate.
  * Repetitive-sentence dense prompt 64-gen: 145.3 -> 114.5 t/s (34 drafted,
    11 accepted = 32.4 %); prompt lookup only wins when the model repeats
    verbatim, and even then the verifier must be cheaper than k decode steps.
- **Conclusion / next:** spec v1 is safe, opt-in, and greedy-exact, but is
  slower on this engine because target decode is compute/launch-bound at high
  hit and the only available verifier (batched prefill/grouped chunk) is much
  slower per token for small m than decode. A speedup would need a
  decode-shaped / fused verifier (or MTP/DFlash draft with tiny draft cost) and
  a larger effective batch; kept default-off for now. Next: revisit CPU-share
  with a persistent pool + exposed-stall measurement, then qwen35moe/MTP and
  qwen4exp/split-GGUF.

