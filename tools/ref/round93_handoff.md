# Round 93 handoff — Qwen4 GEMV lane utilization for small in_dim; f16 mHC experiment reverted

Goal `goal-4a40d722-1fd8-4e37-855b-7b98daea3a9f` (phase 2, round 4/8 used). Warm decode
41.7 -> 40.8 ms/step (24.5 t/s), warm prompt 235 -> 228 ms; cold prompt 381-457 ms,
cold decode 50.5-55.0 ms/step. Ids 8/8 match llama CPU-only; tests green.

## What landed
- **Q8_0 GEMV small-in_dim path** (`shaders/gemv_q8_0.comp`): the old kernel was
  one wave32 per row with lane = block index; for `in_dim=256` (mHC up, nblocks=8)
  only 8 of 32 lanes worked (4x waste). For `nblocks <= 8` the kernel now runs
  4 rows per wave (8 lanes per row, each lane owns one 32-value block, shared-
  memory reduction over the 8 lanes). `dispatch_gemv` uses grid
  `out_dim.div_ceil(4)` when `Q8_0 && in_dim <= 256`. (Non-Q8_0/other shapes keep
  the old path.)
- **IQ / extra-IQ GEMV small-in_dim path** (`gemv_iq.comp`, `gemv_iq_extra.comp`):
  for `in_dim=512` (MoE down, nblocks=2) only 16 of 32 lanes worked. Refactored
  the per-block body into helper functions (`iq_block_dot`/`extra_block_dot`);
  for `nblocks <= 2` each wave computes 2 rows (16 lanes per row, half-wave
  shared-memory reduction). `dispatch_gemv`/`dispatch_gemv_extra` use grid
  `out_dim.div_ceil(2)` when `in_dim <= 512`.
- Result: warm prompt 235 -> 228 ms, warm decode 41.7 -> 40.8 ms; profile
  gdn_ffn 25.8 -> 25.2, moe 12.0 -> 11.8. The gain is ~1 ms, not the 5-7 ms
  hoped: these kernels are also conversion/compute-bound, not purely lane-bound.
- `INF_QWEN4_EXP_TYPES` additionally prints QSA projection types
  (`idx_q/idx_k BF16`, `wq IQ4_XS/Q4_K`, `wk/wv BF16`, `wo Q5_K/Q4_K`) and GDN
  qkv/out types (Q4_K/Q5_K/IQ4_XS etc.).

## Reverted experiment: f16 mHC weights
- Hypothesis: Q8_0 mHC up/down (80 reads x 4.2 MB = 336 MB/token) are slow in
  the Q8 kernel; a `gemv_f16` kernel (2 f16 per word, 1 wave/row) plus f16
  copies of `hc_*_down_inject`/`hc_*_up` built at open (load via
  `load_tensor_f32` -> `f32_to_f16`, +680 MB VRAM) might run at memory speed.
- Result: **worse** — warm prompt 246 ms / decode 43.5 ms (vs 228/40.7), load
  ready 10.5 s vs ~9.2 s, and logits drifted noticeably (top-1 17.573 vs
  17.591; 5th token changed) because f16 rounding of the Q8 products is lossy.
  Reverted completely (shader, kernel, F16 dispatch, f16 buffer/sets, mHC
  type-check); Q8_0 mHC path restored. Lesson: the Q8 mHC cost is not a simple
  conversion bottleneck and extra VRAM pressure hurts; do not retry f16/bf16
  upcast without a real throughput measurement.
- Remaining measured profile (traced ~46.1 ms): gdn_ffn 25.2 (30 GDN layers
  incl. FFN+router), qsa_proj 2.83 + qsa_host 0.7 (10 QSA layers), ffn_mix 2.0
  (QSA wo+combine+FFN+router), moe 11.8, head 2.24, ple 1.0, comb 0.

## Numbers (same window; no GW2)
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` x3 | 457.3 / 398.7 / 380.5 ms (91.5 / 79.7 / 76.1 ms/tok) | 51.4 / 50.5 / 55.0 ms/step | 0.87 / 0.80 / 0.82 s |
| bench run0 | 391.5 ms (78.3 ms/tok) | 50.1 ms/tok | — |
| warm bench run1-4 | 227.9-229.8 ms = **45.6-46.0 ms/tok** (21.8-21.9 t/s) | **40.6-41.0 ms/step** (24.4-24.6 t/s) | **~0.558-0.566 s** |
| serve | req0 0.847 s cold; req1 0.561 s warm | | |

- Round-93 vs 92: warm prompt 235 -> 228 ms (-3.0%); warm decode 41.75 ->
  40.8 ms (-2.3%); warm total 0.577 -> 0.562 s; cold prompt 384-464 ->
  381-457 ms; cold total 0.79-0.88 -> 0.80-0.87 s; serve 0.849/0.576 ->
  0.847/0.561 s; profile gdn_ffn 25.8 -> 25.2, moe 12.0 -> 11.8.
- **vs llama GPU** (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, 433-444
  ms/tok prompt, 140.3 ms/step; warm 1.27 s, 64.4-65.8 ms/tok, 140.1-140.3):
  cold prompt **4.7-5.8x**, warm prompt **1.40-1.43x**, decode **3.42-3.45x**,
  cold total **3.7-4.1x**, warm total **2.24-2.28x** faster.
- **vs best llama CPU-only** (prompt 66.3-68.5 ms/tok, decode 102.9-108.3,
  wall 1.10-1.13 s): cold prompt 1.11-1.38x slower; cold decode **1.87-2.14x**
  / cold total **1.27-1.41x** faster; warm prompt **1.44-1.50x**, warm decode
  **2.51-2.67x**, warm total **1.95-2.03x** faster.

## Correctness / tests
- ids `[11751,13,561,6511,314,9338,369,11751]`; logits after lane changes
  `17.591295, 16.203794, 16.121710, 15.904131, 15.318512` (reduction order
  change, +/-2e-6; ids/rank identical, 8/8 match llama CPU-only).
- `cargo test --release --workspace`: engine 43 + 7 ignored, gguf 7, model 1,
  serve 6, tokenizer 2; exit 0. GPU oracle 11.91 s; CPU oracle 46.32 s.
- serve req0 0.847 s / req1 0.561 s, text ` Paris. The capital of France is Paris`.
- One leftover serve process killed after the script; verify none.

## Artifacts
- `r93_lane_run.*`, `r93_lane_bench.err`, `r93_lane_prof.err`,
  `r93_revert_bench.err`, `r93_f16_run.*`, `r93_f16_bench.err`,
  `r93_f16.py`, `r93_f16_revert.py`, `r93_build_qsa.err`, `r93_qsatypes.*`,
  `r93_cold{1..3}.*`, `r93_final_bench.err`, `r93_final_prof.err`,
  `r93_workspace.txt`, `r93_gpu_oracle.txt`, `r93_cpu_oracle.txt`,
  `r93_serve.*`, `r93_serve_query.py`, `r93_docs.py`, `round93_handoff.md`.
- Modified: `shaders/gemv_q8_0.comp`, `shaders/gemv_iq.comp`,
  `shaders/gemv_iq_extra.comp`; `crates/inferdna2-engine/src/lib.rs` (grids);
  `crates/inferdna2-engine/src/qwen4_gpu.rs` (debug type prints only);
  deleted `shaders/gemv_f16.comp` (reverted).

## Next (goal active; 4/8 rounds used)
1. **MTP (blk.40) / GPU prompt batching** — still not implemented. Honest
   assessment: a draft head forward is feasible (tensors exist), but without a
   batched verifier over stateful GDN/QSA layers it cannot speed up decode
   (sequential verify = same target steps + draft overhead). A real speedup
   needs either (a) multi-token batched GDN/QSA/mHC update kernels, or (b)
   unrolling k draft tokens' per-token steps into one submit and accepting the
   latency-only win. Given ~4 rounds left, the realistic path is to document
   this analysis + a concrete design, or attempt a minimal batched verify if
   time permits.
2. **Kernel throughput**: BF16 head GEMV runs ~200 GB/s while quant GEMV
   kernels run ~30-40 GB/s; Q4_K r4 is the fastest Q4 path. Further ideas:
   r4-style variants for Q5_K/Q6_K/IQ; integer-dot (dp4a) with quantized x
   (changes numerics; risk id drift, especially step-8 near-tie); batching
   rows per wave for other small-in_dim shapes (e.g. Q5_K/Q6_K with in 512/256
   — GDN ssm_out in 4096 fine; head up is BF16 in 256 fine).
3. Cold prompt 381-457 vs warm 228 ms: expert-cache miss copies (~8 MB/layer
   on first use) + buildup; consider warm-up/prefetch or cache policy; cold
   decode 50.5-55.0 vs warm 40.8.
4. PLE ~1.0 ms: `ple_pipe` reads F32 key/value matrices (~83 MB/token);
   F16/BF16 upcast could halve bytes but accuracy/speed tradeoff unknown
   (head BF16 kernel is fast; f16 kernel experiment was slow).
