# Round 88 handoff — Qwen4 GDN/mHC GPU pipelines + cache64; baseline correction (llama CPU-only)

Goal: Qwen4-35B-A3B bring-up (goal-18dd0681, round 6/8). **Big speed jump this
round; important baseline correction:** llama.cpp **CPU-only** (`-ngl 0`) is
the fastest valid llama configuration on this 8 GB-VRAM / 96 GB-RAM machine,
not `-ngl 99`. Against it, Qwen4 is now **faster on decode** (98.8-100.1 vs
103.8-107.3 ms/step, 1.04-1.07x), but **slower on prompt** (97-99 vs 66-70
ms/tok, 1.4x) and **prompt+gen total** (1.28-1.30 vs 1.13 s, ~1.13x). The
overall "faster than llama" goal is **not yet met**; goal stays active.
Parity improved: our 8/8 greedy ids now **match llama CPU-only exactly**;
llama Vulkan (`-ngl 99`) differs only at the step-8 top-2 near-tie (`524`).

## What landed
- **`qwen4_gpu.rs` — GDN layer on GPU in one submit** (`gdn_step_pipe`):
  - Per recurrent layer f32 aux buffer (`ssm_conv1d` [8192x4]=128 KiB,
    `ssm_dt.bias` 32, `ssm_a` 32, `ssm_norm.weight` 128 f32; word offsets
    `gdn_aux_off[l]`); raw F32 tensors from GGUF (asserts type F32).
  - Dense-buffer GEMVs: qkv [12288,2048] (`gemv_q4k/_r4|q5k|iq` per layer),
    beta/alpha [64,2048] (`gemv_bf16`), ssm_out [2048,4096]
    (`gemv_q6k|q4k|q5k|iq`); per-layer sets created at open via
    `gemv_kernel()` matching `dispatch_gemv`.
  - `q35_conv` (push `[aux_conv, l*conv_stride, 8192, 4, 1]`) ->
    `q35_delta` (bindings W=aux, Y=y, ALPHA=ba@rank*4, BETA=ba@0,
    STATE=delta_state, OUT=dout; push `[l*delta_stride, dt_off, a_off,
    eps, 16, 32, 128, 1]`) -> `q4_gnorm` (bindings dout, z=qkvz@conv_ch*4,
    W=aux, OUT=gn; push `[norm_off, eps, 32, 128, 1]`) -> ssm_out GEMV ->
    gdn_out host-visible.
  - VRAM state: conv `30*8192*3 f32` = 2.95 MiB, delta `30*32*128*128 f32`
    = 62.9 MiB, zeroed with `cmd_fill_buffer` at open and on
    `Qwen4Cpu::reset()` via `gpu.reset_gdn()`.
  - `Qwen4Cpu` GDN GPU branch = `gpu.gdn_step_pipe(l, &attn_mix.mixed, eps)?`
    (host `gdn_pre`/`dense_batch` no longer used on GPU path).
- **`qwen4_gpu.rs` — mHC read on GPU in one submit** (`mhc_mix_pipe`):
  `mhc_norm` -> down GEMV (Q8_0 from dense, W push offset) -> `mhc_lo`
  (SiLU + inject split, 1/hc) -> up GEMV (Q8_0) -> `mhc_mixed` (sigmoid-gated
  stream mean). Host writes residual + per-stream norm gamma (2x32 KiB) to
  mapped buffers and reads `mixed[2048]` + `inject[4]`; combine stays host.
  Scratch buffers/sets allocated at open; `mhc_mix_gpu` now one call.
- **`qwen4exp.rs`**: `ple_layer` key/value use row-parallel `matvec_rows`
  (bit-identical per-row order); PLE ~10 ms -> ~2 ms.
- **Expert cache**: `CACHE_SLOTS` 32 -> **64** (2,887 MiB). 96 slots failed
  `vkAllocateMemory` (4,086,869,776 B = 4.23 GiB) and fell back to CPU;
  reverted. 64 active VRAM: cache 2,887 + dense 1,173 + head 398 + shared
  128 + mHC/GDN scratch/state ~90 = ~4.7 GiB; load ready 8.4-8.5 s GPU +
  2.4 s CPU dense.
- `Qwen4Gpu::open` new params `hc, lo_rank, eps, ssm_groups, ssm_rank,
  ssm_state, ssm_conv` (from `qwen4` config in `Qwen4Cpu::open_impl`).
- No changes to `Runner`/`Session`/CLI this round; `run`, `bench`, `serve`,
  `chat` still work (all tested earlier; `run` oracle + GPU oracle tested).

## Correctness / parity
- Default CLI `run` prompt ids `[760,6511,314,9338,369]` -> ids
  `[11751,13,561,6511,314,9338,369,11751]`; top5 logits `17.591293`,
  `16.203793`, `16.121712`, `15.904129`, `15.318514` (CPU ref same, within
  ~1e-5).
- **llama CPU-only matches 8/8**: `-ngl 0 -t 8` and `-t 16` both produce
  `[11751,13,561,6511,314,9338,369,11751]`; step-8 top5 `11751 -1.094`,
  `524 -1.359`. Ours step8 `11751 -0.980`, `524 -1.109` (same order).
  llama Vulkan `-ngl 99` picks `524` at that near-tie (earlier oracle).
- `--spec-type draft-mtp` in b13413 on this IQ3_XXS model is **wrong**:
  both `-ngl 0` and `-ngl 42` emit `Paris. The capital of Germany is
  Berlin` (ids `[...,9564,369,19241]`), and it's slower (`-ngl 0`: prompt
  116 ms/tok, decode 92.9 ms/tok; `-ngl 42`: prompt 866, decode 241 ms/tok).
  Excluded as invalid baseline; note for user's launcher expectations.
- Ignored tests: `qwen4_cpu_oracle_matches_llama` **46.16 s** (CPU ref;
  `ple_layer` parallel bit-identical, GDN/mHC pipelines GPU-only), 
  `qwen4_gpu_oracle_matches_llama` **14.44 s**.
- `cargo test --release --workspace` exit 0 (`r88_workspace_tests.txt`):
  engine **43 passed + 7 ignored**, gguf 7, model 1, serve 6, tokenizer 2.

## Timing (2 default runs; RX 6600M, no GW2, Windows; warm page cache)
Qwen4 (ours): prompt **485.7 / 495.7 ms** for 5 tok = 97.1 / 99.1 ms/tok
(10.3 / 10.1 t/s); gen **790.8 / 800.9 ms** for 8 = **98.8 / 100.1
ms/step** (10.1 / 10.0 t/s); prompt+gen 1.28-1.30 s.
- vs same-window llama CPU-only `-t 8` (`r88_llama_cpu_t8.*`): prompt
  70.31 ms/tok (14.22 t/s), decode 103.81 ms/tok (9.63 t/s), wall 1.128 s.
- vs llama CPU-only `-t 16` (`r88_llama_cpu_t16.*`): prompt 66.16 ms/tok
  (15.12 t/s), decode 107.34 ms/tok (9.32 t/s), wall 1.139 s.
- **Verdict vs best llama**: decode **1.04-1.07x faster**; prompt **1.4x
  slower**; prompt+gen **~1.13x slower**.
- vs llama `-ngl 99 -t 16` (earlier same window): prompt 458.4 ms/tok,
  decode 160.6 ms/tok, wall 3.474 s -> ours **4.6-4.7x faster prompt, 1.6x
  faster decode, ~2.7x faster prompt+gen**.
- Round-88 improvement: decode 120.6 -> 98.8-100.1 ms/step (~1.21x);
  prompt 610 -> 485-496 ms (~1.24x); total 1.575 -> 1.28 s.
- Profile trace (~30 ms overhead): pos0 0.20 s (attn 0.06, moe 0.11, ffn
  0.02, ple 0.01); steady steps attn 0.03-0.04, moe 0.07-0.09, ffn 0.01,
  ple 0.01. Still dominated by MoE (copy on cache misses + GEMV batches)
  and host QSA + per-mix mHC submit/upload.

## Next round (7/8) to try to beat best llama overall
1. **PLE on GPU** (test pipeline at `qwen4exp.rs` ~2377+ validated; key/value
   as gemv_bf16 from dense or f32 buffer; existing `ple_gate`/
   `ple_norm_gated`/`ple_conv_add` kernels + aux norms) -> save ~7-8 ms/token
   (prompt ~35 ms, gen ~60 ms), pushing prompt to ~86-90 ms/tok and total to
   ~1.15-1.18 s.
2. **Merge MoE cache-miss copy into the gate/up batch submit** (cut one
   submit per miss layer) and/or increase hit rate with 80 slots if alloc
   succeeds (64=2,887 MiB; 96 failed 4.23 GiB; 80≈3,610 MiB maybe).
3. **Pre-warm descriptors/shaders at load** (first token ~0.20 s vs steady
   ~0.13 s trace; ~80-100 ms of prompt): moving warmup to load speeds
   `run` prompt and does not change end-to-end wall much; measure both.
4. **QSA host attention/QK proj** (~10 layers) and **fused/grouped MoE**
   (`moe_gate_up_silu_iq` for IQ2_S/IQ3_XXS/IQ3_S, `moe_down_accum_iq`) could
   cut the remaining ~0.07-0.09 s MoE.
5. If any prompt+total gain is achieved, re-run same-window llama CPU-only
   `-t 8`/`-t 16` and update docs/README/STRETCH; only then mark goal
   complete (currently overall target open).

## Artifacts
- `r88_build.err`, `r88_check.err`, `r88_run.err`, `r88_run2.{out,err}`,
  `r88_final1/2.{out,err}` (final 2-run benchmark), `r88_stage{,2}.err`,
  `r88_c96.*` (96-slot alloc failure / CPU fallback), `r88_gpu_oracle.txt`
  (14.44 s), `r88_cpu_oracle.txt` (46.16 s), `r88_workspace_tests.txt`.
- llama CPU-only: `r88_llama_cpu_t8.{err,out}`, `r88_llama_cpu_t16.{err,out}`
  (query scripts `r88_llama_cpu_t*.py`), MTP wrong-output runs:
  `r88_llama_mtp.{err,out}`, `r88_llama_mtp_result.json`,
  `r88_llama_cpu_mtp.{err,out}`, `r88_llama_mtp_query.py`,
  `r88_llama_cpu_mtp_query.py`.
- `r88_mhc.py`, `r88_docs.py`, `round88_handoff.md`.
