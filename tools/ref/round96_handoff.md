# Round 96 handoff — Muse hybrid tuning: 2-row IQ3_XXS, greedy layer fit, AVX2 attention, Q8_K-aligned GPU activations

Goal `goal-a399587e-7485-4fde-a420-e05587f1c2f2` ("push Muse hybrid toward/above
llama -ngl31"), round 1 used. HEAD before this round: `7c5869b` (round 95).
All work is on the Muse hybrid path; Qwen4 is only re-verified (shared IQ
shader changed).

## 1. What landed

- **2-row-per-wave IQ3_XXS GEMV** (`shaders/gemv_iq.comp`, dispatch in `lib.rs`):
  for `in_dim > 512`, each wave computes two output rows with the 32-value x
  slice loaded once (`iq3xxs_pair`). 4-row was tried and was slower (register
  pressure: 0.77 vs 0.49 ms/gemv) -> kept 2-row. Microbench (`muse_gemv_bench`,
  ignored test in `muse_gpu.rs`): FFN gate/up 19968x6656 0.72 -> **0.48 ms**
  (71 -> 106 GB/s), down 6656x19968 0.86 -> **0.51 ms** (59 -> 101 GB/s), wq
  4096x6656 0.31 -> **0.14 ms** (33 -> 74 GB/s). Q5_K head unchanged (8.3 ms,
  111 GB/s). Qwen4 GPU path re-verified.
- **Greedy VRAM fit** (`MuseGpu::open`, `MuseCpu::new_with_ngl`): one pass
  allocates layers 0..ngl until a layer allocation fails, then adds the Q5_K
  head only if it still fits; never uploads a rejected prefix repeatedly. If
  neither fits, CPU-only. Auto default = **31 layers + GPU head when VRAM
  allows** (matches CPU ids on the short and 24-token checks); `--ngl 0` =
  CPU-only; `--ngl 40` requests max layers (37 + CPU head when ~7 GiB free;
  faster, but f32/Q8_K near-ties can flip). `INF_MUSE_GPU_PROF/DEBUG` report
  the chosen split; `INF_MUSE_GPU_HEAD=0` keeps the head on CPU.
- **AVX2/FMA attention** (`attention_avx2` in `muse_cpu.rs`): 8-wide q·k dots
  and 8-wide weighted V sums; unit test `attention_avx2_matches_scalar` (max
  diff < 2e-5). Used by CPU decode, prefill and GPU-layer host attention.
  At context ~220: CPU attention stage 57 -> 37 ms; CPU decode 490 -> 440 ms;
  hybrid (38 layers) 300 -> 238 ms. Long prompt prefill 14.2-16.6 -> ~13.3 s.
- **Q8_K-aligned GPU activations** (`q8k_dequant` + `gpu_input`): the CPU
  kernels quantize activations to Q8_K before IQ3_XXS/Q5_K dots; the GPU now
  receives the same block-scaled int8 activation values (dequantized to f32)
  for q/k/v/gate, wo, FFN and GPU head inputs. `INF_MUSE_Q8K=0` sends raw f32
  for A/B. This keeps hybrid logits on the same side of near-ties as CPU at
  the default split (see §3).
- **rmsnorm AVX2 was tried and reverted**: it shifted the 24-token greedy run
  at token 20 (near-tie) and gave no measurable speedup; scalar rmsnorm is
  kept for numeric stability.
- `--ngl` default restored to 31 in `Session` (max-layers default made the
  default short prompt pick "France" instead of "Italy" at a near-tie);
  help text updated; `capabilities.rs` offload card updated.

## 2. Measurements (RX 6600M, same window; VRAM fluctuates with desktop apps)

Clean window (~7.3 GiB free), `bench` (2 prompts x 2 runs x 32 gen):

| config | prompt run1 (6/14 tok) | gen ms/tok | gen t/s |
|---|---|---|---|
| CPU-only `--ngl 0` | 887 / 1209-1435 ms | 414-424 | 2.39 |
| default (`--ngl 31` + GPU head) | 924 / 1245-1271 ms | **234-237** | 4.24 (1.78x CPU) |
| `--ngl 40` (37 + CPU head) | 1012 / 1321-1346 ms | 230-239 | 4.28 (1.80x CPU) |

So max layers + CPU head is now **not** faster than 31 + GPU head in steady
state (bench); default 31 is kept for parity and simplicity.

Runs: default short 16-gen 251.5 ms/step (253-276 across runs); default 24-gen
259.8-275.4 vs CPU 536.4 (1.9-2.1x); p2 base 16-gen 249.9 (CPU ~430-490);
`--ngl 40` short 16-gen 232.3, 24-gen 231.1-235.9, p2 230.3.
Long context (~220 tokens, `--ctx 2048`): CPU 438-455 ms/step; hybrid default
31 250-270 ms/step; hybrid 38 layers 234-242 ms/step; CPU attention stage
57 -> 37 ms with AVX2; prompt unchanged ~13.3-13.7 s (CPU prefill).
Spec: prompt-lookup 15/15 accepted, 16-gen 2544 ms (159 ms/step); DFlash k14
p2 14/14 accepted, ids exact, 16-gen 2504 ms (156.5 ms/step) — still slightly
slower than CPU-only DFlash (~2032 ms) because verify + taps stay CPU.
Serve default 31: `Paris. The capital of Italy is Rome`, 2919 ms cold, req
~1.7-1.9 s warm (earlier round-95 window).

VRAM-pressure window (~4 GiB free; Chrome/Steam): default 31 greedily selected
**19 layers + CPU head**, bench 362-405 ms/tok (2.63 t/s) vs CPU 489-519
ms/tok (2.00 t/s) = **1.32x**; `--ngl 40` selected 18 layers (362-443 ms/tok).
This is the main practical limit on a desktop that holds 2-3 GiB VRAM.

llama.cpp b13171 Vulkan `-ngl 31 -c 2048`: in the quiet early window
**200-216 ms/step** (4.6-5.0 t/s), prompt 197-202 ms/tok. Later windows were
noisy/VRAM-contended (347-374 ms/step; one sweep 321/570/514 for ngl 20/25/31),
so no clean same-window head-to-head was obtainable. Our best hybrid
(218-246 ms/step) is within ~5-15% of llama's best window; our prompt prefill
is comparable/faster (924-1271 ms for 6/14 tok vs llama 1190-1500 ms for 6).

## 3. Numeric parity (important)

The hybrid path is f32 GPU GEMV + Q8_K-dequantized activations + host f32
attention/norms, while CPU-only is integer-dot Q8_K on every IQ matrix. They
agree to ~1e-6..1e-4 logits, but **near-ties can flip, and the flip depends on
the layer split**:

- Default `--ngl 31` (+ GPU or CPU head): short 16-gen ids
  `[13796,26,589,7963,323,26049,373,30827,26,589,7963,323,31154,373,19305,26]`
  exact vs CPU; p2 16-gen ids exact; 24-gen ids exact; DFlash 14/14 + exact;
  prompt-lookup 15/15; serve "Paris. The capital of Italy is Rome".
- `--ngl 40` (37 + CPU head): short token 6 flips France (11698) vs Italy
  (26049); 24-gen token 18 flips. `--ngl 30/32/36` flip 24-gen at token 18;
  `--ngl 27/34` flip short; `--ngl 31` was the split that matched both checks.
  `r97_scan.py` prints the full matrix.
- `INF_MUSE_Q8K=0` (raw f32 activations) flips the short prompt at 36 layers;
  default `=1` is closer to CPU.
- Strict numeric parity reference = `--ngl 0` (CPU-only). Documented parity
  targets (short 8, p2 16, DFlash, prompt-lookup) hold at default 31.

## 4. Tests / verification

- `cargo test --release --workspace` green: engine **44 passed + 8 ignored**
  (new `attention_avx2_matches_scalar`; `muse_gemv_bench` ignored), gguf 7,
  model 1, serve 6, tokenizer 2.
- Qwen4: model now lives at `S:\qwen4\qwen4-35b-iq3\` (moved by the user; the
  oracle test's hardcoded old path now fails). Verified with `run` on the new
  path + `--dump-logits`: ids `[11751,13,561,6511,314,9338,369,11751]`, logits
  17.591295 / 16.203796 / 16.121712 (expected 17.591295/16.203794/16.121710,
  <=2e-6 drift), prompt 234.5 ms / decode 53.3 ms per step (in range).
- Artifacts: `r97_gemv_base.err`/`r97_gemv_2row*.err` (kernel bench),
  `r97_free_bench_*.err/out` (clean bench), `r97_bench_*.err/out` (VRAM
  pressure), `r97_avx_long_*.err` (ctx 220), `r97_long31.err`,
  `r97_fin_*.err/out`, `r97_ngl31_*`, `r97_workspace_final2.txt`,
  `r97_scan.py`, `r97_muse_tests.txt`, `r97_serve2.*`, `r97_qwen4_run.*`.

## 5. Next levers

1. **GPU attention + KV in VRAM**: at ctx 2048 host attention for 37 GPU
   layers costs ~150-200 ms/token and reads host KV with 16x head reuse; GPU
   VRAM KV + a GQA/SWA attention shader would cut that to ~20-30 ms and remove
   q/k/v/attn transfers. Costs ~4-8 MB VRAM/layer (ctx 4096), so 1-2 fewer
   layers; sync with prefill/snapshots/verify needed.
2. **GPU spec verify / prompt pass**: batched GEMV->GEMM for IQ3_XXS/Q4_K/Q5_K
   and state handling; makes DFlash faster than CPU-only and enables longer
   prompt gains; also the stepping stone to MTP.
3. **Faster CPU layers**: 21 CPU layers at default 31 are ~200 ms/token; our
   AVX2 IQ3_XXS/Q8_K decode path is ~19 GB/s vs llama CPU ~25 GB/s. Optimizing
   `iq3xxs_dot_q8k`/`gemm_iq3xxs` (row blocking, thread pool scheduling) is the
   direct lever to reduce the remaining CPU share without more VRAM.
4. **Fused qkv/FFN launches** (~5 ms), **auto-fit against actual free VRAM**
   (currently greedy probe already adapts; could query and skip failed alloc).
