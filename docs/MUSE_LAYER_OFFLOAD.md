# Muse-Glimmer-1.5-30B layer offload (rounds 95-97)

Status: **implemented (round 95), tuned (round 96), GPU attention/KV (round 97)**.
The Muse text decoder runs the first `ngl` decoder layers' projections, FFN and
(when VRAM allows) the 924 MiB Q5_K LM head on Vulkan; round 97 also runs
qk-norm/RoPE, causal GQA/SWA attention and the KV cache for those layers in
VRAM when the context reaches `INF_MUSE_GPU_ATTN_MIN` (default 64). Below that
threshold (short prompts) the host attention path keeps the round-96 numerics
for id parity. Host norms, snapshots/prefix reuse and CPU prefill/verify remain
host-side. Details in the round-96 and round-97 sections below.

## Why

Muse-Glimmer-1.5-30B is a 52-layer dense model (~10.4 GiB body with IQ3_XXS
FFN/attention and Q4_K K/V, IQ3_S embedding, Q5_K 924 MiB head). It does not fit
the RX 6600M's 8 GiB VRAM, so the original backend was CPU-only (AVX2, mmap
weights). For a dense model there is no expert sparsity to exploit: a layer
offload is the right tier — first `ngl` layers resident in VRAM, the rest run on
the CPU while the whole file stays in RAM/page cache behind mmap.

Reference on this machine: local llama.cpp b13171 Vulkan `-ngl 31 -c 2048` on
the same GGUF ran prompt **197–202 ms/tok** and decode **200–216 ms/step**
(4.6–5.0 t/s), correct text; `-ngl 0` CPU was 387–406 ms/step; `-ngl 32+`
regressed (435–728 ms/step), and `-c 4096` / `-fa on` also regressed. Our
CPU-only Muse was 450–460 ms/step (run) / 535–547 ms/step (bench).

## Design (`muse_gpu.rs`, `muse_cpu.rs`)

- `MuseCpu::new_with_ngl(g, ctx, ngl)` opens a `MuseGpu` for a prefix of layers.
  `--ngl N` selects the requested split; `--ngl 0` is CPU-only. The default is
  **31 layers + GPU head when it fits** (chosen for id parity: it matches CPU
  greedy ids on the short and 24-token checks); `--ngl 40` requests the maximum
  layers that fit (~37 + CPU head on an empty 8 GiB card; faster, but f32-vs-Q8_K
  near-ties can flip). `INF_MUSE_NGL` and `INF_MUSE_GPU_HEAD=0` also work.
- **Weights**: all eight matrices of a layer (wq/wgate/wo IQ3_XXS, wk/wv Q4_K,
  ffn_gate/up/down IQ3_XXS) are packed into **one device allocation** per layer
  (256-byte aligned slices, IQ lookup tables appended once), 185.8 MB/layer.
  The Q5_K head is one 924.6 MB allocation. Packing one buffer per layer (not
  one per matrix) avoids VRAM fragmentation and makes the failure mode clean.
- **Per offloaded layer, decode (`forward_one`)**:
  1. host `attn_norm` → upload x (26 KB) → one submit: `wq`, `wgate`, `wk`,
     `wv` GEMVs → download q/k/v/gate (34 KB).
  2. host qk-norm, NORM RoPE on SWA layers, store K/V in the host KV cache,
     causal GQA/SWA attention, sigmoid output gate → upload attn (16 KB) →
     submit `wo` → download proj (26 KB); host post-attn norm + residual.
  3. host `ffn_norm` → upload x → one submit: `ffn_gate` + `ffn_up` GEMVs,
     `silu_mul` (existing shader), barrier, `ffn_down` GEMV → download down
     (26 KB); host post-FFN norm + residual.
- **Head**: when offloaded (`INF_MUSE_GPU_HEAD` not `0`), host final RMSNorm →
  upload x → Q5_K GEMV (202048×6656, 924 MB, ~8.3 ms GPU) → download logits
  (808 KB); host applies `logit_scale` + tanh softcap as before.
- **Unchanged paths**: prompt prefill (`forward_chunk_opts`, batched layer-major
  CPU), speculative verification (`verify_drafts` / `verify_anchor_drafts`),
  DFlash2 taps, snapshots/rollback, prefix cache and vision image injection all
  stay on the CPU path; the GPU only accelerates single-token decode. KV for
  all layers (including offloaded ones) remains in the host `kcache`/`vcache`,
  so snapshots and rollback are bit-for-bit the existing state format.
- **IQ3_XXS kernel**: `shaders/gemv_iq.comp` caches the IQ3_XXS ksigns (128 B) and
  grid (1 KiB) tables in shared memory per workgroup, and for `in_dim > 512`
  computes **two output rows per wave** with the 32-value x slice loaded once
  (`iq3xxs_pair`). 4-row was tried and was slower (register pressure).
  Microbench (`muse_gemv_bench`, ignored test in `muse_gpu.rs`): FFN gate/up
  19968x6656 0.72 -> **0.48 ms** (71 -> 106 GB/s), down 6656x19968 0.86 ->
  **0.51 ms** (59 -> 101 GB/s), wq 4096x6656 0.31 -> **0.14 ms** (33 -> 74 GB/s);
  the Q5_K head is unchanged at 8.3 ms / 111 GB/s.
- **Greedy VRAM fit**: `MuseGpu::open` allocates layers `0..ngl` one by one until a
  layer allocation fails (or `ngl` is reached), then adds the Q5_K head only if it
  still fits. It never uploads a rejected prefix repeatedly; if nothing fits it
  returns an error and Muse runs CPU-only. The selected split is printed on
  stderr (`GPU offload: N/52 layers + GPU/CPU head (requested X, VRAM-limited)`);
  `INF_MUSE_GPU_DEBUG=1` shows each failed allocation and `INF_MUSE_GPU_PROF=1`
  shows load time.
- **Adaptive reality**: available VRAM depends on desktop apps. With ~7.3 GiB
  free: default `--ngl 31` fits 31 layers + GPU head (6.68 GiB); `--ngl 40` fits
  37 layers + CPU head (6.88 GiB); 38 layers (7.06 GiB) fails. With Chrome/Steam
  holding ~2.3-3 GiB (only ~4-5.5 GiB allocatable), default `--ngl 31` fits
  **18-28 layers + CPU head**; bench under ~4 GiB free selected 19 layers + CPU
  head (still 1.32x CPU-only).
- **AVX2/FMA attention** (`attention_avx2` in `muse_cpu.rs`): 8-wide q-k dot and
  8-wide weighted-V sums, with unit test `attention_avx2_matches_scalar`
  (diff < 2e-5). Used by CPU decode, prefill and GPU-layer host attention. At
  context ~220: CPU attention stage 57 -> 37 ms/token, CPU decode 490 -> 440
  ms/step, hybrid (38 layers) 300 -> 238 ms/step; long-prompt prefill ~14.2-16.6
  -> ~13.3 s.
- **Q8_K-aligned GPU activations** (`q8k_dequant`/`gpu_input`): the CPU kernels
  quantize activations to Q8_K (per-256-block scale + int8) before IQ3_XXS/Q5_K
  dots; the GPU now receives the same dequantized-block values for q/k/v/gate,
  `wo`, FFN and GPU-head inputs. This keeps hybrid logits on the same side of
  near-ties as CPU at the default split. `INF_MUSE_Q8K=0` sends raw f32 (A/B
  diagnostic; flips the short prompt at 36 layers).
- **rmsnorm AVX2 was tried and reverted**: it shifted the 24-token run at token
  20 (near-tie) and gave no measurable speedup; scalar rmsnorm is kept.

## Usage

```powershell
# default: 31 layers + GPU head, automatic fallback to a smaller split
inferdna2 run <Muse.gguf> --prompt "The capital of France is" --raw --max-new 8 --temp 0
# explicit split; 0 = CPU-only
inferdna2 run <Muse.gguf> ... --ngl 31
inferdna2 bench <Muse.gguf>                 # default auto split
inferdna2 bench <Muse.gguf> --ngl 0         # CPU-only baseline
inferdna2 serve <Muse.gguf> --port 8080     # serve uses the same model flags
# keep the head on CPU and fit more layers (e.g. 36) when VRAM is free
$env:INF_MUSE_GPU_HEAD=0; inferdna2 run <Muse.gguf> ... --ngl 36

# diagnostics
$env:INF_MUSE_GPU_PROF=1    # load time + layer/head selection
$env:INF_MUSE_GPU_DEBUG=1   # each failed allocation attempt before fallback
$env:INF_MUSE_PROF=1        # per-token qkv/attn/ffn/head stage ms
```

## Measurements (RX 6600M, 2026-12-22, same window)

| config | prompt | decode |
|---|---|---|
| CPU-only (`--ngl 0`) run, short 8-gen | 1.0–1.6 s (6–5 tok) | **450–460 ms/step** |
| CPU-only `bench` (2 prompts × 2 runs, 32 gen) | 1202–1579 ms (6–14 tok) | **490–547 ms/tok** (1.9 t/s) |
| hybrid `--ngl 31` + GPU head, short 8-gen, VRAM free | ~1.1–1.4 s | **251–257 ms/step** |
| hybrid `--ngl 36` + CPU head (auto fallback), short 8-gen | ~1.1–1.4 s | **247 ms/step** |
| hybrid default, `bench` (VRAM free, 31+head) | 1017–1452 ms (6–14 tok) | **278–281 ms/tok** (3.6 t/s) |
| hybrid default, `bench` (VRAM busy → 27+CPU head) | 1017–1452 ms | **326–334 ms/tok** (3.0 t/s) |
| hybrid `--ngl 32` + GPU head, 24-gen run | 1.44 s | **277 ms/step** vs CPU **433 ms/step** (1.57×) |
| llama.cpp b13171 Vulkan `-ngl 31 -c 2048` | 197–202 ms/tok | **200–216 ms/step** (4.6–5.0 t/s) |

- **vs our CPU-only**: ~1.6–1.8× decode (run 450→250–257 ms; bench 535→278–334
  ms depending on VRAM occupancy); prompt is unchanged (CPU prefill).
- **vs llama `-ngl 31`**: still ~1.25–1.35× slower on base decode; prompt is
  comparable or faster (our 14-token prefill 1.39–1.45 s vs llama's ~200 ms/tok
  figure). Gap is the remaining 21 CPU layers (~214 ms) and ~2.5–2.8 ms/GPU
  layer vs llama's ~1.3 ms.
- **Correctness**: short greedy ids `[13796,26,589,7963,323,26049,373,30827]`
  identical for `--ngl 0/4/8/16/24/28/31/32/36` and for CPU/GPU head; a 24-token
  greedy run on "Explain why the sky is blue…" matched CPU-only **24/24 ids**;
  p2 16-gen DFlash ids exact `[589,7202,27756,92637,67072,1278,290,37463,10877,
  2467,290,9943,9240,29756,11324,290]`.
- **Speculation** (verify still CPU): prompt-lookup `--spec prompt --spec-k 8`
  drafted 15, accepted 15 (100%), 16-gen 2555 ms (159.7 ms/step effective);
  DFlash2 `--spec draft --spec-k 14` on p2: 14/14 accepted, 16-gen 2375 ms —
  slower than the CPU-only 2032 ms because the verify pass (all 52 layers) and
  the taps stay on CPU; the hybrid only affects the odd single-token decode.
- **Qwen4 unaffected**: the shared `gemv_iq` LDS change was re-verified with the
  Qwen4 GPU oracle (ids `[11751,13,561,6511,314,9338,369,11751]`; cold run
  prompt 397 ms / 52.9 ms per step, in the round-94 range); workspace tests
  green (engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2).

## Round 96 measurements (RX 6600M, same window, VRAM ~7.3 GiB free)

`bench` (2 prompts x 2 runs x 32 gen):

| config | prompt run1 (6/14 tok) | gen ms/tok | gen t/s |
|---|---|---|---|
| CPU-only `--ngl 0` | 887 / 1209-1435 ms | 414-424 | 2.39 |
| default (`--ngl 31` + GPU head) | 924 / 1245-1271 ms | **234-237** | 4.24 (1.78x CPU) |
| `--ngl 40` (37 + CPU head) | 1012 / 1321-1346 ms | 230-239 | 4.28 (1.80x CPU) |

Max layers + CPU head is **not** faster than 31 + GPU head in the bench average
(parity and simplicity favour the default 31). Runs: default short 16-gen
251.5 ms/step (253-276 across runs); 24-gen 259.8-275.4 vs CPU 536.4; p2 base
16-gen 249.9 (CPU ~430-490); `--ngl 40` short 16-gen 232.3, 24-gen 231.1-235.9,
p2 230.3. Long context (~220 tokens, `--ctx 2048`): CPU 438-455 ms/step;
default 31 250-270 ms/step; 38 layers 234-242 ms/step; prompt unchanged
~13.3-13.7 s. Under ~4 GiB free VRAM default greedily selected 19 layers + CPU
head: bench 362-405 ms/tok (2.63 t/s) vs CPU 489-519 ms/tok (2.00 t/s) = 1.32x.
llama b13171 Vulkan `-ngl 31 -c 2048` in its quiet window: 200-216 ms/step
(4.6-5.0 t/s), prompt 197-202 ms/tok; later windows were system/VRAM-noisy
(347-374 ms/step), so no clean same-window head-to-head. Our best hybrid
(218-246 ms/step) is within ~5-15% of llama's best window.

### Numeric parity (near-ties)

Hybrid decode is f32 GPU GEMV + Q8_K-dequantized activations + host f32
attention/norms; CPU-only is integer-dot Q8_K on every IQ matrix. They agree to
~1e-6..1e-4, but near-ties can flip and the flip depends on the layer split:

- Default `--ngl 31`: short 16-gen ids
  `[13796,26,589,7963,323,26049,373,30827,26,589,7963,323,31154,373,19305,26]`
  exact vs CPU; p2 16-gen exact; 24-gen exact; DFlash 14/14 + exact;
  prompt-lookup 15/15; serve `Paris. The capital of Italy is Rome`.
- `--ngl 40` (37 + CPU head): short token 6 flips France (11698) vs Italy
  (26049); 24-gen token 18 flips. `--ngl 30/32/36` flip 24-gen token 18;
  `--ngl 36` keeps short; `--ngl 27/34` flip short; `--ngl 31` matched both
  checks (`tools/ref/r97_scan.py` prints the matrix).
- Strict parity reference: `--ngl 0` (CPU-only). Documented parity targets
  (short, p2, DFlash, prompt-lookup) hold at the default split.

## Round 97: GPU attention + VRAM KV for offloaded layers

**Shaders / kernels.** `muse_qkprep.comp` (10 bindings, push 32) runs one
workgroup per q/kv head: per-head RMSNorm with the layer's q/k-norm weights and
`eps`, NORM-RoPE on SWA layers, and for kv heads writes K/V into the layer's
VRAM cache (`[cache_len][n_kv][hd]`, SWA ring slot `pos % cache_len`, full
layers slot `pos`) plus post-norm/rope K and raw V to host staging (`kout`/
`vout`). `muse_attn.comp` (5 bindings, push 28) runs one workgroup per query
head with GQA head mapping and online softmax (no score buffer; works for any
ctx), causal/SWA range `start..=pos`, and applies the sigmoid output gate.
`FwdKernels` gains `muse_qkprep` and `muse_attn`.

**MuseGpu.** Per layer: K/V VRAM caches (`cache_len = min(swa_window, max_ctx)`
for SWA, `max_ctx` for full layers; 4 MB / 8 MB at ctx 4096) and uploaded
q/k-norm weights. `qkv_attn_wo` is one submit: q/k/v/gate GEMVs (device
outputs) -> `muse_qkprep` -> `muse_attn` -> `wo` (reads device attention,
writes host proj). Host receives only proj + kout/vout (2 KB/layer); the host
KV cache is still written every token so snapshots, rollback and CPU layers
stay canonical. `upload_kv(l, kc, vc, pos)` stages the host prefix in ring order
and uploads it when the VRAM cache is stale (first GPU-attention token after
prefill, crossing the threshold, after verify rollback, after snapshot restore);
normal decode does no KV upload. `qkv_host`/`wo_host` are the old host-buffer
path used below the threshold.

**Dual-path threshold.** `gpu_attn_min` (default 64; `INF_MUSE_GPU_ATTN_MIN=n`,
`INF_MUSE_GPU_ATTN=0` = host attention always): positions `< min` use host
attention (round-96 numerics), positions `>= min` use the GPU path. `gpu_kv_pos`
tracks the VRAM cache; host-mode steps mark it stale (`usize::MAX`) so crossing
the threshold or restoring a snapshot triggers one upload. This is what keeps
the short 16-gen, 24-gen and p2/DFlash greedy ids exact while giving the long
context the GPU attention path.

**Head-first greedy fit.** Requested splits `<= 32` layers reserve the GPU head
first, then fill layers (`31 + GPU head` when ~6.8 GiB is free); `--ngl 40`
fills layers first and adds the head only if room remains (`36 + CPU head` at
ctx 4096 with the VRAM KV). The default 31 + GPU head is restored under a tight
budget (KV memory had made layers-first fall back to CPU head).

**Measurements (RX 6600M, ctx 2048 unless noted).**
- bench (short ctx; host attention path): default 31 + GPU head **233-250
  ms/tok** (4.14 t/s) vs CPU 417-458 ms/tok (2.28 t/s) = **~1.8x**; `--ngl 40`
  (36 + CPU head) 231-232 ms/tok (4.32 t/s). Prompt ~1245-1402 ms for 6/14 tok
  (unchanged).
- short 16-gen 247-255 ms/step; 24-gen 254 ms/step (CPU 536 in the round-96
  window); p2 16-gen ~251 ms; DFlash k14 p2 **14/14 exact**, 2403 ms (verify
  CPU); prompt-lookup **14/14 exact**, 3183 ms (199 ms/step); serve short
  prompt "Paris. The capital of Italy is Rome", 2754 ms cold.
- **Long context (~970 tokens, prompt p2 x18)**: CPU-only 328.4 ms/step
  (prompt 59.2 s) vs hybrid default **237.3 ms/step** (prompt 58.1 s) =
  **1.38x**, ids `[200007,200022,140680]` match. At ~220 tokens hybrid default
  234-260 ms/step (prof pos 218-219: qkv 42-44, attn 17-19, ffn 189-211,
  head 10.3; GPU attention is inside qkv) vs CPU 438-455 in the earlier noisy
  window; the gap grows with ctx because the 21 CPU layers still run host
  attention (at 1k tokens that is ~37 ms/step) while the 31 GPU layers pay
  ~15-35 ms in total.
- `INF_MUSE_GPU_ATTN=0` (host attention): short 16-gen ids unchanged; VRAM KV
  is still allocated (the shaders/sets are built regardless).
- **llama b13171 Vulkan `-ngl 31 -c 2048 -t 8` at the same ~973-token prompt**
  (`tools/ref/p2_x18.txt`): prompt eval 78.84 s (81.0 ms/tok, 12.34 tok/s),
  decode **633.7 ms/token** (1.58 t/s), load 78.8 s, total 80.1 s. Our hybrid:
  prompt 58.1 s (16.7 tok/s), decode **237.3 ms/step**, load ~5.5 s, total
  ~64 s -> **2.7x faster decode and 1.36x faster prefill at ~1k ctx**. At the
  short prompt llama is still faster (200-216 ms/step in its quiet window vs
  our 233-250); our prefill is 924-1271 ms for 6/14 tok vs llama 1190-1500 ms
  for 6 tok, and llama's model load is ~79 s vs our ~5.5 s.

**Parity.** Below 64 tokens the host path gives the round-96 ids exactly:
short 16-gen `[13796,26,589,7963,323,26049,373,30827,26,589,7963,323,31154,
373,19305,26]`, 24-gen `[...20614,24,341,33386,10950,72179,17276,2639]`, p2
16-gen, DFlash 14/14, prompt-lookup 14/14, serve Italy/Rome. At/above the
threshold the GPU attention path (online softmax + f32) matched CPU ids on the
220-token and 970-token checks; as before, near-ties can flip depending on
split/length (e.g. 24-gen token 18 flipped when ALL positions used GPU
attention; the threshold avoids that for short checks). `--ngl 0` remains the
strict parity reference.

**Open in this area.** Ring wrap (ctx > 2048) was reviewed but not exercised by
a live >2048-token run; GPU prompt/spec verify (batched GEMM) is still open, so
DFlash verify stays slower than CPU-only on short p2 (2.4 s vs 2.0 s).

## What is not done / next steps

1. **GPU prompt pass / spec verify**: prefill and DFlash verify run on CPU
   (batched layer-major GEMMs); a batched GPU forward (IQ3_XXS/Q4_K/Q5_K GEMMs
   + GPU attention/KV, taps) would make DFlash faster than CPU-only and is the
   stepping stone to GPU prompt batching/MTP.
2. **GPU attention at all lengths**: below 64 tokens the host path is kept for
   parity; a two-pass/exact-order GPU softmax might match host numerics closely
   enough to drop the threshold, and would remove the host KV read for short
   contexts too.
3. **Faster CPU layers**: 21 CPU layers at default 31 cost ~190-210 ms/token;
   our AVX2 IQ3_XXS/Q8_K decode is ~19 GB/s vs llama CPU ~25 GB/s. Row
   blocking / thread-pool tuning of `iq3xxs_dot_q8k`/`gemm_iq3xxs` is the
   direct lever without more VRAM.
4. **KV sync cost after speculative verify at long context**: `upload_kv`
   re-uploads the SWA ring (up to 2048 slots/layer) when the host `pos` moves
   after verify/snapshot; a device-side copy/rollback or keeping verify on GPU
   would remove that.
5. **Faster IQ3_XXS kernel** (2-row + LDS gets ~101-106 GB/s; llama's
   16-thread/256-block layout is ~1.5x faster per byte); fuse q/k/v/gate or
   gate+up launches.
