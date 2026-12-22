# Muse-Glimmer-1.5-30B layer offload (round 95)

Status: **implemented** (`--ngl`, default 31 with automatic fallback). The
Muse text decoder now runs the first `ngl` decoder layers' projections, FFN and
(optionally) the 924 MiB Q5_K LM head on Vulkan; the remaining layers stay on
the AVX2 CPU backend. Attention, qk-norm, RoPE, the f32 KV cache and snapshots
stay on the host path, so prefix reuse, vision and DFlash2/prompt-lookup keep
working.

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

- `MuseCpu::new_with_ngl(g, ctx, ngl)` opens a `MuseGpu` for layers `0..ngl`.
  `--ngl N` selects it; `--ngl 0` is CPU-only. Default is 31 with automatic
  fallback (see below). `INF_MUSE_NGL` also works; `INF_MUSE_GPU_HEAD=0` keeps
  the head on CPU.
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
- **IQ3_XXS kernel**: `shaders/gemv_iq.comp` now caches the IQ3_XXS ksigns
  (128 B) and grid (1 KiB) tables in shared memory per workgroup. On
  Muse-sized matrices this lifted IQ3_XXS GEMV from ~50–59 GB/s to ~107 GB/s
  effective (FFN stage 31 layers ≈ 55 ms, ~1.4–1.8 ms/layer end-to-end).
- **Fallback**: `MuseGpu::open` is tried at the requested split; if VRAM is
  short it tries the same split with the head on CPU, then fewer layers
  (`ngl-4`, `ngl-8`, … down to 8). The first attempt is retried once after
  350 ms because Windows can take a moment to reclaim VRAM from a just-exited
  process. If everything fails, Muse runs CPU-only with a message.
- **Adaptive reality**: available VRAM depends on desktop apps. With ~7.3 GiB
  free, 31 layers + GPU head (6.68 GiB) fits, 32+head (6.86 GiB) fits, 33+head
  fails at the head, and 36 layers + CPU head (6.69 GiB) fits but 38+ fails.
  With Chrome/Steam holding ~2.3 GiB (only ~5.3 GiB allocatable), the default
  auto split falls back to **27 layers + CPU head**.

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

## What is not done / next steps

1. **GPU prompt pass**: prefill runs CPU (batched layer-major GEMMs, already
   competitive: 14 tokens in ~1.4 s); a GPU prefill would need batched GEMM for
   IQ3_XXS/Q4_K/Q5_K and GPU attention/KV, and would mainly help long prompts.
2. **GPU attention / KV in VRAM**: currently host attention + host KV for all
   layers; moving it to Vulkan would remove ~0.3–0.6 ms/layer host work and
   the q/k/v/attn transfers, and would let snapshots sync instead of keeping
   the host cache canonical. It also would let the KV read bandwidth help long
   contexts.
3. **GPU spec verify / DFlash taps**: verify currently CPU-only, so DFlash on
   p2 is slower with offload than CPU-only; a batched GPU verify (same batched
   forward as (1)) would fix that and make MTP/prompt batching possible.
4. **Faster IQ3_XXS kernel**: after LDS tables, ~107 GB/s; llama's layout does
   2 rows per wave and 16 threads/256-block, which is ~1.5–2× faster per byte.
   Also consider fusing q/k/v/gate in fewer launches and packing layer weight
   buffers (done).
5. **Auto-fit from actual free VRAM**: currently fallback walks down splits;
   could query heap budget and pick the best (ngl, head) pair before opening.
