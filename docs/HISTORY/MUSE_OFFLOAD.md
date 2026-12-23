> **ARCHIVED (historical record, rounds 1-112).** Active current state: [STATUS.md](../STATUS.md), [INDEX.md](../INDEX.md), [MODELS/](../MODELS/). Old-path mapping: [INDEX.md](../INDEX.md). Original text below is preserved; some links may use pre-restructure paths.

# Muse-Glimmer-1.5-30B layer offload (rounds 95-111)

Status: **implemented (round 95), tuned (round 96), GPU attention/KV (round 97),
host path & metric tuning (round 98), ring wrap + delta KV sync (round 99), research IQ3_XXS SoA + 256-thread-WG kernels (round 100), Q4_K 256-thread WG (round 101), Qwen4 MoE batched expert GEMV (round 102), GPU submit polling + opt-in DLD (round 103), fused GDN delta+gnorm + fused gate/up+SwiGLU (round 104), 8-row routed-down batch + deferred MoE submit (round 105), GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn (round 106), QSA attention on GPU + one wait per token (round 107), QSA K/V f16/q8 history + sparse >2051 validation + Qwen4 prefix reuse (rounds 108-111), femto-mini inkling2_loop CPU reference (round 112)**.
The Muse text decoder runs the first `ngl` decoder layers' projections, FFN and
(when VRAM allows) the 924 MiB Q5_K LM head on Vulkan; round 97 also runs
qk-norm/RoPE, causal GQA/SWA attention and the KV cache for those layers in
VRAM when the context reaches `INF_MUSE_GPU_ATTN_MIN` (default 64). Below that
threshold (short prompts) the host attention path keeps the round-96 numerics
for id parity. Host norms, snapshots/prefix reuse and CPU prefill/verify remain
host-side. Round 98 batches the VRAM KV sync into one staged transfer, splits
host attention heads and CPU-layer SiLU across the thread pool, and fixes the
decode per-step metric; round 99 live-validates the SWA ring at >2048 tokens
and uploads only the accepted draft rows when speculating at long ctx. Round 100
applies the `llm.asm`-informed IQ3_XXS SoA repack + 256-thread workgroup layout
(bit-identical; now at the 126 GB/s copy ceiling of this 6600M); round 101 moves
Q4_K r4 to 256-thread WGs (110.3 -> 121.1 GB/s, bit-identical) and records the
Q5_K 2/4-row negative results. Round 102 batches Qwen4 MoE routed experts
(grid z = expert, bit-identical) and records the expert-DMA findings. Round 103
replaces Qwen4 GPU fence waits with device-coherent marker polling (48-gen 42 ->
~39 ms/step, exact) and adds opt-in lossy DLD (37 ms, diverges). Round 104 fuses Qwen4 GDN delta+gnorm and (IQ layers) gate+up+SwiGLU,
bit-identical; the gains are only ~0.2-0.3 ms because the remaining MoE/GDN
time is small-kernel row work + DMA, not launches/barriers. Round 105 adds an 8-row/wave routed-down batch kernel (35% faster down),
fixes the fused shared Q8 gate/up kernel, and defers the MoE submit so the
next pipe waits for it in queue order (48-gen ~36-37 ms, exact). Round 106
moves the router top-8, softmax, expert-cache LRU decision and cache fill to
the GPU (no router-logit host read), driving the MoE kernels from per-layer
metadata, and defers the GDN and QSA-ffn submits on an async command-buffer
ring (48-gen ~34 ms; greedy ids exact, logits drift 2-3e-6 from GPU exp). Round 107 moves the QSA
sparse attention itself to the GPU (prep/RoPE/pool, indexer top-k, GQA,
`wo`) and defers the residual copy and PLE too, so a token waits only at
the head (48-gen ~32.3 ms; greedy ids exact, logits drift ~4e-6). Details in
the round-96..111 sections below.

Rounds 108-111 shrink the QSA K/V history from f32 to f16 (340 MiB at
ctx 16384) and q8_0 (200 MiB, cache 90 -> 87 slots; @32k 400 MiB/82 slots vs
59), validate the sparse path end-to-end on a 2058-token prompt (host f32,
f16, q8 and GQA all produce identical greedy ids), implement a GQA-shared
attention kernel (correct, but slower on RX 6600M -> env opt-in only), and add
full-state snapshots for Qwen4 so chat/serve reuse prompt prefixes
(`cached_tokens` 17/17 on repeats, 64/90 on a long-prefix turn).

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

## Round 98: batched KV upload, parallel host attention/SiLU, per-step metric, GPU ceiling probe

**Batched KV sync (`upload_kv_all`).** Round 97 `sync_gpu_kv` called
`upload_kv` per layer, each doing two `upload_bytes` (staging allocation + map +
own transfer submit + fence wait): 62 submits for 31 layers. At ~970 tokens the
first GPU-attention decode step cost **~130 ms extra** (393 ms total vs
~256-266 ms steady); at ~220 tokens ~50 ms. Round 98 replaces it with
`MuseGpu::upload_kv_all`: one HOST_CACHED staging buffer holding all layers'
active K then V tokens, filled straight through the mapping, and one transfer
submit with batched `cmd_copy_buffer` regions. SWA layers stage the active ring
tokens in token order (`t = start..pos`) and copy them into destination ring
slots (one range when `pos < cache_len`, two wrapping ranges otherwise); full
layers copy the contiguous prefix; the slot for the current token
(`pos % cache_len`) is written by `muse_qkprep`. Result: first 1k-token step
280.2 ms vs 255.9-260.0 steady (sync ~20-24 ms, was ~130 ms); 220-token first
step 249.9 vs 226.6-240.8 (sync ~12-19 ms, was ~50 ms). The old per-layer
`upload_kv` is removed.

**Parallel host attention (`attention_par`).** `attention` was refactored into
`attention_heads(..., h0, h1, ...)` so a contiguous head range uses the same
AVX2 or scalar per-head code. `attention_par` splits the query heads across the
Muse pool (each worker gets its own `max_ctx` score scratch: `scores_par` of
`threads * max_ctx` f32, 128 KiB at 16 threads/ctx 2048) and falls back to the
serial loop below ~32 heads x 64 tokens x 128 dim or when
`INF_MUSE_ATTN_PAR=0`. Per-head math and reduction order are unchanged, so the
result is bit-identical to serial (`attention_par_matches_serial` test: 4
cases incl. SWA window 64/128 and low-pos fallback). At ~970 tokens hybrid the
`attn` stage dropped from 31-35 ms (`INF_MUSE_ATTN_PAR=0`) to **19-20 ms**, ~10
ms/step saved; it also shortens the remaining CPU layers' attention at long
ctx for `--ngl 0` (where the full 52 layers run host attention).

**Parallel CPU-layer SiLU.** `forward_one`'s CPU-layer SwiGLU `silu(g)*u` loop
(19968 values/layer, 21 layers at default 31) is now split across the pool with
`par_ranges` (`INF_MUSE_SILU_PAR=0` disables). Elementwise, so bit-identical;
the pool dispatch is ~25-28 us vs several ms of scalar `exp`. GPU layers were
already using the GPU `silu_mul` shader.

**Per-step metric fix (`decode_steps`).** The decode phase times N-1 forward
passes for non-speculative generation: the first generated token is sampled
from the prefill logits. `decode_step avg`, bench `ms/tok`/`gen t/s` and JSON
`decode_tps`/`ms_per_token` divided `decode_ms` by N, under-reporting per-step
time by N/(N-1) (16-gen +6.7%, 8-gen +14.3%, 4-token +33%, bench 32-gen +3.2%).
They now divide by `max(N-1,1)` for non-spec runs (spec runs still report per
generated token; JSON adds `decode_steps`). Ratios between our configs with the
same N are unchanged, but comparison with llama.cpp `eval time = ms / runs`
must use the corrected numbers. **Round-97 numbers re-stated under the fixed
metric:** short 16-gen 247-255 -> **272-280 ms/step**; 24-gen 254 -> **265**;
p2 ~251 -> **268**; DFlash 2403 -> **2563 ms**; ~970 tokens hybrid 237.3 ->
**316.4** vs CPU 328.4 -> **437.9** ms/step (1.38x ratio unchanged); ~220
tokens hybrid 234-260 -> **~311**; bench 32-gen 233-250 -> **241-258 ms/tok**;
llama `eval time / runs` (633.7 ms long, 200-216 short) was already per-pass.

**GPU kernel / bandwidth probe (nothing kept).** Negative results, recorded so
the next pass does not repeat them:
- `gemv_iq.comp`: `unpackUnorm4x8`/`unpackSnorm4x8` with a 16-entry sign-nibble
  table (0x7f/0x81 bytes) - gate/up 0.476 -> **0.565 ms** (90 vs 107 GB/s),
  down 0.510 -> 0.534; slower.
- Hoisting `db` out of the 8-weight sum - gate/up 0.476 -> 0.497, down 0.510
  -> 0.547; no gain (rounding order also changes).
- CPU `iq3xxs_dot_q8k`: AVX2 `vpgatherdd` grid lookup 18-23 GB/s vs 22-27 for
  scalar `set_epi32` at 12/16 threads; grid+sign gather 16-21; a 2-row pair
  kernel sharing q8 loads 3.77 ms vs 3.77 ms for two separate calls (27.0
  GB/s); all removed.
- **Bandwidth probe (`muse_gemv_bench`, `INF_MUSE_GPU_BENCH_N`):** IQ3_XXS
  gate/up 19968x6656 0.476-0.487 ms = **104-107 GB/s**; IQ3_XXS down 0.51 =
  99-100; Q4_K gate/up **109**; Q5_K gate/up **102-103**; Q5_K head **111-112**
  - three different kernels and four weight formats all land at ~105-112 GB/s,
  and a sustained 1000-iteration run (0.5-8 s per matrix) stays there. That is
  this RX 6600M's effective device-memory read ceiling in the current power
  state (~224 GB/s paper spec; `llm.asm` on a desktop RX 6600 reports
  197-218 GB/s for the same quant families; `r99_research_llm_asm.md`). The
  IQ3_XXS 2-row kernel is therefore memory-bound here, not ALU-bound; the
  llm.asm layout tricks (zero-size IQ3_XXS SoA repack, 4 rows/wave in
  256-thread WGs, factored `d*sc*sum(qx) - dmin*m*sum(x)` for Q5_K/Q4_K, fused
  gate+up+SwiGLU) are documented as future work in case the GPU memory clock /
  power state is fixed, but are not expected to help until then.

**Measurements (quiet window, 2026-12-23 ~10:50-11:10; fixed metric; ctx 2048).**
- short 16-gen default 31+GPU head: 3578 ms decode / 15 = **238.5 ms/step**
  (4.2 steps/s), prompt 996 ms; CPU-only 6136.6 / 15 = **409.1 ms/step**,
  prompt 1182 ms -> **1.71x**; ids exact both.
- 24-gen default: 5543.6 / 23 = **241.0 ms/step**; p2 16-gen: 3581.3 / 15 =
  **238.8**, prompt 3166 ms; prompt-lookup 14/14, 2929 ms (183.1 ms/token
  reported for 16 tokens); DFlash k14 14/14, **2009 ms** = 8.0 tok/s; CPU-only
  DFlash 14/14 **2017 ms** -> hybrid equal to CPU-only now (verify still CPU).
- bench short ctx: default 31+GPU head **239.0-242.3 ms/step** (4.13-4.18
  steps/s), CPU-only 411.5 ms/step (2.43 steps/s) -> **1.72x**; overall prefill
  9.7 vs 9.0 tok/s.
- ~220 tokens (p2 x4): prompt 12.17 s hybrid / 12.13 s CPU; hybrid steps
  249.9 / 226.6 / 240.8 (avg 239.6), CPU 412.4 / 414.3 / 411.8 (avg 413.3) ->
  **1.72x**; ids `[200007,200022,140680,328]` match.
- ~970 tokens (p2 x18, ctx 2048): prompt **55.02 s** hybrid vs 55.33 s CPU;
  hybrid steps **280.2 / 255.9 / 260.0** (avg 265.9, first includes KV sync),
  CPU **422.9 / 427.5 / 426.4** (avg 426.1) -> **1.60x** steady ~258 vs 426;
  `INF_MUSE_ATTN_PAR=0`: attn 31.4-34.8 vs 19.3-20.3 ms, steps 294.0 / 258.4 /
  273.0; ids match CPU `[200007,200022,140680,328]`.
- Max-layer config: with ~7.3 GiB free, `--ngl 40` now fits **38 layers + CPU
  head** at default ctx (round 97's 36 was a tighter-VRAM window; at ctx 4096
  KV adds ~0.19 GiB). Short 16-gen **226.1 ms/step** (8% faster than default
  245.6 in the same window), p2 16-gen **219.3** (vs 238.8), 24-gen 220.9 (vs
  241.0). Ids: short 16 and p2 exact; **24-gen flips token 18** (`...20614,26,
  4802...` vs `...20614,24,341...`) - the known near-tie of the 38-layer split,
  so default stays 31 + GPU head for parity.
- llama b13171 reference (round-97 quiet window, same 973-token prompt):
  prompt 78.84 s, decode **633.7 ms/step**; short prompt 200-216 ms/step. Our
  long-context lead is now **~2.3-2.5x decode** and **1.43x prefill** (was
  2.7x/1.36x under the old metric); on short prompts we are still ~12-20%
  slower than llama's good window (239-242 vs 200-216). In this round's window
  llama's hybrid ran anomalously slow (~805 ms/step short; CPU-only 380 ms vs
  our CPU 409 ms), so llama numbers above are the earlier quiet-window values,
  not same-window.

**Parity / verification.** Default 31 ids exact: short 16 `[13796,26,589,7963,
323,26049,373,30827,26,589,7963,323,31154,373,19305,26]`, 24-gen, p2, DFlash
14/14, prompt-lookup 14/14; 220/1k long ids match CPU. Workspace green: engine
**45 passed + 9 ignored** (new `attention_par_matches_serial`; new ignored
`microbench_iq3_row`), gguf 7, model 1, serve 6, tokenizer 2. Qwen4 re-verified
on the round-98 binary (`S:\qwen4\qwen4-35b-iq3\`): ids
`[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
16.121712, prompt 221.7 ms / 60.0 ms/step (420.1 ms for 7 steps).

## Round 99: SWA ring wrap live-verified (>2048 tokens) + incremental KV sync for long-context speculation

**Ring wrap.** All earlier long runs stayed below `cache_len` (ctx 2048,
~970-token prompts), so the wrapping path of `muse_attn`/`muse_qkprep`/
`upload_kv_all` was reviewed but never exercised. Round 99 ran a ~2160-token
prompt (p2 x40, `--ctx 4096`) through hybrid default and CPU-only:
- Hybrid: prompt **136.4 s** (15.8 tok/s); steps 2161/2162/2163 = **332.8 /
  277.7 / 283.1 ms** (first includes full ring KV sync ~53 ms), qkv 60.3-61.6,
  attn 34.2-35.0 (21 CPU layers host attention + wo), ffn 170-178, head
  11.5-12.7; ids `[200007,200022,140680,328]`.
- CPU-only: prompt **155.1 s** (13.9 tok/s); steps **464.2 / 457.5 / 461.9**
  (avg 461.6); same ids. Hybrid = **1.62x** steady (280 vs 460) and 1.14x
  faster prompt at 2160 tokens.
- Ring geometry exercised: for pos 2161 (SWA `cache_len` 2048) `start =
  2161+1-2048 = 114`, `s0 = 114`; `upload_kv_all` staged tokens 114..2160 as
  two destination ranges `[114, 2048)` + `[0, 113)` (2047 = cache_len-1 rows);
  `muse_qkprep` wrote slot `2161 % 2048 = 113`; `muse_attn` scanned
  `114..=2161` ring slots. Hybrid/CPU ids match, so ring write/read/sync are
  consistent across the wrap.
- Cost of 2k+ context (hybrid steady 280 vs 256 at 973): ~+12 ms GPU attention
  inside qkv (60.6 vs 48.5), ~+15 ms CPU-layer host attention (34.5 vs 19.8;
  the 21 CPU layers scan 2048 tokens/head with parallel heads). At ctx 4k the
  full layers double again; GPU attention head-splitting (M6 round 98 open
  item) stays the long-context lever after the CPU-layer dispatch work.

**Incremental KV sync (`upload_kv_all(from, pos)`).** Round 98's batched sync
always uploaded the whole active prefix (`[0, pos)` or ring window). After a
speculative verify batch, the VRAM caches are still valid up to `gpu_kv_pos`
and only the accepted draft rows `[gpu_kv_pos, new_pos)` are missing. Round 99:
- `upload_kv_all(kc, vc, from, pos)`: SWA effective start is
  `max(from, pos+1-cache_len)`; tokens are staged in token order and copy runs
  are formed by splitting at ring wraps (up to 2 ranges); full layers copy
  `[from, pos)`; no-op when `from >= pos`.
- `sync_gpu_kv(pos)` passes `from = gpu_kv_pos` when it is a valid position
  `<= pos` (speculative verify), else `0` (prefill from scratch, threshold
  crossing, snapshot restore; `gpu_kv_pos == usize::MAX` marks stale).
- Ring prompt-lookup test (`--ctx 4096`, ~2160-token p2 x40 prompt,
  `--spec prompt --spec-k 4 --max-new 12`): prompt 135.9 s; decode 4512.9 ms
  (376.1 ms/token); drafted 5 / accepted 1 (20%); ids
  `[200007,200022,140680,328,76976,200023,954,7202,27756,92637,67072,1278]`
  (first 4 = plain ring run, greedy spec exact). First `decode_token` after
  prefill (full 2161-token sync) pos=2161 total **327.9 ms**; every later
  decode step (delta sync of 0-1 accepted rows) **271.8-289.5 ms** - no
  full-prefix re-upload. Note verify itself is still CPU: at 20% acceptance
  long-context prompt-lookup is slower than plain decode (376 vs ~280
  ms/token); spec at long ctx only pays when acceptance is high.

**Swap readiness (no code changes for the RX 6600 XT).** Device selection
already scores "6600"/AMD discrete (`Vulkan::new`), so a 6600 XT is picked
automatically; VRAM fit reads `VK_EXT_memory_budget` at open (same 8 GiB, so
default 31 + GPU head / `--ngl 40` 38 + CPU head at ctx 2048 remain); no code
constants depend on the 6600M. Expected automatic uplift on the XT: GPU read
ceiling 105-112 GB/s -> ~200-218 GB/s (desktop 6600 per `llm.asm`), so the
~70 ms GPU portion of a 239 ms short step halves to ~35-45 ms (~205-215 ms/step
short; long ~240 ms), CPU 21 layers (~165 ms) then become the bottleneck
(CPU-only 409 ms vs llama CPU-only 380 ms same window). Kernel layout work
(IQ3_XXS SoA/4-row/256-WG, Q5_K head 4-row, fused gate+up+SwiGLU) stays queued
for when the measured ceiling moves; a startup bandwidth probe can select
between layouts if the two cards differ in instruction/bandwidth balance.

## Round 100: research-derived IQ3_XXS SoA + 256-thread WG kernels (`llm.asm`)

**What the research said.** `r99_research_llm_asm.md` (desktop RX 6600 at
197-218 GB/s): zero-size IQ3_XXS SoA repack (same 98 B per 256-value block,
q3/aux dword-aligned), rows/wave inside 256-thread workgroups with the LDS
tables loaded once per WG, plus Q5_K/Q4_K factored terminals. Round 98's
IQ3_XXS kernel was at 105-112 GB/s on this 6600M.

**Implemented.**
- `repack_iq3xxs_soa` in `muse_gpu.rs`: at Muse layer load each IQ3_XXS row is
  repacked in place to `[d: 2*nb][qs: 64*nb][gas: 32*nb]` (same bytes; even
  `nb` for every Muse shape - 26/78/16 blocks - keeps qs/gas/aux 4-aligned).
  `wk`/`wv` are Q4_K and stay raw; only IQ3_XXS matrices (wq/wgate/wo/ffn_*)
  are repacked. Odd-`nb` shapes return an error rather than mis-read.
- `shaders/gemv_iq3_soa.comp`: 256-thread WG = 8 wave32 subgroups, 2 rows per
  wave sharing the 8-vec4 x slice (16 rows/WG), LDS tables loaded once/WG;
  per 32-weight group 8 q3 index bytes = two u32 loads and aux = one u32 load
  instead of 12 byte-word loads. Each 32-weight group accumulates a local pair
  `p0/p1` (same expression order as `gemv_iq`'s pair helper), then adds to the
  row totals; **bit-identical** to the generic kernel. New ignored test
  `muse_iq3_soa_matches_generic`: 0 diff on in_dim 6656/19968/4096/1024.
- `shaders/gemv_iq.comp`: the generic IQ kernel moved to 256-thread WGs too
  (8 waves; 16 rows/WG pair path, 8 rows/WG single-row path/small in_dim),
  tables loaded once/WG; grid rules updated in `dispatch_gemv` (Qwen4,
  qwen35moe etc. use it; Qwen4 re-verified exact below).
- `muse_gemv_bench`: `INF_MUSE_GPU_BENCH_SOA=1` repacks the IQ3_XXS bench rows
  and times `gemv_iq3_soa` (rerun after the RX 6600 XT swap).

**Results (same quiet window, current 6600M, default 31+GPU head).**
- Microbench (`muse_gemv_bench`, N=200; generic vs SoA in the same window):
  - IQ3_XXS gate/up 19968x6656: 0.467 -> **0.407 ms/gemv**, 109.0 -> **124.9 GB/s** (+14.6%)
  - IQ3_XXS down 6656x19968: 0.509 -> **0.404 ms/gemv**, 100.0 -> **126.0 GB/s** (+26.0%)
  - IQ3_XXS wq 4096x6656: 0.161 -> **0.146 ms/gemv**, 64.7 -> 71.6 GB/s (+10.6%)
  - Q4_K gate/up 0.680 ms / 109.9 GB/s; Q5_K gate/up 0.891 ms / 102.5 GB/s;
    Q5_K head 8.446 ms / 109.5 GB/s (unchanged kernels).
  - `m0` device-local copy reference: **125.77 GB/s** (read+write) -> the
    IQ3_XXS read path now sits at the copy ceiling on this card (the earlier
    105-112 floor was load/shift pressure, not purely DRAM).
- End-to-end (`r98b_verify.py all` window; previous round-98/99 values in parens):
  - short16 **225.7 ms/step** (238.5-241.4), ids exact; CPU-only 410.6 -> **1.82x**
  - 24-gen **222.8 ms/step** (236.9-241.0), ids exact
  - p2 16-gen **231.2 ms/step** (238.8-240.6), ids exact
  - p2 prompt-lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms (prior best 2009)
  - stage profile short: qkv 30-34, attn 16-19, **ffn 155-180** (was 170-193),
    head 11 -> the gain is almost entirely GPU FFN (-13 ms of the ~240 ms step).
  - 220-token p2 x4: prompt 12.04 s; steps 224.8 / 231.4 / 236.6 ms
    (231.3 avg vs ~412 CPU), vs 227-250 before.
- Qwen4 (generic IQ 256-WG change): ids `[11751,13,561,6511,314,9338,369,11751]`
  and logits 17.591295 / 16.203796 / 16.121712 **exact**; prompt 227.7 ms,
  decode **57.1 ms/step** (399.8 ms for 8 gen; prior 60.0).
- Workspace tests green: engine **45 passed + 10 ignored** (new
  `muse_iq3_soa_matches_generic`), gguf 7, model 1, serve 6, tokenizer 2.

**Still on the table from the research reports.** Q5_K head (109.5 GB/s,
8.45 ms; 4-row/wave + factored terminal, target ~126 here / ~200 on the XT),
Q4_K (109.9 GB/s; 256-WG/factored), split-head `muse_attn`, fused
gate+up+SwiGLU, GPU batched prefill/verify (biggest remaining item: CPU prefill
is 15.8-18 tok/s), CPU spin-barrier pool, Qwen4 DLD/FR-Spec/MTP (aidevgen/ds4).
On the RX 6600 XT, SoA already removed load/shift pressure; rerun
`INF_MUSE_GPU_BENCH_SOA=1` and try 4 rows/wave (2 rows/wave saturates the 6600M).
Expected XT ffn: (0.404*2 + 0.407)*31 = 37.7 ms at 126 GB/s -> ~21-24 ms at
200-220 GB/s.

## Round 101: Q4_K 256-thread WG (applied) + Q5_K 2/4-row (negative, reverted) + bench additions

**Q4_K 256-thread WG (applied).** `gemv_q4_k_r4.comp` moved from one wave32
per 4 rows to a 256-thread WG = 8 waves x 4 rows = 32 rows/WG; `dispatch_gemv`
grid is `ceil(out_dim/32)` (2D if >2048). Lane mapping, per-row expression
order and reduction are unchanged -> bit-identical. Bench same window
(`muse_gemv_bench`, N=200): Q4_K ffn gate/up 19968x6656 0.678 -> **0.619
ms/gemv**, 110.3 -> **121.1 GB/s** (+9.8%, near the 125.8 GB/s copy ceiling);
Q4_K wk 256x6656 0.127 -> 0.094 ms. Muse itself only uses Q4_K for wk/wv (tiny,
~60 MB total), so the end-to-end Muse change is noise: `r98b_verify all` gives
short16 **221.3 ms/step** (CPU 410.3 -> **1.85x**), 24-gen **221.0**, p2 16-gen
**226.9**, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms; all ids exact.
Qwen4 uses Q4_K for dense/GDN projections and some experts; Qwen4 logits/ids
re-verified exact (M6 2.105).

**Q5_K 2/4-row negative (reverted; 1-row stays).** `r99_research_llm_asm.md`
reaches 204 GB/s on a desktop 6600 with 4 rows/wave + factored terminal; on
this 6600M (126 GB/s ceiling) merely sharing x across rows regresses:
- 4 rows/wave + 256-WG: ffn gate/up 0.887 -> 1.280 ms (71.4 GB/s); head
  8.45 -> 12.58 ms (73.5 GB/s)
- 4 rows/wave local-32: 1.315 ms (69.5); head 14.60 ms (63.3)
- 2 rows/wave + 256-WG: 1.003 ms (91.1); head 9.02 ms (102.5)
- 1 row/wave (kept): 0.883-0.891 ms (102.5-103.5); head 8.35-8.44 ms
  (109.5-111.1).
The extra per-row state (d/dmin/scales/qh/qs, scales unpack) raises VGPR/spill
pressure and loop overhead; the 1-row x re-read is L1-hidden here. Q5_K head
remains the largest single GPU kernel (8.4 ms, 110 GB/s); retry 4-row only with
a factored terminal + repacked layout, or on the RX 6600 XT where the bandwidth
ceiling is ~2x.

**Bench additions** (`muse_gemv_bench`, N=150): Q8_0 12288x2048 0.202 ms /
**132.5 GB/s** (large in_dim at the copy ceiling), Q8_0 4096x2048 0.117 / 76.1,
BF16 2048x2048 0.272 / 30.9, Q6_K 2048x4096 0.106 / 64.7, Q6_K 2048x2048
0.114 / 30.2, IQ4_XS 12288x2048 0.194 / 68.9, IQ4_XS 2048x4096 0.116 / 38.5.
Q8_0 (large) is fine; Q6_K/IQ4_XS/BF16 small-matrix kernels are latency /
loop-bound (candidate x-sharing rows), relevant to Qwen4 GDN/dense projections.

**Qwen4 side (M6 2.105).** GDN state transposed to `[layer][hv][i][j]` in
`q35_delta`/`q35_delta_ck`/`q35_delta_restore` (coalesced across thread j,
same per-thread math order, bit-identical) -> GDN 25 -> ~13 ms/step, Qwen4
decode 57.1 -> 45.6 ms, prompt 225 -> 169 ms; adaptive expert cache from
`VK_EXT_memory_budget` capped at the 4 GiB u32 offset limit (90 slots on 8 GB)
is neutral vs 64 in 48-gen decode (42.5 vs 42.6 ms); MoE (~20 ms) is launch
overhead of ~570 small GEMVs/token, not expert DMA -> next: batched expert
GEMV.

## Round 102: batched expert GEMV for Qwen4 MoE (grid z = expert) + DMA findings

**What.** Qwen4 MoE routed 8 experts through 19 small GEMV launches per
layer (8 fused gate+up, 8 down, 3 shared); a round-101 trace suggested launch
overhead. Round 102 adds two batch kernels sharing the IQ/extra-IQ math:
- `gemv_iq_batch.comp` (from `gemv_iq`): grid z = expert; `w0..w7` push array
  of byte offsets into bound W; `x_base/x_stride` in vec4 units; `o_base/
  o_stride` in float units; 17 u32 push (68 B), 3 bindings.
- `gemv_iq_extra_batch.comp` (from `gemv_iq_extra`): same idea for
  IQ2_XXS/IQ2_XS/IQ1_M; 16 u32 push (64 B), 4 bindings (incl. extra table).
  Both keep the exact 1-expert row math/lane mapping -> bit-identical.
- `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch` in `lib.rs`;
  `FwdKernels` fields; `iq_ty_code` pub(crate).
- Qwen4 `Qwen4Gpu`: 4 prebuilt batch sets (gate/down x iq/extra: W=cache,
  X=`mhc_mix_dev` (gate) / `x_buf` (down), O=`o_buf` at 0). `moe()` runs the 8
  routed gate/up in one dispatch (out=2*ff, in=hidden, shared x, O stride
  `O_SLOT`) and the 8 routed down in one dispatch (out=hidden, in=ff, X stride
  `X_SLOT/4`, O stride `O_SLOT`), with per-expert fallback for >8 or non-IQ
  types and for shared Q8_0 experts. `INF_QWEN4_NO_MOE_BATCH=1` restores the
  old per-expert path; `INF_QWEN4_GPU_TRACE` now reports `gate_disp/down_disp/
  miss`; `calls` counter is dynamic.

**Results.** Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits
17.591295 / 16.203796 / 16.121712 exact; 24-gen ids identical with and
without batching (`[...11751,13,271,760,6511,314,9338,369,11751,13]`).
48-gen A/B (same window): **42.2/42.0 ms/step batched vs 42.4/42.6 ms
unbatched** (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4 ms. So batching 19 -> 7
GEMV launches/layer is a real but small win: launches are only ~1-2 us each.

**Why small / where MoE time really goes.** Cache-slot sweep (16-gen, slots
forced with `INF_QWEN4_CACHE_SLOTS`): slots 90 = **44.9 ms/step**, 24 = 52.4,
8 = 71.0, 1 = 93.6. The ~49 ms delta for ~7 extra misses/layer x 1.13 MB x 40
layers = ~316 MB is **~6.5 GB/s**, i.e. host-arena -> VRAM PCIe DMA. Trace
misses: prompt tokens 8.0/5.05/6.78/3.83/3.53, steady ~1.1-3.2 per layer
(avg 1.25/layer) -> ~7.6 ms/token DMA at 90 slots. Remaining MoE ~14 ms/token
is small-kernel GPU work (8-experts batch, Q8_0 shared, silu, reduce) plus
per-layer barriers/submit latency. Expert-shape microbench (`muse_gemv_bench`,
N=200; each point includes the ~54 us submit_wait): gate/up 1024x2048
IQ2_S/IQ3_S/IQ3_XXS 0.070/0.071/0.067 ms; down 2048x512 0.058-0.059 ms;
Q8_0 512x2048 0.065 ms / 17.0 GB/s; Q8_0 2048x512 0.058 ms / 19.1 GB/s.

**Next MoE levers (M6 2.106).** (1) split the expert cache into two <4 GiB
buffers to lift the 90-slot u32 cap to ~120-125 slots on 8 GiB (usage now
~5.7 GiB of 7.21 budget; steady 1.25 misses/layer -> ~2-3 ms); (2) fused
gate+up+SwiGLU (write X slot directly, drop O roundtrip + silu + half the
rows); (3) overlap down-expert DMA on the transfer queue with gate/up compute
(`submit_async`/`wait_fence`); (4) GDN fusions (fold decay write, delta+gnorm);
(5) opt-in DLD top-6 (lossy, ~25% of MoE DMA+compute).

## Round 103: GPU submit polling for Qwen4 (exact; 42 -> ~39 ms) + opt-in DLD

**What — PollSync.** `PollSync` in `lib.rs` replaces `vk.end_cmd + fence wait`
for a GPU engine's compute submits: after the queued commands it appends a
memory barrier (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`,
stages compute|transfer -> compute) and a 1-thread `WRITE_VALUE` marker kernel
writing a monotonic seq into 16 B of `DEVICE_COHERENT|HOST_VISIBLE|
HOST_COHERENT` (cached) memory; submits once; polls the u32 from the CPU
(`submit_poll_wait`, m0: ~26 us vs ~54 us fence round-trip) and still waits the
fence for API safety. Falls back to the plain fence path if the extension/
allocation/kernel is unavailable or `INF_GPU_POLL=0`; a single marker timeout
disables polling for that object. `MuseGpu` was wired first and **reverted**:
Muse's per-submit GPU work is long enough (and the loaded desktop noise large)
that the measured short16 poll/fence was 232.4/251.9 vs 229.3/243.4 ms/step —
no gain, so Muse stays on fences.

**Qwen4.** All 11 compute submits in `Qwen4Gpu` (GDN/QSA mix, mHC/ffn router,
crowded GEMV batch, MoE, head, ...) use `self.poll.finish`. 48-gen A/B
(interleaved, same window): **poll 38.6 / 39.0 / 38.9 / 39.6 ms/step vs fence
(`INF_GPU_POLL=0`) 42.0 / 41.6 / 42.4 / 43.2 ms/step** -> **~3.1-3.5 ms/token
(~8%)**. Prompt processing **157.5 ms** vs ~169-174 ms. Qwen4 ids
`[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295/16.203796/
16.121712 **exact**. Why: Qwen4 issues ~90-110 tiny submits/token (2-3 per
layer, plus head); the fixed WDDM fence wake latency is a large share of each
short MoE/GDN submit, and polling cuts it.

**Opt-in DLD (`INF_QWEN4_DLD=k`, 1..7; default off = exact top-8).**
`topk_softmax_dld` keeps the top-k of the 8 selected experts and renormalizes
their weights (both GPU and CPU MoE paths); `moe_reduce_mix` already takes
`n_used`, and the Qwen4 GPU reduce push now sends `ids.len()` instead of 8.
Route batch sizes follow `ids.len()`; shared experts/slots unchanged. Measured
48-gen: DLD6 **37.2 / 37.2 ms** vs off 41.2 / 42.5 ms (~4-5 ms, ~11%). But it
is **lossy**: greedy output diverges at token 5 (`...6511,314,9338,369,11751`
-> `...314,9564,369,19241`) and settles into a 7-token loop; DLD7 diverges at
token 7 (still prose). Not a default; experimental speed/quality knob only.

**DMA diagnostic.** `INF_QWEN4_MOE_NODMA=1` skips expert-cache copies (stale
cache -> wrong logits, timing only): 36.7 ms vs 42.6-43.3 ms at the round-102
fence baseline -> expert DMA ~6 ms/token; the rest of MoE is tiny-kernel GPU
work + submit/barrier latency (which polling attacks).

## Round 104: Qwen4 fused GDN delta+gnorm + fused gate+up+SwiGLU (exact, small gains)

**What.**
- `q4_delta_gnorm.comp` (new kernel, 7 bindings incl. Z=gdn_qkvz at conv_ch,
  36 B push): Qwen4's `q35_delta` + `q4_gnorm` in one 128-thread/V-head
  workgroup: delta rule, then rmsnorm(delta_out)*ssm_norm*sigmoid(z) written
  directly to `gdn_gn`. `gdn_delta_gnorm_set`; both `gdn_mix_pipe` and
  `gdn_step_pipe`; `INF_QWEN4_GDN_OLD=1` restores the pair (qwen35/Muse
  kernels untouched).
- `gemv_iq_gateup.comp` (generated by `tools/ref/gen_gateup.py` from
  `gemv_iq.comp`): routed-IQ gate+up+SwiGLU. Grid x = ceil(ff/8) (256-thread
  WG, 8 waves), z = expert; each wave computes gate row r and up row r from
  the fused cache matrix (up at +`gate_b`) sharing one x slice, writes
  SiLU(gate)*up directly to X slot e row r. Push 64 B: w0..w7, gate_b,
  in_dim, out_dim, ty, tab, o_base, o_stride, n_exp; 3 bindings (W, X, O).
- `gemv_q8_gateup.comp`: shared-expert Q8_0 gate+up+SwiGLU, one wave32 per
  row, x slice reused, writes X slot 8; push g_off, u_off, in_dim, out_dim.
- `FwdKernels.gemv_iq_gateup`/`gemv_q8_gateup`; sets `moe_gateup_iq_set`
  (W=cache, X=mhc_mix_dev, O=x_buf slot 0) and `shexp_gateup_set` (W=shared,
  X=mhc_mix_dev, O=x_buf slot 8). `moe()` uses the fused path when <= 8
  experts, gate type in the gemv_iq family (IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/
  IQ4_NL), shared gate/up are Q8_0 and `INF_QWEN4_NO_GATEUP_FUSE` is unset:
  30/40 layers (IQ3_S 18, IQ2_S 9, IQ3_XXS 3). Extra-IQ layers (IQ2_XXS 5,
  IQ2_XS 4, IQ1_M 1) keep batch gate/up + shared + `silu_mul_multi`; fused
  layers run 5 kernels / 2 barriers (routed fused, shared fused, down routed,
  down shared, reduce) vs 7 / 3.
- Per-row dot/accumulation order and `silu = g/(1+exp(-g))*u` match the old
  kernels; both paths give exact ids and logits.

**Results (48-gen, interleaved, loaded desktop).**
- Gate/up fusion A/B: fused **38.3 / 38.2 / 38.1** vs old 38.3 / 38.3 / 38.4
  ms/step -> ~0.1-0.2 ms/token.
- GDN fusion A/B: fused 38.7 / 38.3 vs old 38.8 / 38.8 ms -> ~0.3 ms/token.
- Combined fused vs all-old: **38.2 / 38.5 / 38.2** vs 38.5 / 38.4 / 38.3 ms
  -> ~0.1-0.3 ms/token. 8-gen fused 42.7 ms; prompt 155.2 ms (was ~157.5).
- Exact: ids `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 /
  16.203796 / 16.121712; 24-gen ids identical to old in every variant (32
  layers fused, 8 extra layers old; all 30 GDN layers fused).

**Negatives / why gains are small.**
- LFU expert cache (`cache_freq`, ties by oldest): 6-gen trace misses identical
  to LRU (320, 202, 271, 153, 141, 133, 82, 127, 68, 50, 44 across tokens);
  48-gen LFU 38.3 / 38.5 vs LRU 38.4 / 38.4 ms. With 90 slots the steady miss
  rate (~1.2-1.3/layer) is mostly compulsory (each token selects new experts),
  not eviction policy -> reverted to LRU.
- Decay-write elimination in the fused delta: recomputing `state*decay` in
  pass 2 instead of storing it drifted the logits by 1-2 ulp
  (17.591293/16.203794/16.121710) with both bitcast and plain variants (FMA
  contraction across the recomputed product); rejected, pass-1 store kept ->
  exact.
- MoE NODMA (`INF_QWEN4_MOE_NODMA=1`, timing only): 38.3 vs 32.3/32.4 ms ->
  **expert DMA ~6.0 ms/token**. Steady MoE trace (~17 ms/token incl. trace
  overhead) is ~0.2 ms/layer all-hit and ~0.4-0.5 ms/layer on a 1-miss layer;
  non-DMA MoE is small-kernel row work: gate/up fused ~0.9 MB x 8 experts,
  down ~0.45 MB x 8, shared ~3.3 MB per layer at ~50-70 GB/s effective, plus
  barriers/poll. Launch and barrier counts are no longer the limiter; each
  fusion removed kernels/barriers for ~0.1-0.3 ms only.
- GDN/mHC burst bench (N=100, BURST=20; IC-warm numbers): Q4_K qkv 12288x2048
  0.056 ms / 252.7 GB/s, Q5_K 0.111 / 155.4, IQ4_XS 0.119 / 112.4; Q6_K out
  2048x4096 0.029 / 236.0, Q5_K 0.044 / 130.9, Q4_K 0.026 / 184.1; BF16 ba
  64x2048 0.009 / 29.6; Q8_0 mhc down 260x8192 0.016 / 142.4, mhc up 8192x256
  0.014 / 157.9. GDN (12.6 ms) is close to its DRAM/copy floor.

## Round 105: 8-row routed-down batch, fused shared Q8 fix, deferred MoE submit

**Why.** Round 104's fusions were small because the end-to-end gain was being
cancelled by two things: the first fused shared-Q8 gate/up kernel (holding
`xs[8]` across two Q8 dots) was **0.036 ms/layer vs 0.0147 old** (2.5x slower),
and routed down ran at ~68 GB/s. A new ignored microbench
(`qwen4_moe_kernels_bench`) measures each MoE/mHC kernel in burst mode without
a submit wait per kernel; it pinpointed both.

**What.**
- `shaders/gemv_iq_down8.comp` (generated by `tools/ref/gen_down8.py` from
  `gemv_iq.comp`): batched routed-IQ down for small in_dim (nblocks <= 2;
  Qwen4 ff=512). One wave handles **8 rows** (two 16-lane halves x 4 rows);
  each lane's x slice (8 vec4 per ib) is loaded once and reused for 4 rows
  (`iq_block_dot_x`), 4x less x traffic and 4x fewer waves than the 2-row
  small path; 17 u32 push (w0..w7, in_dim, out_dim, ty, tab, x_base, x_stride,
  o_base, o_stride, n_exp); grid x = ceil(out/64), z = n_exp. Reduction keeps
  the 16-lane in-order sum -> bit-identical. `FwdKernels.gemv_iq_down8`,
  `moe_down8_iq_set` (W=cache, X=x_buf, O=o_buf); used in `moe()` for IQ down
  when ff <= 512; `INF_QWEN4_NO_DOWN8=1` fallback. Extra-IQ down keeps the old
  kernel.
- `shaders/gemv_q8_gateup.comp` fixed: no `xs[8]` array; per block, load d0/d1
  and accumulate each g's 4 x floats directly into local block sums s0/s1 (same
  per-row order as gemv_q8_0), then a0 += s0. 0.0361 -> 0.0175-0.0184 ms/layer
  (old 2 Q8_0 GEMVs 0.0143-0.0157, but fused removes shared silu + barrier).
- **Deferred MoE submit.** MoE's output is only consumed on the device by the
  next pipe (combine -> mHC -> ...), so the MoE submit can be issued async:
  `Qwen4Gpu` gets a second command buffer `moe_cmd` (allocated with `cmd` from
  the same pool), `moe_fence`, and `moe_pending: Cell<bool>`. `moe()` records
  into `moe_cmd`; with defer (default; off under `INF_QWEN4_GPU_TRACE` or
  `INF_QWEN4_MOE_DEFER=0`) it ends `moe_cmd` and calls `submit_async`; the
  next pipe's own marker/fence wait (same compute queue, submission order)
  guarantees MoE completion before its results are read; the next `moe()`
  waits/resets `moe_fence`. Non-defer uses `poll.finish(moe_cmd, moe_fence)`.
  Bug found on the way: `moe_gate_dispatch` recorded shared/extra fallback
  gate/ups into `self.cmd`; it now takes a `cmd` parameter and records into
  `moe_cmd`. Exact: logits 17.591295/16.203796/16.121712, ids
  `[11751,13,561,6511,314,9338,369,11751]`, 24-gen ids identical; also exact
  with `INF_GPU_POLL=0`.

**Measured.**
- Microbench (ms/layer, IQ3_S shapes, burst 20): old routed gate/up+silu
  0.0884-0.0904 vs fused 0.061-0.064; old shared gate/up 0.0143-0.0157 vs
  fused 0.0175-0.0184 (first version 0.0361); routed down batch 0.0519-0.0547
  vs **down8 0.0348-0.0361** (-35%, 68 -> 103 GB/s); shared down 0.0094-0.0111.
- 48-gen A/B down8: all 39.7/39.1/39.2 vs down8-off 40.5/40.2/39.9 ms
  -> **~0.8-1.0 ms/token**.
- 48-gen A/B deferred MoE (same window): defer **35.1/36.5/37.3** vs sync
  37.7/37.8/38.7 ms -> **~1.3-1.6 ms/token**; prompt 144.7 ms vs 157.5.
- mHC fusion tried and **reverted**: `mhc_down_lo` (down GEMV + lo epilogue)
  and `mhc_up_mixed` (up GEMV + gated mean) were 0.0164 vs 0.0160 and 0.0164
  vs 0.0151 ms/stage -- slightly slower (tiny epilogue increases register
  pressure; the separate 1-3 us kernels cost almost nothing). Removed.
- Net: the exact r104 fusions + shared fix + down8 + defer take 48-gen from
  the pre-r104 ~39-40 ms to ~35-37 ms in the current window (relative A/B:
  down8 ~0.9, defer ~1.4, shared fix ~0.5, gate/up+GDN ~0.3, total ~3 ms).

## Round 106: GPU-decided MoE and deferred GDN/QSA-ffn submits

**Why.** Rounds 103/105 removed most submit/wake overhead, but every layer
still read the 256 router logits to the host for top-k + cache lookup: 30 GDN
pipes and 10 QSA projection pipes waited for router/projection vectors, and
the MoE was the only pipe that could be deferred. If the top-8, softmax,
expert-cache LRU and cache fill all run on the GPU, the whole GDN layer and
the QSA ffn+MoE block need no host read and can be recorded into async ring
command buffers; the next host-visible sync (QSA projection pipe, PLE pipe,
head) waits for them in queue order.

**What.**
- `shaders/moe_select.comp` (local 256, 4 bindings, 40 B push): parallel
  top-8 over the 256 logits via shared-memory reduction (logit desc, ties by
  id asc); lane 0 computes the top-8 softmax (max = top1), optional DLD k
  renormalization, and the exact host-LRU-equivalent cache update (hit ->
  tick = clock; miss -> victim = min tick, lowest slot on ties), writing
  per-layer meta (64 u32 words): gate_off[8], down_off[8], ids[8],
  miss_mask, n_used, slots[8], ws[8] (f32 bits), miss_count.
- `shaders/moe_cache_copy.comp` (local 256, 5 bindings, 20 B push): device
  cache fill for missed experts from the host-imported arena (now imported
  with STORAGE_BUFFER as well as TRANSFER_SRC) into cache slots, uvec4
  copies; grid x = ceil(max matrix bytes / 4096), z = 24 (expert k = z/3,
  matrix m = z%3); identical bytes to the old DMA copies. Bench: 1 miss
  0.191 ms (7.09 GB/s), 8 misses 1.55 ms (6.98 GB/s) -- the PCIe ceiling,
  same as the timeout-free DMA engine.
- Device-decided MoE kernels (`tools/ref/gen_dev_moe.py` from the existing
  kernels, so per-row math/reduction stay identical): `gemv_iq_gateup_dev`
  (4 bindings, 32 B push), `gemv_iq_down8_dev` (4 bindings, 36 B push),
  `gemv_iq_extra_batch_dev` (5 bindings, 36 B push, both extra-IQ gate/up
  and down); grid z fixed at 8, experts >= n_used exit, gate/down offsets
  read from meta. `moe_reduce_mix_dev` (5 bindings, 12 B push) reads n_used
  and ws from meta. Shared Q8 gate/up fusion and shared down are unchanged
  (static offsets), as is the extra-layer shared path + `silu_mul_multi`.
- `Qwen4Gpu`: `router_dev` + `mhc_router_logits_set` (router GEMV stays on
  device); `moe_meta` (40 x 64 u32) + `moe_meta_host` (debug); device
  `cache_ids_dev`/`cache_tick_dev` (init 0xFFFFFFFF/0); select/copy/dev sets;
  `moe_clock`; an 8-slot async ring (`ring_cmds`/`ring_fences`/
  `ring_pending`/`ring_next` + `ring_acquire`/`ring_submit`).
  `record_moe_gpu` records select -> barrier -> copy -> barrier -> gate/up
  (+shared) -> barrier -> down (+shared) -> barrier -> reduce.
  `gdn_layer_gpu` records the whole GDN layer (combine -> attn mHC -> GDN ->
  combine -> ffn mHC -> router -> `record_moe_gpu`) in one ring command
  buffer and submits async; `qsa_ffn_moe_gpu` uploads the host attention
  block and records wo + combine + ffn mHC + router + `record_moe_gpu`
  async. `gdn_delta_gnorm`/`dispatch_dev` take a command buffer.
- `qwen4_cpu`: `gpu_moe_on()` default; GDN layers call `gdn_layer_gpu`,
  QSA layers keep the host attention (`qsa_mix_pipe` still syncs for the five
  projection vectors) and then call `qsa_ffn_moe_gpu`; `INF_QWEN4_HOST_MOE=1`
  or `INF_QWEN4_GPU_TRACE=1` keep the round-105 host top-k/cache path
  (`moe`, `gdn_mix_pipe`, `mhc_ffn_pipe` untouched). `dld_k` is shared.
- Sync points per token drop from ~51 waits (30 GDN router + 10 QSA proj +
  10 QSA ffn + head) to ~13 (10 QSA proj, PLE, head). QSA sparse attention
  itself remains a host step; moving it to the GPU would remove the last
  10 waits + `qsa_host`.

**Correctness.**
- `qwen4_select_copy_bench` (ignored test): over 20 steps with near-tie
  logits the GPU top-8 ids and cache state (ids/tick/slots/miss mask/offsets)
  match the CPU model exactly; DLD6 ids/n_used/ws-tail match; softmax ws
  differs by at most 1.49e-8 because GPU `exp` != CPU `expf` (UCRT `expf` is
  itself 1 ulp below correctly rounded on ~8e-5 of inputs, so no GPU exp can
  be bit-identical in general).
- Greedy ids are exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`;
  24-gen ids identical to round 105; 48-gen greedy text identical.
- Logits are *not* bit-identical: 17.591293 / 16.203793 / 16.121712 vs
  17.591295 / 16.203796 / 16.121712 (drift 2-3e-6 from the 8-way softmax
  weights). `INF_QWEN4_HOST_MOE=1` keeps the bit-exact reference
  (17.591295/16.203796/16.121712, 24-gen exact). This is the first
  non-bit-exact default Qwen4 path; the trade is the GPU top-k/softmax.
- New path ids exact with `INF_GPU_POLL=0`; `INF_QWEN4_DLD=6` runs (GPU DLD
  n_used/ws); trace path still old (280 moe lines / 7 tokens).
- `INF_QWEN4_MOE_STATS=1` prints per-layer miss counts after each token.

**Measured** (loaded desktop; same-window A/B).
- 48-gen, host round-105 vs GPU round-106: host **35.5/35.9** (also
  35.2/35.9/36.7 in the previous window) vs new **33.7/34.3** (also
  33.9/34.0/34.2) ms/step -> **~1.8-2.5 ms/token (~5-6%)**; prompt neutral
  (289-292 ms; first token is copy-bound: 320 cold misses x 1.35 MB =
  432 MB at ~7 GB/s). Greedy 48-gen text identical.
- Breakdown (8-gen, earlier window): single-thread select was **12.1 ms/token
  (0.3 ms/layer)**; rewriting top-8 as a 256-thread reduction cut the new
  path from 49.3 -> 38.4 ms/step and select to ~0.2-0.5 ms/token. Cache copy
  ~9.5 ms over 8 gen with ~40-60 misses/token (cold/transitional) at
  6.8-7.0 GB/s; steady miss counts over 24 gen: 133, 82, 127, 68, 50, 44, 54,
  43, 66, 61, 32, 42, 84, 34, 35, 46, 24, 65, 28, 21, 23, 23, 26, 24 (~20-65
  per token; 90 slots cover the hot set); first prompt token 320 misses,
  then 202/271/153/141.
- Microbench: copy 1 miss 0.191 ms (7.09 GB/s), 8 misses 1.55 ms (6.98
  GB/s); old DMA ~6.5 GB/s. Cache-fill bytes are the same as round 105; the
  win is the removed host reads/top-k/cache work and ~38 fewer syncs.

## Round 107: QSA attention on GPU and one host wait per token

**Why.** After round 106 the QSA projection pipe still synced every QSA layer
(10 per token) because the CPU computed the sparse QSA attention from the
five projection vectors, and the residual copy + PLE pipe were still sync
submits. The QSA math is small and regular (4-head indexer, 4-cell pool,
top-512 pools, 16-head GQA over 2 KV heads, head_dim 256) and fits on the
GPU; moving it removes the last projection syncs and the host attention.

**What.**
- `shaders/qsa_prep.comp` (local 256, 7 bindings, 32 B push): per token:
  raw indexer key -> 4-cell ring; on block completion mean -> RMSNorm ->
  partial NeoX RoPE at block start -> pooled key; indexer query rows
  (RMSNorm + RoPE); K per-head RMSNorm + RoPE into the layer's K history
  cell `pos`; raw V into V history cell `pos`; query normalized `q_n` and
  sigmoid `gate` from `wq`. Host-precomputed `theta^(-2j/64)` frequencies
  are passed in a device buffer (matches CPU `powf`); `cos/sin` are GPU.
  `qg` first/second halves are q/gate as in the CPU reference; `n_rot=64`.
- `shaders/qsa_select.comp` (local 256, 3 bindings, 20 B push): **dense
  shortcut** when `n_cells <= 2051 = top_k + kpool - 1` (all pools selected +
  tail => every cell attended): fills `sel = 0..n_cells-1` directly (no
  indexer scores needed). Sparse (`n_cells > 2051`): indexer scores
  `(1/sqrt(128)) sum_h ReLU(qrows_h . pooled_p)` in shared memory, parallel
  rank by (score desc, index asc), top 512 pools (top_k/kpool) in rank order,
  then the incomplete tail cells padded with sentinel `n_cells` to kpool-1=3.
- `shaders/qsa_attend.comp` (local 256, 5 bindings, 16 B push; grid x=16):
  one WG per query head; GQA `kh = h/8`; `scale = 1/sqrt(256) = 0.0625`;
  scores = q_n . K_hist[cell]; softmax; `attn[h] = gate * sum p*V_hist[cell]`
  into device `qsa_attn`.
- `Qwen4Gpu`: `QsaGpuCfg` + `qsa_slots`; per-layer norm vectors (`q_norm`,
  `k_norm`, `idx_q_norm`, `idx_k_norm` = 768 f32/layer) and RoPE inverse
  frequencies; fixed scratch (`qsa_tmp` qrows/qn/gate, `qsa_sel`, `qsa_attn`);
  `prepare_qsa(ctx)` allocates the ctx-sized K/V history and pool state and
  builds the three sets; `wo_qsa_set` runs the `wo` GEMV reading `qsa_attn`
  directly; `record_qsa_attn` + `qsa_layer_gpu` record the whole QSA layer in
  one deferred ring submit (combine -> attn mHC -> five projections ->
  prep/select/attend -> wo -> combine -> ffn mHC -> router ->
  `record_moe_gpu`).
- `write_residual_deferred` (copy on the ring) and `ple_pipe_deferred`
  (single PLE layer: Qwen4 layer 1) are deferred too; with GDN/QSA/ffn on the
  ring a token now has **one host wait: `finish_head`** (was ~13 after r106,
  ~51 before).
- Cache reserve: the 4 GiB u32 cache cap normally fills 90 slots, leaving
  only ~160-200 MiB free on the 8 GB card. `open_with_ctx` (Session passes
  `--ctx`) and `Qwen4Gpu::open` auto-reduce the cache slots so the QSA state
  fits: ctx 16384 -> **76 slots** + 660 MiB QSA state; ctx 4096 -> 88 + 165;
  ctx 2048 -> 90 + 83; ctx 32768 -> 59 + 1320. `INF_QWEN4_CACHE_SLOTS`
  overrides the auto size (and may make QSA fall back to host if it no longer
  fits). `--ctx > 32768` or `INF_QWEN4_HOST_QSA=1` (or alloc failure) uses
  the round-106 host QSA attention + `qsa_ffn_moe_gpu` path.

**Correctness.**
- `qsa_gpu_bench` (ignored test): dense 8 tokens vs CPU `qsa_attention_pre`
  max diff **6e-8**; sparse 2100-cell history max diff **2.8e-7**; selected
  cell *sets* equal (one near-tie pool pair swapped rank by indexer FMA
  rounding; sel first 12 identical).
- End-to-end greedy ids exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`;
  24-gen ids identical; 48-gen ids identical to host-QSA
  (`gpu==host` over 48 tokens); a 30-token prompt 16-gen ids identical.
- Logits drift: 17.591297 / 16.203794 / 16.121712 vs round-106
  17.591293 / 16.203793 / 16.121712 (+4e-6/+1e-6/0); 30-token prompt first
  logits 23.300217 vs 23.300215, 15.661877 vs 15.661871. Sources: GPU
  `exp`/`cos`/`sin` and FMA contraction in indexer GQA dots (the round-105
  host path with `INF_QWEN4_HOST_MOE=1` is still bit-exact:
  17.591295/16.203796/16.121712).
- Fallbacks verified: `INF_QWEN4_HOST_QSA=1` (host attention + GPU MoE),
  `--ctx 512` (48-gen ids equal), explicit `INF_QWEN4_CACHE_SLOTS=90`
  (alloc fails -> host QSA, ids exact), trace path old (280 moe lines / 7
  tokens), `INF_QWEN4_HOST_MOE=1` exact.

**Measured** (loaded desktop; same-window A/B, 48-gen).
- GPU QSA (cache 76): **32.3/32.4 ms**/step, prompt 284.0/284.1 ms.
  Host QSA cache 76: 33.6 ms, prompt 287-288 ms.
  Host QSA cache 90 (= round-106 default): 34.0/34.2 ms, prompt
  287.8/288.1 ms. -> **~1.7-1.9 ms/token** vs r106 (~1.2-1.3 ms QSA gain
  plus the cache reserve), prompt ~4 ms faster.
- Attention shape: dense (n_cells <= 2051) is all cells; sparse top-k =
  2048 cells + 3 tail. Short-context per-layer K/V traffic is tiny; at the
  top-k limit the 16-head GQA kernel re-reads K/V 8x (2 KV heads) ->
  ~650 MB/token at pos ~2048, so a GQA-shared (2 WG, 8 heads per KV head)
  variant is the natural next optimisation for long contexts.

## Rounds 108-111: QSA K/V f16/q8, sparse validation, Qwen4 prefix reuse

- **Round 108 (QSA K/V f16):** K/V history packed as half2 (2 values/u32 word)
  in `qsa_prep`/`qsa_attend`; indexer pool stays f32. State 660 -> 340 MiB at
  ctx 16384 (cache 76 -> 83 slots), 680 MiB/75 slots at ctx 32768 (was
  1320/59). Greedy ids exact 8/24/48-gen + 30-token prompt; logits drift
  ~1.3e-4 (f16 storage); bench dense 1.2e-4 / sparse 2.4e-7; 48-gen 32.8-32.9
  vs host 34.3 ms.
- **Round 109 (QSA K/V q8_0):** default history is 8 blocks of 32 values per
  KV head row; each block = f32 scale + 32 signed int8 (9 words, 1.125 B/val).
  State 200 MiB @16k (cache 87), 400 MiB @32k (cache 82). `INF_QWEN4_QSA_KV=f16`
  restores the round-108 layout. Greedy ids exact 8/24/48-gen and 30-token
  prompt; logits drift -0.02..-0.03 short context, up to ~0.4 at 2058-token
  prefill (recurrent/MoE amplification; ids identical). Bench dense 9.7e-4,
  sparse 2100 6.4e-7. 48-gen 33.0-33.2 vs host 34.2-34.5 ms.
- **Round 110 (GQA-shared attention + sparse end-to-end):** `qsa_attend_gqa`
  (2 WGs, 8 wave32 subgroups, shared-decoded K/V, online softmax) matches the
  16-WG kernel to <=3.7e-7 on dense n=600 and 8.4e-7 sparse vs CPU, but is
  slower: 2.82 vs 2.33 ms at n_sel 2041 (host-visible bench), 39.8 vs 35.5 ms
  decode at 2058 tokens. Default stays 16-WG; `INF_QWEN4_QSA_GQA=1/auto`
  opts in. 2058-token prompt: host f32 QSA prefill 127.3 s / decode 96.5 ms;
  GPU q8 60.5 s / 35.5 ms; f16 62.6 s / 37.4 ms; GQA 64.9 s / 39.8 ms; all
  produce greedy ids `[561,6511,314,9338,369,11751,13,561]`; raw logits differ
  by 0.1-0.5 across the four (long-prefix sensitivity), q8 vs host 0.38.
- **Round 111 (Qwen4 prefix reuse):** `Q4SN` v1 snapshots in `Qwen4Gpu`:
  GDN conv (2.9 MiB) + delta (30 x 2 MiB) state per recurrent layer, PLE conv
  history, QSA K/V cells `0..pos`, completed pooled blocks + 4-cell raw ring
  per QSA layer, tokens. `Runner`/`Session` snapshot hooks; removed the Qwen4
  `reuse=0` special case. Save ~40 ms / restore ~15 ms (16 MiB staged copies);
  ~67 MiB at short prefixes, ~270 MiB at full 16k. Serve: identical prompt
  full reuse (`cached_tokens=17`, prompt 0 ms, 315 vs 1199 ms total, same
  content); turn2 `cached_tokens=13/40` (1264 vs 2057 ms, same content);
  long-prefix turn `cached_tokens=64/90` (1060 vs 3400 ms, `Rome.` identical).
  Host-fallback modes keep full replay (`supports_state_snapshot()==false`).

## Round 112: femto-mini-1.0_26B (inkling2_loop) phase 1 — CPU reference

**Why.** The model is Thinking Machines' Inkling-2 looped MoE: 24 physical
layers (prelude 0..5, core 6..17 x3 passes = 48 cache slots, postlude 18..23),
hidden 2304, 24 q / 8 kv heads x 128 (no RoPE; relative bias + sinks + qk L2
clip + sigmoid output gate), 128 experts top-8 (sigmoid routing + exp_probs_b
bias + route_scale 8 + SiTU), shortconv k=4 on K/V/post/FFN, depth-attention
residual mix, loop cross-pass control MLPs, final softcap 30, vocab 201024
padded / 200058 usable. Weights are Hadamard-folded (`prism.hadamard`): 193
folded weights + inverse-only `token_embd`; experts are PTQ1_0 (ggml type 143,
ternary {-1,0,+1} per 128, 1.75 bpw, 5.35 GiB).

**What landed.**
- `inf-gguf`: PTQ1_0 block layout `(128, 28)` (qs[24]|qh[2]|d f16) and
  dequant (5 trits/byte over 16 streams els 0..79, 8 streams els 80..119,
  4 trits/byte over els 120..127; `u8` product wrap then `(q*3)>>8` ->
  `(xi-1)*d`, d = f16 amax). `gguf` now lists the 704 tensors.
- `inferdna2-model`: `Inkling2Config` + `PrismConfig`; `inkling2`/
  `inkling2_loop` arch parse; per-layer heads, SWA pattern (full at 5/11/17/23),
  rel length 16/extent 1024, qk/rel clips, tau floor 8192/alpha 0.1, loop
  6..18 x3 rank 64, attn_res block 6, SiTU beta 4/lb 25, route_scale 8,
  softcap 30; prism sign widths/values, per-weight block sizes, names,
  inverse names, validation.
- `inferdna2-tokenizer`: `pre="inkling2"` -> GPT4O/llama4 regex +
  `ignore_merges` (exact vocab-token word emitted directly, else BPE), no BOS;
  chat template context `reasoning_effort=0.9`, `tojson(sort_keys/separators)`
  kwargs stripped for minijinja.
- `femto_prism.rs`: normalized Sylvester-Walsh Hadamard / FWHT; `HadamardFold`
  (forward `H(D x)`, inverse `D(H z)`), per-weight block sizes; weight-set
  validation.
- `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto`: full f32 CPU
  reference (PTQ1_0/F32/BF16/Q3_K matvecs, threaded; per-slot KV+conv state,
  snapshots <=256 positions), CLI `gguf/tok/run/chat`; `INF_FEMTO_TRACE=1`,
  `INF_FEMTO_THREADS`; `INF_LOGITS_OUT` for full-logit dumps.
- Fixture/oracle: `tools/ref/femto_oracle.md` (spec + oracle), upstream source
  dumps and oracle outputs under `tools/ref/femto_upstream/` (not tracked per
  repo policy; `femto_upstream/` is ignored, only `*.md` at tools/ref root are
  tracked), `tools/ref/round112_femto.md`.

**Validation (patched llama.cpp master 70138320 oracle).**
Upstream master lacks `prism.hadamard.weight_block_sizes`, folds `attn_rel`,
and whitelists `inkling2*`; a 4-edit local patch (`oracle_patch.diff`) builds
and runs the model CPU-only. Oracle greedy: `"The capital of France is"` ->
`[152717,13,68014,371,151451,149879,151194,149884]`; `"Hello"` -> 16 ids;
chat prompt starts `[200001,200008]`. Ours: prompt1 **8/8 exact**, Hello
**16/16 exact**, chat start exact; first-step logits vs oracle r=0.999970,
mean|diff| 0.0276, rms 0.0347, max|diff| 0.169, top-1/5/10/20 overlap
1/1,5/5,10/10,20/20, argmax 152717 (27.058308 vs 27.064117; rank 16/17 swap
with ~0.002 margin). Residual is expected: the oracle's PTQ1_0 CPU matvec
quantises activations to q8_0; our reference is f32. Tokenizer ids match the
oracle on ASCII/number/space/special probes and the chat prompt (22 ids).
`cargo test --release --workspace` green: engine 58 + 13 ignored, gguf 10,
model 3, serve 6, tokenizer 2. Warm CPU speed ~4.3 s/token (16 threads); cold
first prefill read 5.76 GiB (~125 s).

**Limits / next (phase 2).**
CPU reference only: no Vulkan PTQ1_0 GEMV/dequant, no `serve`/`bench`/
`calibrate`, `--spec` rejected; `flow` capability table not femto-aware;
snapshots capped at 256 positions (longer prompts replay); SWA/dist>=1024
implemented but not run end-to-end in inferdna2 (oracle longctx reference
exists); EOS 200006 wired but stop-on-EOS not exercised; chat/tools: plain
text only (no Inkling response/tool parser; reasoning_effort fixed 0.9);
vision/mmproj out of scope; no MTP.

## What is not done / next steps

1. **GPU prompt / spec verify / MTP**: prefill and DFlash verify run on CPU
   (batched layer-major GEMMs); batched GPU forward (IQ3_XXS/Q4_K/Q5_K GEMMs +
   GPU attention/KV, taps) would make DFlash clearly faster than CPU-only (now
   ~equal: 2009 vs 2017 ms, both 14/14) and is the stepping stone to GPU prompt
   batching/MTP. The Qwen4 work (M6 rounds 82-94) is a working template for
   batched GPU prefill on this card.
2. **GPU attention at long context**: measured +12 ms at 2160 tokens (hybrid steady 280 vs 256 at 973); `muse_attn` runs one wave per query head
   and scans `start..=pos` online (31 heads = 31 waves per layer); at ctx 2k+
   split the heads/K across more workgroups and/or a two-pass LDS softmax
   (`r99_research_llm_asm.md`: `attn_decode_split_*` pattern; target
   `n_heads x n_splits >= ~112` workgroups). Also needed before dropping the
   64-token host-attention threshold (`INF_MUSE_GPU_ATTN=0` is host-only).
3. **KV sync after long-context spec / snapshots**: round 99 delta sync uploads only accepted draft rows after verify (post-verify steps 272-290 ms vs 328 first step at 2160 tokens); a full sync is ~20-24 ms at 1k and ~53 ms at 2160 tokens, and snapshot/restore still pays it once; device-side copy/rollback (or GPU verify) would remove it.
4. **GPU kernel layout**: IQ3_XXS SoA + 256-WG (round 100) and Q4_K 256-WG
   (round 101) are at/near the 125.8 GB/s copy ceiling of this 6600M; Q5_K
   2/4-row and 256-WG regressed (VGPR/spill; reverted). Remaining here: Q5_K
   head (8.4 ms @110 GB/s; 4-row + factored terminal/repack or on the XT),
   Q6_K/IQ4_XS/BF16 small matrices (31-69 GB/s; x-sharing rows), wq 64-72 GB/s
   (small matrix overhead). After the RX 6600 XT swap rerun
   `INF_MUSE_GPU_BENCH_SOA=1` and the extended bench; test 4 rows/wave +
   fused gate+up+SwiGLU where the current card is already saturated.
5. **CPU layers** (21 at default 31; ~160 ms of the 239-242 ms short step):
   memory-bound at ~25-27 GB/s; CPU-only 409 ms vs llama CPU-only 380 ms in the
   same window. Dispatch overhead is ~28 us x 168 calls (hybrid) or 416 calls
   (CPU-only) = 4.7 / 11.6 ms; a spin-barrier pool or fewer/larger dispatches
   could recover most of that. Pair fusion gives no kernel gain (measured);
   CPU attention now parallel at long ctx. `INF_MUSE_THREADS` default 16: at
   short ctx 16 > 12 > 8 (e.g. CPU-only 389 vs 447/575 ms in the quiet scan).
6. **Qwen4 / other engines**: **round 112: femto-mini-1.0_26B (`inkling2_loop`) CPU reference.** PTQ1_0 (type 143) loader/dequant, ModelConfig + prism.hadamard per-weight folding, tokenizer `pre=inkling2` + `ignore_merges`, Hadamard fold utilities, full f32 reference (24 layers, loop core x3, 48 slots, relative-bias/sink/clip/gate attention, shortconv, depth mix, loop control MLPs, sigmoid MoE route_scale 8 + SiTU, softcap 30/unpad 200058); validated vs locally patched llama.cpp master 70138320 oracle: prompt1 8/8 ids exact, Hello 16/16 exact, chat start exact, logits r=0.99997; CPU-only ~4.3 s/token; no Vulkan/serve/vision/tool parser yet. Round 111: QSA K/V f16 -> q8 history QSA K/V f16 -> q8 history, sparse >2051 validated, prefix reuse.** Round 108: QSA K/V history packed half2 (f16), 660 -> 340 MiB @16k, cache 76 -> 83 slots, logits drift ~1.3e-4, ids exact. Round 109: q8_0 K/V (per-32 block: f32 scale + 32 int8), 200 MiB @16k / 400 MiB @32k, cache 87/82 slots; `INF_QWEN4_QSA_KV=f16` keeps the near-lossless layout; greedy ids exact, q8 logits drift ~0.02-0.03 (short) / ~0.4 (2058-token prefill, ids exact). Round 110: GQA-shared 2-WG attention kernel (8 query heads share shared-decoded K/V, online softmax) validated <=3.7e-7 vs 16-WG but slower at every tested n on RX 6600M (2 CUs, barriers; 16-WG q8 K/V already L2/L1-served) -> default off, `INF_QWEN4_QSA_GQA=1/auto` opt-in; sparse >2051 end-to-end 2058-token prompt: host f32 prefill 127.3s/decode 96.5ms vs GPU q8 60.5s/35.5ms, identical greedy ids. Round 111: Qwen4 full-state snapshots (Q4SN: GDN conv/delta 30 layers, PLE hist, QSA K/V 0..pos + pooled blocks + raw ring, tokens); Session no longer forces Qwen4 replay; serve identical prompt cached 17/17 (315 vs 1199 ms), turn2 cached 13/40, long-prefix cached 64/90 with content identical to fresh replay; save ~40ms/restore ~15ms, snapshot ~67 MiB at short prefix. Round 107: QSA attention on GPU QSA attention on GPU + one wait per token.** `qsa_prep` (RoPE/norm/pool/history), `qsa_select` (dense fill for n_cells <= 2051; sparse indexer top-512 pools + tail), `qsa_attend` (16-head GQA, 2 KV heads, hd 256, scale 0.0625, sigmoid gate) write `qsa_attn`; `wo` GEMV reads it directly; `qsa_layer_gpu` records the whole QSA layer as one deferred ring submit; `write_residual_deferred` + `ple_pipe_deferred` mean **one host wait per token (head)**. QSA K/V history f32: 40 KB/token -> 660 MiB at ctx 16384; `open_with_ctx` auto-shrinks cache 90 -> 76 slots to fit (ctx 32768 -> 59 slots/1320 MiB; ctx 2048 -> 90/83 MiB); `INF_QWEN4_HOST_QSA=1` or ctx>32768 -> r106 host QSA path. 48-gen **32.3/32.4 vs 34.0/34.2 ms** r106 default; prompt 284 vs 288 ms (~1.7-1.9 ms/token). Greedy ids exact (8/24/48-gen; 30-token prompt identical; gpu==host 48 ids); logits drift 4e-6/1e-6/0 (17.591297/16.203794/16.121712 vs 17.591293/16.203793/16.121712); ignored `qsa_gpu_bench` dense diff 6e-8 / sparse 2100-cell 2.8e-7. Remaining: GQA-shared long-context attention (8x less K/V traffic), MoE cache-miss copy (~6-8 ms, >90 slots need u64 offsets), bit-exact only via host path. Round 106: GPU-decided MoE + deferred GDN/QSA-ffn (~1.8-2.5 ms; ids exact, logits 2-3e-6). Round 105: down8 + shared-Q8 fix + deferred MoE. Round 104: GDN/gate-up fusions; LFU/decay-write negatives; GDN near DRAM floor. Research reports
   `r99_research_aidevgen.md` (aidevgen-engine is a llama.cpp fork: Vulkan is
   stock, no RDNA2 benchmarks, no stock GSQ-RCO IQ3_XXS release; DLD top-5/6
   expert reduction, FR-Spec 65k draft vocab and BF16 ngram table are the
   ideas worth testing on Qwen4) and `r99_research_prior_art.md` (Rust/Vulkan
   engines, KV-quant and 8 GB placement techniques).
