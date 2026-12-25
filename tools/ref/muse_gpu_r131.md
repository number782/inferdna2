# Round 131 — Muse GPU: DFlash/prompt-lookup verify + chunked prefill on GPU (opt-in)

Scope: `crates/inferdna2-engine/src/muse_gpu.rs`, `muse_cpu.rs`, new
`shaders/muse_gemm_iq3_soa.comp` (`muse_dflash.rs` unchanged; draft stays CPU).
No CLI/runner/serve/doc edits; flags are env-only, **default off**.

## TL;DR

- **Landed: GPU DFlash / prompt-lookup verify for the offloaded layers + GPU
  batched Q5_K head** behind `INF_MUSE_GPU_VERIFY=1` (default off). Offloaded
  layers `0..ngl` run their 8 matrix products on the packed VRAM weights with a
  new IQ3_XXS SoA batched GEMM (`muse_gemm_iq3_soa.comp`, 16 tokens x 64 outputs
  per WG) and the existing `gemm_q4k_n64` (wk/wv) / `gemm_q5k_n64` (head);
  RMSNorm, qk-norm, RoPE, attention, output gate, SwiGLU and host KV stay CPU
  (identical state/snapshots/taps).
- **Verified gain** (p2, DFlash k14, ctx 2048, warm, same window):
  verify **~1883 -> ~1368 ms (-27%)**; 16-gen **2651 -> 2196 ms (-17%)**,
  6.0 -> 7.3 tok/s; 24-gen **5093 -> 4367 ms**, 20/20 accepted both, **ids
  identical** (24/24). p2 prompt-lookup k8: gen **2784 -> 2153 ms**, 15/15
  accepted both, ids identical.
- **Short prompt**: 8-gen gen **4488 -> 4228 ms**; one near-tie flips relative
  to CPU verify (CPU verify margin **0.0018**): GPU verify picks `26049`, which
  is what the **base non-spec greedy** picks (`[13796,26,589,7963,323,26049,
  373,30827]`), while CPU verify picks `11698`. See parity section — this model
  amplifies tiny GEMM rounding enormously (one GPU layer alone gives the same
  ~1.5-logit spread), so treat enabling as a numerics change on near-ties, not
  as bit-parity with CPU verify.
- **Prompt prefill on GPU: win for short prompts, neutral-to-slower at p2.**
  Short 6-token prompt: **1320 -> 1030 ms (-22%)**, id identical (GPU layers
  398 ms vs CPU-31-layer est. ~900 ms). p2 55-token prompt: **~+2-5% slower**
  (chunk 4743 vs 4539 ms; 4 token tiles, FFN ~0.61 TFLOPS vs CPU tiled
  ~0.8-1.0 TFLOPS). So `INF_MUSE_GPU_PREFILL=1` pays where CPU tiled GEMM is
  underutilized (short chunks, m <= ~16) and should be gated by chunk size in
  any mixed workload; default off.
- Workspace tests green: engine **62 passed / 25 ignored** (2 new ignored GPU
  tests), gguf 10, model 3, serve 65, tokenizer 11, kernels/vulkan 0; 0 failed.
  New shader compiled by the normal build (`muse_gemm_iq3_soa.comp`).
- Logs/evidence: `tools/ref/scan_work/muse_gpu/` (`off_p2_df.log`,
  `on_p2_df.log`, `prefill_p2_df.log`, `base_p2_df.log`, `workspace_tests.log`).

## Env flags (all default off)

| Flag | Effect |
|---|---|
| `INF_MUSE_GPU_VERIFY=1` | GPU matmuls for **verify chunks** (`all_logits` forward chunks up to 16 rows: DFlash `[anchor]+drafts`, prompt-lookup `drafts`) + GPU batched Q5_K head for the `m>1` rows. |
| `INF_MUSE_GPU_PREFILL=1` | GPU matmuls for **prompt prefill chunks** (`m <= 64`, i.e. the default chunk 64; `>64` chunks fall back to CPU). Short prompts: -22%; p2: neutral/slower (see prefill section). |
| `INF_MUSE_GPU_CHUNK_PROF=1` | Print per-chunk stage totals (`qkv/attn/wo/ffn/head`, chunk total) to stderr. |
| `INF_MUSE_TEST_NGL=<n>` | Test-only: shrink offloaded layers in `muse_gpu_verify_matches_cpu` for divergence diagnostics. |

Both flags are read in `MuseGpu::open` (`batch_on`): when neither is set, **no
new kernel, no staging buffers, no descriptor sets are allocated** — default
VRAM fit (31 layers + GPU head), decode path and CPU verify/prefill are
byte-for-byte the previous code. The off runs below are the default path and
match the pre-change binary's baseline (verify 1869.2 ms on the old binary vs
1867.9/1897.8 ms off after the change). When enabled, batch staging costs
~36 MB of host-visible buffers (64-row X/O regions + 16-row head logits);
31+head still fit in every run here (same `31/52 layers + GPU head` line).

## What landed

### 1. `shaders/muse_gemm_iq3_soa.comp` (new, 143 lines)
Batched IQ3_XXS GEMM `C[M,N] = X[M,K] @ W[N,K]^T` directly on the Muse
SoA-repacked layout (`[d: 2*nb][qs: 64*nb][gas: 32*nb]` per row) that decode
already uses: 16 tokens x 64 outputs per 128-thread WG (4 tokens x 2 rows per
thread, X staged transposed in 16 KB LDS), per-(token,output) accumulation
order identical to the standard-layout `gemm_iq3x_n64`. 5 u32 push
(`w_byte_off, in_dim, out_dim, m_tokens, tab_word`); grid
`[ceil(N/64), ceil(M/16), 1]` — handles any `m` up to 64.
Isolated validation (ignored `muse_gemm_iq3_soa_matches_generic`, real repack
+ random weights, m=7): **bit-identical** to `gemm_iq3x_n64` (max_diff 0) for
`128x6656`, `64x19968`, `96x4096`, `64x1024`.

### 2. `muse_gpu.rs` (+~500 lines)
- `BatchBufs`: host-visible/mapped staging — `x_iq` (64x19968 f32, Q8_K-
  dequantized IQ inputs), `x_raw` (64x6656, raw f32 for Q4_K wk/wv), per-matrix
  output buffers `q/k/v/gate/proj/fg/fu/down` (64 rows each), `head`
  (16x202048 logits). Allocated only when `batch_on`.
- Per offloaded layer 8 batch descriptor sets (`bsets[0..8]`, order wq, wk, wv,
  wgate, wo, ffn_gate, ffn_up, ffn_down): IQ3_XXS mats bind the new kernel;
  Q4_K mats bind `kernels.gemm_q4k_n64`; plus `set_bhead` binding the resident
  Q5_K head to `gemm_q5k_n64`.
- `batch_qkv` (wq,wgate on X_iq + wk,wv on X_raw, one submit, 4 readbacks),
  `batch_wo`, `batch_ffn_gu` (gate+up in one submit), `batch_ffn_down`,
  `batch_head` (m<=16), `has_batch`/`has_batch_head`. Drop unmaps the staging.
- The chunk path uses the **same activation convention as the CPU chunk path**:
  Q8_K-quantize-then-dequantize (`q8k_dequant`, equal to `quantize_q8k` values)
  for IQ3_XXS GEMMs; raw f32 for Q4_K wk/wv; raw f32 rows for the head are
  Q8_K-dequantized like the CPU `q8k` head. (Decode `gpu_input` uses the same
  q8k-dequant convention for its IQ GEMVs.)

### 3. `muse_cpu.rs` (+416 lines)
- `MuseCpu` fields `gpu_prefill`/`gpu_verify` (from env at open) +
  `set_gpu_chunk(prefill, verify)` for tests.
- Free fn `chunk_layer_gpu(...)`: one offloaded layer's chunk forward — CPU
  attn-norm -> q8k rows -> `batch_qkv` -> CPU qk-norm/NORM-RoPE/host KV write
  -> CPU per-token GQA/SWA attention+gate (`attention_par`) -> q8k -> `batch_wo`
  -> CPU post-attn norm+residual -> CPU FFN norm/q8k -> `batch_ffn_gu` -> CPU
  SiLU*up/q8k -> `batch_ffn_down` -> CPU post-FFN norm+residual. All in the
  same order/math as the existing CPU layer body; taps are captured by the
  caller before the branch.
- `forward_chunk_opts`: when `gpu_chunk` (batch staging present, `m <= 64`,
  `ngl > 0`, and `gpu_verify` for `all_logits` chunks / `gpu_prefill` for prompt
  chunks) layers `l < ngl` call `chunk_layer_gpu`; remaining layers keep the
  existing CPU code. `all_logits` with `m > 1` uses `batch_head` when the GPU
  head is resident (else old CPU `gemm_q5k_batch`); `m == 1`/prompt head already
  used the GPU head via `head_from_x`.
- Stage profiler behind `INF_MUSE_GPU_CHUNK_PROF`; ignored parity test below.

### 4. Tests added (both `#[ignore]`, GPU + real model)
- `muse_gpu::bench::muse_gemm_iq3_soa_matches_generic` — bit-identical SoA vs
  standard-layout GEMM on 4 shapes.
- `muse_cpu::tests::muse_gpu_verify_matches_cpu` — replays the short-prompt
  DFlash sequence through the same `MuseCpu` with CPU verify vs GPU verify and
  compares per-row logits/top-1/margins (`INF_MUSE_TEST_NGL` for diagnostics).

## Validation

### CLI id parity (greedy, `--temp 0 --token-ids`)

| case | default (verify CPU) | `INF_MUSE_GPU_VERIFY=1` | verdict |
|---|---|---|---|
| p2 DFlash k14 n16 | `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]`, 14/14 | same, 14/14 | identical |
| p2 DFlash k14 n24 | 24 ids (incl. `56037,51407,341,290,24681,52211,93111,2185`), 20/20 | same, 20/20 | identical |
| p2 DFlash k14 n32 | 32 ids (adds `290,65741,26,589,7202,27756,92637,67072`), 28/28 | same, 28/28 | identical |
| p2 prompt-lookup k8 n16 | 16 ids as above, 15/15 | same, 15/15 | identical |
| p2 prefill (`GPU_PREFILL=1`) + CPU verify | 16 ids as above | same | identical |
| short prompt `--max-new 1` (`GPU_PREFILL=1`) | `[13796]` | `[13796]` | identical |
| short DFlash k14 n8 | `[13796,26,589,7963,323,11698,373,13796]` (r=1/6, 3/3) | `[13796,26,589,7963,323,26049,373,30827]` (r=1/6, 1/3) | **near-tie flip**, see below |
| short base (no spec) | `[13796,26,589,7963,323,26049,373,30827]` | — | GPU verify == base greedy |

Short-prompt near-tie: `muse_gpu_verify_matches_cpu` (`ngl=31`):
`verify2` row 1 (after anchor 7963 then draft `323`): CPU top-1 `11698`
16.557304 **margin 0.001802**; GPU top-1 `26049` 16.557804 margin 0.076536.
Row max logit diff 0.44. Everything else agrees.

### Logits parity (`muse_gpu_verify_matches_cpu`, short prompt)

| metric | verify1 (7 rows: anchor 13796 + 6 drafts) | verify2 (4 rows: anchor 7963 + 3 drafts) |
|---|---|---|
| argmax mismatches | **0/7** | 1/4 (row 1, margin 0.0018) |
| max abs scaled-logit diff | 1.6177 | 0.6219 |
| mean abs scaled-logit diff | 0.1757 | 0.0884 |
| top-1 value diff (worst row) | -0.08..+0.12 | 0.0005 (flipped row), <=0.04 others |

With the head forced to CPU (`INF_MUSE_GPU_HEAD=0`) the diffs are identical
(e.g. verify1 max 1.6177, verify2 row1 0.0005) — **the GPU batch head is not
the source**; with GPU head the batch head itself is ~67 ms faster than the
CPU `gemm_q5k_batch` (verify chunk 1332.6 ms vs 1400.0 ms with CPU head).
Divergence does **not** grow with the number of GPU layers: `INF_MUSE_TEST_NGL`
verify1 max diff 1.5056 at `ngl=1`, 1.4689 at `ngl=8`, 1.6177 at `ngl=31`
(argmax 0/7 mismatches at all three) — i.e. one GPU layer's rounding (f32
accumulation vs CPU exact Q8_K integer dot) is already amplified by the
remaining CPU layers. This matches the documented tiled-vs-many sensitivity
(~5e-6 per-matrix rounding -> up to 0.53 logits; raw pre-softcap logits for
top tokens are ~150, and the 20*tanh(x/20) cap compresses steeply). No
single-layer bug is indicated: top-1 values differ by O(0.01-0.1) on non-ties
and the only argmax flip is a 0.0018-margin near-tie, which the GPU path
resolves to the same token as base greedy.

## Benchmarks (RX 6600M 8 GiB, ctx 2048, warm page cache, `--temp 0`, same window; ±5-10% noise)

p2 = `tools/ref/bench_p2_trim.txt` (55 tokens), DFlash k14 16-gen:

| run | prompt ms | verify ms | draft ms | gen 16 ms | tok/s | ids |
|---|---|---|---|---|---|---|
| OFF #1 | 4496.6 | 1867.9 | 722.6 | 2651.3 | 6.0 | ok |
| OFF #2 | 5093.4 | 1897.8 | 697.1 | 2650.7 | 6.0 | ok |
| ON #1 | 4612.0 | 1395.2 | 735.0 | 2190.6 | 7.3 | ok |
| ON #2 | 4969.7 | 1341.7 | 802.1 | 2201.5 | 7.3 | ok |
| ON prof | 4747.0 | 1333.1 | 756.1 | 2142.1 | 7.5 | ok |

verify mean **1882.9 -> 1368.5 ms (-27.3%)**; gen mean **2651.0 -> 2196.1 ms
(-17.2%, +21.7% tok/s)**. Pre-change binary baseline: verify 1869.2, gen 2660.8
(so default/off is unchanged).

Final smoke on the rebuilt binary (13:00): p2 DFlash n16 ON verify **1279.5 ms**,
gen **2034.7 ms (7.9 tok/s)**, ids identical; short prefill ON **1027.7 ms**.

DFlash n24: OFF verify 1827.8 + 1373.0, gen 5093.3; ON verify 1365.9 + 990.5,
gen 4367.4 ms (-14.2%), ids identical.
DFlash n32: OFF verify 1765.8 + 1848.6, gen 5505.5 (5.8 tok/s), 28/28 accepted;
ON verify 1350.8 + 1368.3, gen 4692.4 (6.8 tok/s, -14.8%), 28/28, ids identical.
Prompt-lookup k8 n16: OFF gen 2783.7 (5.7 tok/s); ON gen 2153.4 (7.4 tok/s,
-22.6%), 15/15 both, ids identical. (Prompt timings: 4283.1 off vs 4373.6 on,
noise; prompt stays CPU here.)
Short prompt DFlash n8: OFF gen 4487.8 (verify1 1325.9, verify2 1133.6);
ON gen 4228.1 (verify1 977.7, verify2 854.3, final decode 342.6); base no-spec
gen 1914.1 ms -> DFlash still loses on this short prompt (pre-existing: CPU
verify 4/9 accepted and low-value), GPU verify only trims ~6%.

### Stage breakdown for a verify chunk (p2, m=15, `INF_MUSE_GPU_CHUNK_PROF=1`)

```
[muse-gpu-chunk] m=15 start=55 gpu_layers: qkv=76.5 attn=30.1 wo=41.9 ffn=457.6 head=42.4 ms | chunk total=1332.6
```
- GPU 31 layers + head = **648.5 ms** (qkv 76.5, attn 30.1, wo 41.9, ffn 457.6,
  head 42.4); CPU remainder (embedding + 21 CPU layers + overhead) = 684.1 ms.
- Per-stage effective throughput: ffn 31 layers x 11.96 GFLOP = 371 GFLOP /
  0.4576 s = **0.81 TFLOPS**; qkv ~0.7 TFLOPS; wo ~0.6 TFLOPS (incl. readbacks).
  CPU verify layers are ~33 ms/layer -> GPU 31 layers ~19.3 ms/layer
  (**~1.7x**), plus head 42 ms vs ~110 ms CPU (~67 ms saved).
- CPU batch head isolation (`INF_MUSE_GPU_HEAD=0`): chunk total 1400.0 ms,
  head 0, GPU layers 596.6 ms, remainder 803.4 ms -> CPU batch head ~110 ms.

### Prefill: short prompt win, p2 wash/slightly negative

p2 prompt, `INF_MUSE_GPU_PREFILL=1` (m=55, 4 token tiles): chunk total
**4743.0 ms** = GPU layers **2708.3 ms** (qkv 288.7, attn 61.4, wo 135.5,
ffn 2222.7) + CPU 21 layers/emb 2034.7 ms, vs CPU-prefill chunk **4539.4 ms**
in the same window (prompt `--spec` timings ON 4858.0/4969.7 vs OFF
4496.6/5093.4: +2-3% within noise). qkv and wo are actually faster on GPU
(0.42 s vs ~0.57 s CPU est.), but FFN (3 x 19968x6656, 4 tiles) runs at
~0.61 TFLOPS vs ~0.8-1.0 TFLOPS for the CPU tiled AVX2 GEMM, so the FFN loss
erases the qkv/wo gain. Ids were correct with prefill on.

Short prompt `"The capital of France is"` (6 tokens with BOS), `--max-new 1`,
same window, interleaved OFF/ON/OFF/ON: prompt **1313.6 / 1022.5 / 1319.6 /
1038.3 ms** -> **-21.5%** (~290 ms), id `[13796]` identical. Profiled ON run
(m=6, one token tile): chunk total **1028.6 ms** = GPU 31 layers **398.2 ms**
(qkv 61.7, attn 3.8, wo 29.7, ffn 303.0) + CPU 21 layers/emb/head 630.4 ms;
CPU-only 6-token prefill is 1320 ms, i.e. the 31 offloaded layers cost ~900 ms
on CPU vs 398 ms on GPU for m<=16 (CPU tiled GEMM is underutilized at tiny m,
while the GPU tile always processes 16 tokens). Verdict: `INF_MUSE_GPU_PREFILL`
is a real ~22% short-prompt win but ~neutral/2-5% loss on 55-token p2; gate by
chunk size (e.g. `m <= 16`) for mixed workloads if it is ever turned on by
default.

## Remaining plan (ordered by expected value)

1. **Faster IQ3_XXS batched GEMM** (the whole lever): ffn is 457 ms of the
   648 ms GPU verify work. Current kernel is instruction/LDS-barrier bound at
   ~0.8 TFLOPS. Options: double-buffered LDS/one barrier per block; 32-output
   tiles for small `out_dim` (wq/wo); wider (64-token) M tile / 2 rows/wave
   variants; vectorized weight unpack. At ~1.5 TFLOPS: verify ~1.03 s (-45%),
   and GPU prefill would flip positive (GPU layers ~1.4 s vs CPU ~2.0 s).
2. **DFlash draft on GPU** (draft is 0.70-0.82 s of a 2.2 s 16-gen; 5 layers,
   Q4_K-heavy, f32 ~11 GiB host copy): moving the draft forward to VRAM (or
   keeping it f32 on GPU) would cut another ~0.4-0.5 s/step, larger than the
   remaining verify headroom.
3. **Prefill chunk-size gate / hybrid**: use GPU prefill automatically only for
   short chunks (m <= 16, measured -22%) and keep CPU for larger prompts; or
   GPU qkv+wo + CPU FFN for m>16 (~150 ms on p2), needs a mixed-layer branch in
   `forward_chunk_opts`.
4. **Chunk attention/KV on GPU** (batch `muse_qkprep`/`muse_attn`) + GPU-side
   norm/Q8_K quant/fused SiLU to remove CPU<->GPU round trips: attn stage is
   30 ms/chunk now; at long contexts (1k+) CPU attention dominates verify
   (`attention_par` per token), so this is the main long-context verify win.
5. **Default-on decision**: keep `INF_MUSE_GPU_VERIFY` opt-in. It is a clear
   gain on p2 (and larger acceptance batches), but flips a 0.0018-margin
   short-prompt near-tie relative to CPU verify (toward base greedy). Needs a
   broader parity sweep (more prompts + long ctx) and a documented numerics
   policy before defaulting on; short-prompt DFlash remains a net loss
   regardless (spec overhead dominates).
6. Long-context verify, prompt-lookup k4/k8 under load, and 64-gen DFlash runs
   not yet A/B'd; measured windows had ±5-10% noise (prompt timings vary most).

## Files

- `shaders/muse_gemm_iq3_soa.comp` (new)
- `crates/inferdna2-engine/src/muse_gpu.rs` (+508/-1 incl. 1 ignored test)
- `crates/inferdna2-engine/src/muse_cpu.rs` (+422/-2 incl. 1 ignored test)
- evidence: `tools/ref/scan_work/muse_gpu/` logs; this report.
- Not committed (repo policy); no docs edited.
