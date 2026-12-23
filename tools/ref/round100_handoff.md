# Round 100 handoff — research-derived IQ3_XXS SoA + 256-thread WG kernels (`llm.asm`)

Follow-up to round 99 (`round99_handoff.md`, commit `d855a48`). The user asked
whether the research reports had been used to speed things up; this round
implements the first concrete item, and it is bit-identical.

## 1. Research -> code

From `tools/ref/r99_research_llm_asm.md` (desktop RX 6600 at 197-218 GB/s):
zero-size IQ3_XXS SoA repack (same 98 B per 256-value block, q3/aux
dword-aligned), rows per wave inside 256-thread workgroups with LDS tables
loaded once per WG; Q4_K/Q5_K factored terminals. Applied to Muse GPU layers:

- **`repack_iq3xxs_soa`** (`muse_gpu.rs`, called from `load_layer`): each
  IQ3_XXS row -> `[d: 2*nb][qs: 64*nb][gas: 32*nb]` in place, same bytes.
  Muse `nb` = 26 (in 6656), 78 (in 19968), 16 (in 4096) are all even, so
  qs/gas/aux are 4-aligned. Q4_K `wk`/`wv` stay raw; odd-`nb` IQ3_XXS errors
  instead of mis-reading.
- **`shaders/gemv_iq3_soa.comp`** (new): 256-thread WG = 8 wave32 subgroups,
  2 rows/wave sharing the 8-vec4 x slice (16 rows/WG), LDS sgrid/sks loaded
  once/WG; per 32-weight group the 8 q3 index bytes are two u32 loads and aux
  is one u32 load (was 12 byte-word loads). Crucially each 32-weight group
  accumulates a local pair `p0/p1` with the same expression order, then adds
  to the row totals, matching `gemv_iq`'s pair helper's summation grouping ->
  **bit-identical** (without that grouping it differed by ~1 ulp on half the
  rows and flipped short token 5).
- **`shaders/gemv_iq.comp`**: generic IQ kernel also moved to 256-thread WGs
  (8 waves; pair path 16 rows/WG, single-row/small path 8 rows/WG; LDS tables
  once/WG); `dispatch_gemv` grid rules updated (`div_ceil(16)` pair,
  `div_ceil(8)` single, gx<=2048, gy=ceil(total/gx)). Qwen4/qwen35moe share it.
- **`dispatch_muse_gemv`** in `muse_gpu.rs` routes IQ3_XXS through
  `gemv_iq3_soa` and everything else through generic `dispatch_gemv`;
  `FwdKernels.gemv_iq3_soa` added.
- **`muse_gemv_bench`**: `INF_MUSE_GPU_BENCH_SOA=1` repacks the IQ3_XXS bench
  rows and times the SoA kernel (use on the RX 6600 XT).
- New ignored test **`muse_iq3_soa_matches_generic`**: exact=true, max_diff=0
  for in_dim 6656 (rows 128), 19968 (128), 4096 (64), 1024 (128).

## 2. Results (same quiet window, current RX 6600M)

Microbench (`muse_gemv_bench`, `INF_MUSE_GPU_BENCH_N=200`, generic -> `SOA=1`):

| shape | generic | SoA | gain |
|---|---|---|---|
| IQ3_XXS gate/up 19968x6656 | 0.467 ms, 109.0 GB/s | **0.407 ms, 124.9 GB/s** | +14.6% |
| IQ3_XXS down 6656x19968 | 0.509 ms, 100.0 GB/s | **0.404 ms, 126.0 GB/s** | +26.0% |
| IQ3_XXS wq 4096x6656 | 0.161 ms, 64.7 GB/s | **0.146 ms, 71.6 GB/s** | +10.6% |
| Q4_K gate/up 19968x6656 | 0.680 ms, 109.9 GB/s | unchanged | - |
| Q5_K gate/up 19968x6656 | 0.891 ms, 102.5 GB/s | unchanged | - |
| Q5_K head 202048x6656 | 8.446 ms, 109.5 GB/s | unchanged | - |

`m0` device-local copy reference: 125.77 GB/s (read+write) -> the previous
105-112 "ceiling" was kernel load/shift pressure; IQ3_XXS read now sits at the
copy ceiling of this 6600M.

End-to-end (`r98b_verify.py all`, default 31+GPU head; prior in parens):
- short16 **225.7 ms/step** (238.5-241.4), CPU 410.6 -> **1.82x**; ids exact.
- 24-gen **222.8** (236.9-241.0); p2 16-gen **231.2** (238.8-240.6); ids exact.
- p2 prompt-lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms (prior best 2009).
- 220-token p2 x4: prompt 12.04 s; steps 224.8 / 231.4 / 236.6 (231.3 avg vs
  ~412 CPU; was 227-250).
- Short stage profile: qkv 30-34, attn 16-19, **ffn 155-180** (was 170-193),
  head 11. The gain is almost entirely GPU FFN (-13 ms of ~240 ms).
- Qwen4 after generic IQ 256-WG: ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
  16.121712 **exact**; prompt 227.7 ms, decode 399.8 ms/8 gen = **57.1 ms/step**
  (prior 60.0).
- Workspace green: engine **45 passed + 10 ignored**, gguf 7, model 1, serve 6,
  tokenizer 2.

## 3. Still to harvest from the research

- **Q5_K head**: 8.45 ms @109.5 GB/s (llm.asm: 4 rows/wave + factored
  `d*sc*sum(qx) - dmin*m*sum(x)`; target ~126 current, ~200 on XT, head
  8.45 -> ~7.3 / ~4.3 ms). Biggest remaining GPU decode item after IQ3_XXS.
- **Q4_K**: 109.9 GB/s (256-WG/factored; affects Qwen4 dense/expert Q4_K).
- **GPU attention split** for ctx 2k+ (+12 ms at 2160; `attn_decode_split_*`
  pattern, target >=112 WGs).
- **GPU batched prefill / DFlash verify / MTP** (biggest remaining overall:
  CPU prefill is 15.8-18 tok/s; DFlash verify ~equal to CPU; Qwen4 template in
  M6 rounds 82-94; llm.asm 4-token GEMV / IPA notes; ds4 MTP predictor
  cache-only prefill + in-kernel state snapshots).
- **Fused gate+up+SwiGLU** (fewer submits/readbacks); **CPU spin-barrier pool**
  (~4.7 ms hybrid / ~11.6 ms CPU-only dispatch overhead; CPU 21 layers are
  ~160 ms, CPU-only 409 vs llama CPU 380).
- **Qwen4**: DLD top-5/6 expert reduction (aidevgen; ~7-10% MoE), FR-Spec 65k
  draft vocab, BF16 ngram table, MTP (ds4).
- **RX 6600 XT swap**: SoA removed load/shift pressure and already hits the
  copy ceiling here; on the XT it should be bandwidth-bound (target 200+ GB/s).
  Rerun `INF_MUSE_GPU_BENCH_SOA=1` bench, `r98b_verify.py all`, `r98b_long.py`,
  and a ring run; if IQ3_XXS is below 180-200 GB/s, try 4 rows/wave and fused
  gate+up+SwiGLU. No software changes are required for the swap.
