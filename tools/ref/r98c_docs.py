# Round 98 docs: batched KV upload, parallel host attention/SiLU, metric fix, GPU bandwidth finding

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    open(p, 'w', encoding='utf-8', newline='').write(out)

def muse(s):
    s = s.replace('# Muse-Glimmer-1.5-30B layer offload (rounds 95-97)', '# Muse-Glimmer-1.5-30B layer offload (rounds 95-98)', 1)
    a = s.index('Status: **implemented (round 95)')
    b = s.index('## Why')
    s = s[:a] + '''Status: **implemented (round 95), tuned (round 96), GPU attention/KV (round 97),
host path & metric tuning (round 98)**.
The Muse text decoder runs the first `ngl` decoder layers' projections, FFN and
(when VRAM allows) the 924 MiB Q5_K LM head on Vulkan; round 97 also runs
qk-norm/RoPE, causal GQA/SWA attention and the KV cache for those layers in
VRAM when the context reaches `INF_MUSE_GPU_ATTN_MIN` (default 64). Below that
threshold (short prompts) the host attention path keeps the round-96 numerics
for id parity. Host norms, snapshots/prefix reuse and CPU prefill/verify remain
host-side. Round 98 batches the VRAM KV sync into one staged transfer, splits
host attention heads and CPU-layer SiLU across the thread pool, and fixes the
decode per-step metric. Details in the round-96..98 sections below.

''' + s[b:]
    add = '''## Round 98: batched KV upload, parallel host attention/SiLU, per-step metric, GPU ceiling probe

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
on the round-98 binary (`S:\\qwen4\\qwen4-35b-iq3\\`): ids
`[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
16.121712, prompt 221.7 ms / 60.0 ms/step (420.1 ms for 7 steps).

'''
    anchor = '## What is not done / next steps'
    s = s.replace(anchor, add + anchor, 1)
    ostart = s.index('## What is not done / next steps')
    s = s[:ostart] + '''## What is not done / next steps

1. **GPU prompt / spec verify / MTP**: prefill and DFlash verify run on CPU
   (batched layer-major GEMMs); batched GPU forward (IQ3_XXS/Q4_K/Q5_K GEMMs +
   GPU attention/KV, taps) would make DFlash clearly faster than CPU-only (now
   ~equal: 2009 vs 2017 ms, both 14/14) and is the stepping stone to GPU prompt
   batching/MTP. The Qwen4 work (M6 rounds 82-94) is a working template for
   batched GPU prefill on this card.
2. **GPU attention at long context**: `muse_attn` runs one wave per query head
   and scans `start..=pos` online (31 heads = 31 waves per layer); at ctx 2k+
   split the heads/K across more workgroups and/or a two-pass LDS softmax
   (`r99_research_llm_asm.md`: `attn_decode_split_*` pattern; target
   `n_heads x n_splits >= ~112` workgroups). Also needed before dropping the
   64-token host-attention threshold (`INF_MUSE_GPU_ATTN=0` is host-only).
3. **KV sync after long-context spec / snapshots**: batched upload is ~20-24 ms
   at 1k tokens (~60 MB staged over PCIe); verify/snapshot/restore pays it once
   per batch. A device-side copy/rollback (or GPU verify) would remove it.
4. **GPU kernel layout** (only if the memory ceiling moves): this 6600M reads
   at ~105-112 GB/s across IQ3_XXS/Q4_K/Q5_K/Q5_K-head kernels (desktop 6600
   in `llm.asm` reaches 197-218). When/if the GPU power/memory clock state
   allows, apply zero-size IQ3_XXS SoA repack (Q K/4, AUX K/8, D K/128), 4
   rows/wave in 256-thread WGs (tables loaded once per 32 rows), factored
   `d*sc*sum(qx) - dmin*m*sum(x)` for Q5_K/Q4_K, fused gate+up+SwiGLU, and a
   4-row/wave Q5_K head (~111 -> target 180-200 GB/s, head 8.3 -> ~5 ms).
   `VK_KHR_shader_integer_dot_product` is enabled on this device (no
   `v_dot` kernels in our tree yet; `llm.asm` does not use it either).
5. **CPU layers** (21 at default 31; ~160 ms of the 239-242 ms short step):
   memory-bound at ~25-27 GB/s; CPU-only 409 ms vs llama CPU-only 380 ms in the
   same window. Dispatch overhead is ~28 us x 168 calls (hybrid) or 416 calls
   (CPU-only) = 4.7 / 11.6 ms; a spin-barrier pool or fewer/larger dispatches
   could recover most of that. Pair fusion gives no kernel gain (measured);
   CPU attention now parallel at long ctx. `INF_MUSE_THREADS` default 16: at
   short ctx 16 > 12 > 8 (e.g. CPU-only 389 vs 447/575 ms in the quiet scan).
6. **Qwen4 / other engines**: unchanged this round; research reports
   `r99_research_aidevgen.md` (aidevgen-engine is a llama.cpp fork: Vulkan is
   stock, no RDNA2 benchmarks, no stock GSQ-RCO IQ3_XXS release; DLD top-5/6
   expert reduction, FR-Spec 65k draft vocab and BF16 ngram table are the
   ideas worth testing on Qwen4) and `r99_research_prior_art.md` (Rust/Vulkan
   engines, KV-quant and 8 GB placement techniques).
'''
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    s = s.replace('Status: **round 97 done:', 'Status: **round 98 done: batched KV sync + parallel host attention/SiLU + fixed per-step metric + GPU ceiling probe.** `MuseGpu::upload_kv_all` stages all offloaded layers active K/V in one HOST_CACHED buffer and one transfer submit with batched copy regions (SWA ring active tokens in destination-slot order; full prefix); first 1k-token decode step 280 ms vs 256-260 steady (sync ~20-24 ms, was ~130 ms), 220-token sync ~12-19 ms (was ~50 ms). Host attention heads split across the pool (`attention_par`, bit-identical, `INF_MUSE_ATTN_PAR=0`; 1k `attn` 31-35 -> 19-20 ms) and CPU-layer SiLU*up parallel (`INF_MUSE_SILU_PAR=0`); `decode_steps` fix: decode_ms divided by N-1 for non-spec runs (old N undercounted per-step by N/(N-1); round-97 numbers restated: short16 272-280, 24-gen 265, p2 268, DFlash 2563, long 970 316.4 vs CPU 437.9, ratio unchanged). Quiet-window results (fixed metric): short 16-gen 238.5 ms/step default vs CPU 409.1 (1.71x), 24-gen 241.0, p2 238.8; DFlash 14/14 2009 ms ≈ CPU-only 2017 ms; prompt-lookup 14/14 2929 ms; bench 239-242 vs CPU 411.5 ms/step (1.72x); ~220 tokens 227-250 vs CPU 412-414 (1.72x); ~970 tokens prompt 55.02 vs 55.33 s, steps 280/256/260 vs CPU 423/428/426 (1.60x), ids match; llama quiet ref 633.7 long / 200-216 short. Negative results: GPU unpackUnorm/Snorm+sign table slower (0.565 vs 0.476 ms), db hoist no gain (0.497), CPU gather 18-23 vs 22-27 GB/s, 2-row pair no gain (3.77 vs 3.77 ms) - all removed. Bandwidth probe: IQ3_XXS 104-107, Q4_K 109, Q5_K 102-111, Q5_K head 111-112 GB/s, sustained 1000 iters -> ~105-112 GB/s effective DRAM ceiling on this 6600M (desktop 6600 in llm.asm: 197-218); IQ3 kernel memory-bound here, layout rewrites deferred. Qwen4 re-verified (ids/logits, 221.7 ms prompt / 60.0 ms step). Workspace green: engine 45 + 9 ignored. **round 97 done:', 1)
    old = '- Round 97: GPU attention + VRAM KV for Muse offloaded layers'
    assert old in s
    s = s.replace(old, '''- Round 98: batched Muse KV sync, parallel host attention/SiLU, metric fix, GPU bandwidth probe.
  - `muse_gpu.rs`: `upload_kv_all` replaces per-layer `upload_kv` (31x2 `upload_bytes` = 62 staging allocs/submits): one HOST_CACHED staging buffer (active K then V for all layers, filled via mapping) + one transfer submit with batched `cmd_copy_buffer`; SWA ring stages active tokens in token order and copies 1 range (`pos < cache_len`) or 2 wrapping slot ranges (`pos >= cache_len`); full layers contiguous prefix. `sync_gpu_kv` calls it once. First post-prefill step 1k 280.2 vs steady 255.9-260.0 ms (sync ~20-24 ms, was ~130); 220 tokens 249.9 vs 226.6-240.8 (~12-19 ms, was ~50).
  - `muse_cpu.rs`: `attention_heads` range refactor + `attention_par` (heads split over pool, `scores_par` = threads*max_ctx f32; falls back below 32*64*128 or `INF_MUSE_ATTN_PAR=0`; bit-identical, test `attention_par_matches_serial`); parallel CPU-layer SiLU*up (`INF_MUSE_SILU_PAR=0`); 1k `INF_MUSE_ATTN_PAR=0` attn 31.4-34.8 -> 19.3-20.3 ms. Cleanup: removed rejected gather/pair kernels; `microbench_iq3_row` ignored diagnostic kept (row/batch1/dispatch; dispatch 28.1 us at 16t, 15.7 us at 12t).
  - `main.rs`: `decode_steps(tokens, spec)` = N-1 non-spec else N; run/bench `decode_step avg`, `ms/tok`, `gen t/s`, JSON `decode_tps`/`ms_per_token` (adds `decode_steps`). Round-97 numbers restated: short16 272-280, 24-gen 265, p2 268, DFlash 2563, long 316.4 vs CPU 437.9, bench 241-258; llama 633.7/200-216 unchanged.
  - Quiet-window measurements: short 16-gen 238.5 ms/step (prompt 996 ms) vs CPU 409.1 (prompt 1182) = 1.71x; 24-gen 241.0; p2 238.8 (prompt 3166); prompt-lookup 14/14 2929 ms; DFlash k14 14/14 2009 ms vs CPU-only 2017 ms; bench 239-242 vs CPU 411.5 ms/step (1.72x), prefill 9.7 vs 9.0 tok/s; 220 tokens steps 249.9/226.6/240.8 vs CPU 412.4/414.3/411.8 (1.72x), prompt 12.17 vs 12.13 s; 970 tokens prompt 55.02 vs 55.33 s, steps 280.2/255.9/260.0 vs CPU 422.9/427.5/426.4 (1.60x), ids [200007,200022,140680,328]. `INF_MUSE_ATTN_PAR=0` 1k steps 294.0/258.4/273.0.
  - Negative/rejected: `unpackUnorm4x8`/`unpackSnorm4x8` + sign-nibble LDS table slower (gate/up 0.476 -> 0.565 ms, down 0.510 -> 0.534); db hoist 0.476 -> 0.497 / 0.510 -> 0.547; CPU `vpgatherdd` 18-23 GB/s vs 22-27; CPU 2-row pair 3.77 vs 3.77 ms; all reverted/removed.
  - GPU ceiling probe (`INF_MUSE_GPU_BENCH_N`): IQ3_XXS gate/up 104-107 GB/s, down 99-100, Q4_K 109, Q5_K 102-103, Q5_K head 111-112, unchanged at 1000 iters -> ~105-112 GB/s effective device read ceiling currently on this 6600M (~224 spec; desktop 6600 llm.asm 197-218). `llm.asm` report `r99_research_llm_asm.md`, aidevgen `r99_research_aidevgen.md`, prior art `r99_research_prior_art.md`.
  - Parity: short16/24-gen/p2/DFlash/lookup exact; 220/1k ids match CPU; Qwen4 re-verified (ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712, prompt 221.7 ms / 60.0 ms step). Workspace green: engine 45 + 9 ignored (new ignored `microbench_iq3_row`), gguf 7, model 1, serve 6, tokenizer 2. Details `tools/ref/round98_handoff.md`.
- Round 97: GPU attention + VRAM KV for Muse offloaded layers''', 1)
    old = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    assert old in s
    sec = '''
### 2.102 Round 98: Batched Muse KV sync, parallel host attention/SiLU, per-step metric fix, GPU ceiling probe

**What.** Follow-up to round 97 ([docs/MUSE_LAYER_OFFLOAD.md](MUSE_LAYER_OFFLOAD.md)).
- `MuseGpu::upload_kv_all` (replaces per-layer `upload_kv`): one HOST_CACHED
  staging buffer for all offloaded layers' active K then V tokens (filled
  through the mapping) and one transfer submit with batched `cmd_copy_buffer`
  regions. SWA layers stage active ring tokens in token order and copy them
  into destination ring slots (1 range when `pos < cache_len`, 2 wrapping
  ranges otherwise); full layers copy the contiguous prefix; the current
  token's slot is written by `muse_qkprep`. `sync_gpu_kv` calls it once.
- `attention_par` (with `attention_heads` range refactor): splits query heads
  over the Muse pool using per-worker `scores_par` scratch (`threads *
  max_ctx` f32); same AVX2/scalar per-head math and order -> bit-identical
  (`attention_par_matches_serial` test); serial below 32 heads x 64 tokens x
  128 dim or `INF_MUSE_ATTN_PAR=0`.
- `forward_one` CPU-layer SiLU*up parallel across pool (`INF_MUSE_SILU_PAR=0`
  disables); elementwise exact.
- `main.rs`: `decode_steps(tokens, spec)` = N-1 non-spec else N; fixes
  `decode_step avg`/bench `ms/tok`/`gen t/s`/JSON (`decode_steps` added).
  Round-97 values restated: short16 272-280, 24-gen 265, p2 268, DFlash 2563,
  long 970 hybrid 316.4 vs CPU 437.9 (ratio 1.38x unchanged), bench 241-258;
  llama 633.7/200-216 already per-pass.

**Results (quiet window, fixed metric, ctx 2048).** First 1k-token decode step
280.2 ms vs 255.9-260.0 steady (KV sync ~20-24 ms, was ~130 ms); 220-token
first step 249.9 vs 226.6-240.8 (~12-19 ms, was ~50 ms). Short 16-gen default
**238.5 ms/step** (prompt 996 ms) vs CPU 409.1 (1.71x); 24-gen 241.0; p2 238.8
(prompt 3166 ms); DFlash k14 14/14 **2009 ms** vs CPU-only 2017 ms; prompt
lookup 14/14 2929 ms; bench 239-242 vs CPU 411.5 ms/step (1.72x; prefill 9.7 vs
9.0 tok/s). ~220 tokens: steps 249.9/226.6/240.8 vs CPU 412.4/414.3/411.8
(1.72x), prompt 12.17 vs 12.13 s. ~970 tokens: prompt 55.02 vs 55.33 s, steps
280.2/255.9/260.0 (avg 265.9) vs CPU 422.9/427.5/426.4 (avg 426.1) = **1.60x**,
ids `[200007,200022,140680,328]`. `INF_MUSE_ATTN_PAR=0`: 1k `attn` 31.4-34.8
vs 19.3-20.3 ms, steps 294.0/258.4/273.0. llama reference (round-97 quiet
window): 633.7 ms/step long, 78.84 s prompt, 200-216 short.

**Rejected / probe.** GPU `unpackUnorm4x8`/`unpackSnorm4x8` + sign-nibble
table slower (gate/up 0.476 -> 0.565 ms); db hoist 0.497; CPU gather 18-23 vs
22-27 GB/s; CPU 2-row pair 3.77 vs 3.77 ms; all removed. Bandwidth probe
(`INF_MUSE_GPU_BENCH_N`, up to 1000 iters): IQ3_XXS 104-107, Q4_K 109, Q5_K
102-103, Q5_K head 111-112 GB/s -> **~105-112 GB/s effective read ceiling on
this 6600M**; desktop 6600 in `llm.asm` reaches 197-218 GB/s
(`r99_research_llm_asm.md`), so layout rewrites are deferred until the GPU
power/memory state allows. Reports: `r99_research_aidevgen.md`,
`r99_research_prior_art.md`.

**Verification.** Short16/24-gen/p2/prompt-lookup/DFlash ids exact; 220/1k ids
match CPU. Workspace green: engine **45 passed + 9 ignored**, gguf 7, model 1,
serve 6, tokenizer 2. Qwen4 re-verified: ids `[11751,13,561,6511,314,9338,369,
11751]`, logits 17.591295/16.203796/16.121712, prompt 221.7 ms / 60.0 ms step.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    return s.replace(old, sec, 1)

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = s.replace('rounds 1–68 done + rounds 70-97 Muse-Glimmer text decoder', 'rounds 1–68 done + rounds 70-98 Muse-Glimmer text decoder', 1)
    s = s.replace('**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-97, CPU backend + Vulkan layer offload + GPU attention/KV).**',
                  '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-98, CPU backend + Vulkan layer offload + GPU attention/KV).**', 1)
    i = s.index('- **Layer offload (rounds 95-97)**:')
    j = s.index('\n\n- `inferdna2-model`', i)
    new = '''- **Layer offload (rounds 95-98)**: `muse_gpu.rs` keeps the first `ngl` decoder
  layers' projections + FFN (and the 924 MiB Q5_K head when VRAM allows) in VRAM;
  round 97 also runs qk-norm/RoPE, causal GQA/SWA attention and the KV cache for
  those layers on the GPU when the context reaches `INF_MUSE_GPU_ATTN_MIN`
  (default 64); below that the host attention path keeps round-96 numerics for
  id parity. Default `--ngl 31` + GPU head (greedy fit; the head is reserved
  first for requests <= 32 layers); `--ngl 0` = CPU-only; `--ngl 40` = max
  layers (~36 + CPU head at ctx 4096 with VRAM KV, faster but near-ties can
  flip). Round 96 adds a 2-row IQ3_XXS GEMV with LDS tables (~106 GB/s),
  AVX2/FMA host attention and Q8_K-aligned GPU activations. Round 98 batches
  the VRAM KV sync into one staged transfer (`upload_kv_all`; first 1k-token
  step sync ~20-24 ms, was ~130 ms), parallelizes host attention heads
  (`attention_par`) and CPU-layer SiLU*up, and fixes the per-step metric
  (`decode_steps` = N-1 non-spec; old numbers undercounted by N/(N-1)).
  Quiet-window results (fixed metric, ctx 2048): short 16-gen **238.5
  ms/step** vs CPU 409.1 (1.71x); 24-gen 241.0; bench **239-242** vs CPU 411.5
  (1.72x); ~220 tokens 227-250 vs CPU 412-414 (1.72x); **~970 tokens: prompt
  55.02 vs 55.33 s, steps 256-280 vs CPU 423-428 (1.60x)**, ids
  `[200007,200022,140680,328]` match; DFlash k14 14/14 **2009 ms** (CPU-only
  2017 ms), prompt-lookup 14/14 2929 ms. llama b13171 quiet window: 200-216
  ms/step short, 633.7 long / 78.8 s prompt -> hybrid ~2.3-2.5x faster decode
  and 1.43x faster prefill at ~1k, ~12-20% slower on short prompts. Default 31
  ids exact short/p2/24-gen/DFlash/prompt-lookup; serve Italy/Rome. GPU
  bandwidth probe: ~105-112 GB/s effective read ceiling on this 6600M across
  IQ3_XXS/Q4_K/Q5_K/Q5_K-head kernels (desktop 6600 `llm.asm`: 197-218 GB/s);
  details `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.102.'''
    s = s[:i] + new + s[j:]
    s = s.replace('M6 sections 2.74-2.101', 'M6 sections 2.74-2.102', 1)
    old = 'Round 97 (Muse GPU attention + VRAM KV): `muse_qkprep`/`muse_attn` in one submit'
    assert old in s
    s = s.replace(old, '''Round 98 (Muse batched KV sync + parallel host path + metric fix): `upload_kv_all`
(one staging buffer + one transfer submit; SWA ring ranges; sync 1k ~20-24 ms vs
~130 ms, first step 280 vs 256 steady, 220-token ~12-19 ms), `attention_par`
(bit-identical head split; 1k attn 31-35 -> 19-20 ms), parallel CPU-layer SiLU,
`decode_steps` metric fix (round-97 numbers restated: short16 272-280, 24-gen
265, DFlash 2563, long 316.4 vs CPU 437.9; ratio unchanged). Quiet window:
short16 238.5 ms/step (CPU 409.1, 1.71x), 24-gen 241.0, p2 238.8, DFlash
2009 ms vs CPU-only 2017 ms, lookup 14/14; bench 239-242 vs CPU 411.5 ms/step;
220 tokens 227-250 vs CPU 412-414; 970 tokens prompt 55.02 vs 55.33 s, steps
256-280 vs CPU 423-428 (1.60x), ids match; llama quiet ref 633.7/200-216.
Negative: GPU unpack/sign-table (0.565 vs 0.476 ms), db hoist (0.497), CPU
gather/pair (no gain). GPU ceiling ~105-112 GB/s (llama/llm.asm desktop 6600
197-218). Research: `r99_research_llm_asm.md`, `r99_research_aidevgen.md`,
`r99_research_prior_art.md`. M6 §2.102, `round98_handoff.md`.

Round 97 (Muse GPU attention + VRAM KV): `muse_qkprep`/`muse_attn` in one submit''', 1)
    old = '- **Muse GPU attention + VRAM KV (round 97)**: `muse_qkprep`/`muse_attn` shaders'
    assert old in s
    s = s.replace(old, '''- **Muse batched KV sync + parallel host path (round 98)**: `upload_kv_all`
  (one HOST_CACHED staging buffer + one transfer submit; SWA ring ranges; 1k
  sync ~20-24 ms vs ~130, first step 280 vs 256 steady), `attention_par`
  (bit-identical head split, 1k attn 31-35 -> 19-20 ms), parallel CPU-layer
  SiLU, `decode_steps` metric fix (round-97 restated: short16 272-280, DFlash
  2563, long 316.4 vs CPU 437.9). Quiet window: short 238.5 vs CPU 409.1
  (1.71x); 970 tokens 256-280 vs CPU 423-428 (1.60x), prompt 55.02 vs 55.33 s;
  DFlash 2009 ms ≈ CPU-only 2017 ms; lookup 14/14; ids exact. Rejected GPU
  unpack/db-hoist and CPU gather/pair; GPU read ceiling ~105-112 GB/s.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.102 / `tools/ref/round98_handoff.md`.

- **Muse GPU attention + VRAM KV (round 97)**: `muse_qkprep`/`muse_attn` shaders''', 1)
    return s

rw('README.md', readme)

def stretch(s):
    s = s.replace('# Stretch objective status (rounds 1-97)', '# Stretch objective status (rounds 1-98)', 1)
    s = s.replace('M6_RESULTS 2.29-2.101', 'M6_RESULTS 2.29-2.102', 1)
    s = s.replace('## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV (rounds 70-97; CPU backend + Vulkan layer offload + GPU attention/KV)',
                  '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched KV sync/parallel host path (rounds 70-98; CPU backend + Vulkan layer offload + GPU attention/KV)', 1)
    old = '| Layer offload (rounds 95-97) |'
    assert old in s
    # replace the entire layer row (old row contains embedded pipes? avoid by line-boundary search)
    li = s.index(old)
    le = s.index('\n', li)
    row = '''| Layer offload (rounds 95-98) | **Done; GPU attention/KV + batched KV sync** | `muse_gpu.rs` + `--ngl` (default 31 + GPU head; head-first fit for <=32; `--ngl 40` ~36 + CPU head at ctx 4096; `0` = CPU-only): first `ngl` layers' projections/FFN (IQ3_XXS/Q4_K) + optional 924 MiB Q5_K head on Vulkan; round 97 `muse_qkprep`/`muse_attn` run qk-norm/RoPE/KV write + causal GQA/SWA online-softmax attention + sigmoid gate + `wo` in one submit, per-layer VRAM KV (SWA ring/full), host KV canonical, dual path (host attention < 64 tokens, GPU >= 64). Round 98: `upload_kv_all` (one staging buffer + one transfer submit, SWA ring slot ranges) cuts first 1k-token step sync from ~130 to ~20-24 ms (first step 280 vs 256 steady), 220-token sync ~12-19 ms (was ~50); `attention_par` splits host heads bit-identically over the pool (1k attn 31-35 -> 19-20 ms; `INF_MUSE_ATTN_PAR=0`); parallel CPU-layer SiLU; `decode_steps` metric fix (N-1 non-spec; round-97 values restated: short16 272-280, 24-gen 265, DFlash 2563, long 316.4 vs CPU 437.9). Quiet window (fixed metric): short16 238.5 ms/step vs CPU 409.1 (1.71x); 24-gen 241.0; p2 238.8; bench 239-242 vs CPU 411.5 (1.72x); 220 tokens 227-250 vs CPU 412-414 (1.72x); 970 tokens prompt 55.02 vs 55.33 s, steps 256-280 vs CPU 423-428 (1.60x), ids match; DFlash 14/14 2009 ms ≈ CPU-only 2017; lookup 14/14 2929 ms; short 16/24-gen/p2 exact. llama quiet ref: 200-216 short, 633.7 long / 78.8 s prompt -> ~2.3-2.5x faster decode, 1.43x prefill at ~1k. GPU probe: ~105-112 GB/s effective read ceiling on this 6600M (desktop 6600 llm.asm 197-218); unpack/db-hoist/gather/pair rejected. `docs/MUSE_LAYER_OFFLOAD.md`, M6 2.102. |'''
    s = s[:li] + row + s[le:]
    s = s.replace('engine **44 + 8 ignored** (new attention_avx2 test; `muse_gemv_bench` ignored)',
                  'engine **45 + 9 ignored** (new attention_par test + microbench row; `muse_gemv_bench` ignored)', 1)
    s = s.replace('`docs/MUSE_LAYER_OFFLOAD.md`, per-round handoffs `tools/ref/round*_handoff.md`',
                  '`docs/MUSE_LAYER_OFFLOAD.md`, research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_prior_art.md`, per-round handoffs `tools/ref/round98_handoff.md`, `round*_handoff.md`', 1)
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    s = s.rstrip() + '''

- **ADR-35 — Muse batched KV sync, parallel host attention/SiLU, fixed per-step
  metric (round 98).** Follow-up to ADR-34.
  - `MuseGpu::upload_kv_all` replaces per-layer `upload_kv` (31 layers x 2
    `upload_bytes` = 62 staging allocations/submits). One HOST_CACHED staging
    buffer holds all layers' active K then V tokens (filled through the
    mapping) and one transfer submit issues batched `cmd_copy_buffer` regions.
    SWA layers stage active ring tokens in token order (`t = start..pos`) and
    copy into destination ring slots: one range when `pos < cache_len`, two
    wrapping ranges otherwise; full layers copy the contiguous prefix. The
    current token's slot is written by `muse_qkprep`. First 1k-token step:
    280 ms vs 256-260 steady (sync ~20-24 ms, was ~130 ms); 220-token sync
    ~12-19 ms (was ~50 ms).
  - `attention_heads(q, kc, vc, out, scores, h0, h1, ...)` is the shared
    per-head-range kernel (AVX2 or scalar); `attention_par` splits the query
    heads over the pool with `scores_par` (`threads * max_ctx` f32) as
    per-worker score scratch. Identical per-head math/order -> bit-identical
    (`attention_par_matches_serial`); serial below ~32 heads x 64 tokens x 128
    dim or `INF_MUSE_ATTN_PAR=0`. At 1k hybrid the `attn` stage drops 31-35 ->
    19-20 ms.
  - `forward_one` CPU-layer SwiGLU `silu(g)*u` is parallel over the pool
    (`INF_MUSE_SILU_PAR=0` disables).
  - Metric: non-spec generation's `decode_ms` covers N-1 forward passes
    (token 1 is sampled from the prefill logits). `decode_steps(tokens, spec)`
    = `max(N-1,1)` (spec: N); run/bench `decode_step avg`, `ms/tok`, `gen t/s`
    and JSON `decode_tps`/`ms_per_token` use it (`decode_steps` added). Old
    numbers undercounted per-step by N/(N-1); round-97 restated: short16
    272-280, 24-gen 265, p2 268, DFlash 2563, long 970 hybrid 316.4 vs CPU
    437.9 (1.38x ratio unchanged), bench 241-258; llama `eval time/runs`
    633.7/200-216 already per-pass.
  - Rejected (removed): GPU `unpackUnorm4x8`/`unpackSnorm4x8` + sign-nibble
    LDS table (0.565 vs 0.476 ms), db hoist (0.497), CPU `vpgatherdd`
    (18-23 vs 22-27 GB/s), CPU 2-row pair (3.77 vs 3.77 ms).
  - GPU read ceiling probe: IQ3_XXS 104-107, Q4_K 109, Q5_K 102-103, Q5_K
    head 111-112 GB/s, unchanged at 1000 iters -> ~105-112 GB/s effective
    device read bandwidth on this 6600M (desktop RX 6600 per `llm.asm`:
    197-218 GB/s, 224 spec). This makes the IQ3_XXS GEMV memory-bound here;
    llm.asm layout ideas (IQ3_XXS SoA repack, 4 rows/wave 256-thread WG,
    factored Q5_K/Q4_K formula, fused gate+up+SwiGLU, split-head attention)
    are deferred until the GPU power/memory state allows. Reports:
    `tools/ref/r99_research_llm_asm.md`, `r99_research_aidevgen.md`,
    `r99_research_prior_art.md`.
'''
    return s

rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = s.replace('## 4b. Example: muse-glimmer (rounds 70-97, CPU backend + Vulkan layer offload + GPU attention/KV)',
                  '## 4b. Example: muse-glimmer (rounds 70-98, CPU backend + Vulkan layer offload + GPU attention/KV + batched KV sync)', 1)
    old = '  Details: `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.101 / `round97_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 98 Muse batched KV sync + parallel host path + metric fix: `upload_kv_all`
  (one HOST_CACHED staging buffer, one transfer submit, batched copies; SWA ring
  slot ranges; sync 1k ~20-24 ms vs ~130, first step 280 vs 256 steady; 220
  ~12-19 ms vs ~50); `attention_par` (bit-identical head split over pool,
  `scores_par` scratch; 1k attn 31-35 -> 19-20 ms; `INF_MUSE_ATTN_PAR=0`);
  parallel CPU-layer SiLU (`INF_MUSE_SILU_PAR=0`); `decode_steps` = N-1
  non-spec for run/bench metrics (round-97 restated: short16 272-280, 24-gen
  265, DFlash 2563, long 316.4 vs CPU 437.9; ratio unchanged). Quiet window:
  short16 238.5 vs CPU 409.1 (1.71x); 24-gen 241.0; p2 238.8; bench 239-242 vs
  CPU 411.5; 220 tokens 227-250 vs CPU 412-414 (1.72x); 970 tokens prompt 55.02
  vs 55.33 s, steps 256-280 vs CPU 423-428 (1.60x), ids match; DFlash 2009 ms
  ≈ CPU-only 2017. Rejected: GPU unpack/sign-table (0.565 vs 0.476 ms), db
  hoist (0.497), CPU gather (18-23 vs 22-27 GB/s), pair (3.77 vs 3.77 ms). GPU
  read ceiling ~105-112 GB/s (llm.asm desktop 6600 197-218). Details:
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.102 / `round98_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    s = s.rstrip() + '''

## Round 98: host-path/metric changes only; Qwen4 re-verified
- Round 98 changes `muse_cpu.rs` (parallel host attention/SiLU, batched KV sync
  in `muse_gpu.rs`), CLI metrics and tests; no shader changes, so Qwen4 is
  unaffected. Re-verified on the round-98 binary: ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
  16.121712, prompt 221.7 ms / 60.0 ms per step (420.1 ms for 7 decode passes;
  the CLI now divides non-spec decode_ms by N-1). The ignored oracle tests
  still hardcode the old model path.
'''
    return s

rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 98 (Muse batched KV sync + parallel host path + metric fix; M6 2.102).** `MuseGpu::upload_kv_all` (one HOST_CACHED staging buffer + one transfer submit, batched `cmd_copy_buffer`, SWA ring slot ranges, full prefix; replaces per-layer `upload_kv`), `sync_gpu_kv` single call; `attention_heads`/`attention_par` head split over pool with `scores_par` scratch (`INF_MUSE_ATTN_PAR=0`; bit-identical, new test), parallel CPU-layer SiLU (`INF_MUSE_SILU_PAR=0`), `decode_steps` metric = N-1 non-spec for run/bench/JSON (round-97 restated: short16 272-280, 24-gen 265, p2 268, DFlash 2563, long 316.4 vs CPU 437.9, ratios unchanged). Quiet-window: short16 238.5 vs CPU 409.1 (1.71x), 24-gen 241.0, p2 238.8; bench 239-242 vs CPU 411.5 (1.72x); 220 tokens 227-250 vs CPU 412-414 (1.72x); 970 tokens prompt 55.02 vs 55.33 s, steps 256-280 vs CPU 423-428 (1.60x), ids match; DFlash 2009 ms ≈ CPU-only 2017; lookup 14/14. Rejected: GPU unpack/sign-table (0.565 vs 0.476 ms), db hoist (0.497), CPU gather (18-23 vs 22-27 GB/s), pair (3.77 vs 3.77 ms). GPU read ceiling ~105-112 GB/s (llm.asm desktop 6600 197-218); research reports `r99_research_llm_asm.md`, `r99_research_aidevgen.md`, `r99_research_prior_art.md`. Qwen4 re-verified; workspace green (engine 45 + 9 ignored). `tools/ref/round98_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 98 (Muse batched KV sync + parallel host path + metric fix; M6 2.102).** `muse_gpu.rs` `upload_kv_all` (single staging/transfer submit, SWA ring ranges, batched copies); `muse_cpu.rs` `attention_heads`/`attention_par` + `scores_par` + parallel SiLU + `microbench_iq3_row` diagnostic/test cleanup; `main.rs` `decode_steps` fix; `capabilities.rs`/help; docs/MUSE_LAYER_OFFLOAD.md round-98 section; research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_prior_art.md`; round98_handoff.md. Quiet window: short16 238.5 vs CPU 409.1; 970 tokens 256-280 vs CPU 423-428 (1.60x), prompt 55.0 vs 55.3 s; DFlash 2009 vs CPU-only 2017.
'''),
    ('docs/m6_validation.txt', '''

Round 98 (Muse batched KV sync + parallel host attention/SiLU + metric fix; M6 2.102)
- muse_gpu.rs upload_kv_all: one HOST_CACHED staging buffer (active K then V for
  all ngl layers, filled via mapping) + one transfer submit with batched
  cmd_copy_buffer; SWA ring active tokens t=start..pos staged in token order and
  copied to dest slots (1 range pos<cache_len, 2 wrapping ranges otherwise); full
  layers contiguous prefix; slot pos%cache_len written by qkprep; replaces
  per-layer upload_kv (62 staging allocs/submits). sync_gpu_kv calls once.
- muse_cpu.rs: attention_heads range refactor; attention_par splits heads over
  pool with scores_par (threads*max_ctx f32), threshold 32*64*128, env
  INF_MUSE_ATTN_PAR=0; bit-identical (attention_par_matches_serial test: 4 cases
  incl. SWA 64/128 and low-pos fallback). Parallel CPU-layer SiLU*up
  (INF_MUSE_SILU_PAR=0), elementwise exact. Removed rejected gather/pair row
  kernels; kept ignored microbench_iq3_row (row/batch1/dispatch; dispatch 28.1us
  at 16t, 15.7us at 12t).
- main.rs decode_steps(tokens,spec)=N-1 non-spec else N; run/bench decode_step
  avg, ms/tok, gen t/s, JSON decode_tps/ms_per_token (+decode_steps). Round-97
  restated: short16 247-255 -> 272-280; 24-gen 254 -> 265; p2 251 -> 268; DFlash
  2403 -> 2563; long 237.3 -> 316.4 vs CPU 328.4 -> 437.9 (1.38x unchanged);
  bench 233-250 -> 241-258. llama eval/runs 633.7/200-216 already per-pass.
- Quiet window (2026-12-23 ~10:50-11:10, fixed metric, ctx 2048):
  short16 default 3578.1ms/15 = 238.5 ms/step (4.2 steps/s), prompt 995.9ms;
  CPU 6136.6/15 = 409.1, prompt 1181.9 -> 1.71x. 24-gen 5543.6/23 = 241.0.
  p2 3581.3/15 = 238.8, prompt 3165.6. lookup 14/14 2929.3ms. DFlash k14 14/14
  2009.1ms = 8.0 tok/s; CPU-only DFlash 14/14 2017.3ms -> equal.
  bench: default 31+GPU head 239.0/242.3/239.7/240.6 ms/step (4.13-4.18
  steps/s), CPU 2.43 steps/s = 411.5 ms/step -> 1.72x; prefill 9.7 vs 9.0 t/s.
  220 tok (p2 x4): prompt 12169.1 / 12131.3 ms; hybrid steps 249.9/226.6/240.8
  (avg 239.6), CPU 412.4/414.3/411.8 (avg 413.3) -> 1.72x; ids
  [200007,200022,140680,328].
  970 tok (p2 x18): prompt 55019.6 hybrid / 55327.1 CPU ms; hybrid steps
  280.2/255.9/260.0 (avg 265.9; first includes KV sync ~20-24ms), CPU
  422.9/427.5/426.4 (avg 426.1) -> 1.60x; ids match. INF_MUSE_ATTN_PAR=0: attn
  31.4-34.8 vs 19.3-20.3 ms, steps 294.0/258.4/273.0.
  llama b13171 quiet ref (round97): 633.7 ms/step long, 78.84s prompt, 200-216
  short; current-window llama hybrid anomalous (~805ms) not used.
- Negative/probe: GPU unpackUnorm/Snorm+snib 0.565/0.534 vs 0.476/0.510ms; db
  hoist 0.497/0.547; CPU vpgatherdd 18-23 vs 22-27 GB/s; CPU pair 3.77 vs
  3.77ms; all removed/reverted. Bench N override INF_MUSE_GPU_BENCH_N: IQ3_XXS
  gate/up 104-107 GB/s, down 99-100, Q4_K 109, Q5_K 102-103, Q5_K head 111-112,
  sustained 1000 iters unchanged -> ~105-112 GB/s effective read ceiling on this
  6600M; desktop 6600 in llm.asm 197-218 GB/s. Reports r99_research_llm_asm.md,
  r99_research_aidevgen.md, r99_research_prior_art.md.
- Parity: short16/24-gen/p2/DFlash/lookup ids exact; 220/970 ids match CPU.
  Qwen4: ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/
  16.121712, prompt 221.7ms / 60.0ms step (420.1ms/7 passes).
- Tests: cargo test --release --workspace green: engine 45 + 9 ignored (new
  attention_par_matches_serial; new ignored microbench_iq3_row), gguf 7, model
  1, serve 6, tokenizer 2. No leftover processes.
- Docs: docs/MUSE_LAYER_OFFLOAD.md rounds 95-98, M6 2.102, README/STRETCH/
  ARCHITECTURE ADR-35/ENGINE_FLOW/QWEN4_ORACLE/REQUIREMENTS/IMPLEMENTATION_PLAN/
  capabilities, round98_handoff.md.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

print('r98 docs updated')
