# Round 96 docs update: Muse hybrid tuning (2-row IQ, greedy fit, AVX2 attention, Q8_K-aligned GPU inputs)

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    open(p, 'w', encoding='utf-8', newline='').write(out)

# ---------------- MUSE_LAYER_OFFLOAD ----------------
def muse(s):
    s = s.replace('# Muse-Glimmer-1.5-30B layer offload (round 95)', '# Muse-Glimmer-1.5-30B layer offload (rounds 95-96)', 1)
    why = s.index('## Why')
    s = '''# Muse-Glimmer-1.5-30B layer offload (rounds 95-96)

Status: **implemented (round 95), tuned (round 96)**. The Muse text decoder runs
the first `ngl` decoder layers' projections, FFN and (when VRAM allows) the
924 MiB Q5_K LM head on Vulkan; the remaining layers stay on the AVX2 CPU
backend. Attention, qk-norm, RoPE, the f32 KV cache and snapshots stay on the
host path, so prefix reuse, vision and DFlash2/prompt-lookup keep working.
Round 96 adds a 2-row IQ3_XXS GEMV (LDS tables), greedy VRAM fitting, AVX2/FMA
attention and Q8_K-aligned GPU activations; default `--ngl 31` matches CPU
greedy ids on the short/p2/24-gen checks. See the round-96 section below.

''' + s[why:]
    dstart = s.index('- `MuseCpu::new_with_ngl(g, ctx, ngl)`')
    dend = s.index('- **Weights**:', dstart)
    s = s[:dstart] + '''- `MuseCpu::new_with_ngl(g, ctx, ngl)` opens a `MuseGpu` for a prefix of layers.
  `--ngl N` selects the requested split; `--ngl 0` is CPU-only. The default is
  **31 layers + GPU head when it fits** (chosen for id parity: it matches CPU
  greedy ids on the short and 24-token checks); `--ngl 40` requests the maximum
  layers that fit (~37 + CPU head on an empty 8 GiB card; faster, but f32-vs-Q8_K
  near-ties can flip). `INF_MUSE_NGL` and `INF_MUSE_GPU_HEAD=0` also work.
''' + s[dend:]
    istart = s.index('- **IQ3_XXS kernel**:')
    iend = s.index('- **Fallback**:', istart)
    s = s[:istart] + '''- **IQ3_XXS kernel**: `shaders/gemv_iq.comp` caches the IQ3_XXS ksigns (128 B) and
  grid (1 KiB) tables in shared memory per workgroup, and for `in_dim > 512`
  computes **two output rows per wave** with the 32-value x slice loaded once
  (`iq3xxs_pair`). 4-row was tried and was slower (register pressure).
  Microbench (`muse_gemv_bench`, ignored test in `muse_gpu.rs`): FFN gate/up
  19968x6656 0.72 -> **0.48 ms** (71 -> 106 GB/s), down 6656x19968 0.86 ->
  **0.51 ms** (59 -> 101 GB/s), wq 4096x6656 0.31 -> **0.14 ms** (33 -> 74 GB/s);
  the Q5_K head is unchanged at 8.3 ms / 111 GB/s.
''' + s[iend:]
    fstart = s.index('- **Fallback**:')
    fend = s.index('## Usage', fstart)
    s = s[:fstart] + '''- **Greedy VRAM fit**: `MuseGpu::open` allocates layers `0..ngl` one by one until a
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

''' + s[fend:]
    anchor = '## What is not done / next steps'
    add = '''## Round 96 measurements (RX 6600M, same window, VRAM ~7.3 GiB free)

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

'''
    s = s.replace(anchor, add + anchor, 1)
    ostart = s.index('4. **Faster IQ3_XXS kernel**')
    s = s[:ostart] + '''4. **Faster IQ3_XXS kernel**: 2-row + LDS gets ~101-106 GB/s; llama's
   16-thread/256-block layout is still ~1.5x faster per byte. Also consider
   fusing q/k/v/gate (or gate+up) into fewer launches.
5. **Faster CPU layers**: 21 CPU layers at default 31 cost ~200 ms/token; our
   AVX2 IQ3_XXS/Q8_K decode path is ~19 GB/s vs llama CPU ~25 GB/s. Row
   blocking / thread-pool tuning of `iq3xxs_dot_q8k`/`gemm_iq3xxs` is the direct
   lever to cut the CPU share without more VRAM (greedy fit already adapts to
   free VRAM).
'''
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

# ---------------- M6_RESULTS ----------------
def m6(s):
    old = 'Status: **round 95 done:'
    assert old in s
    s = s.replace(old,
        'Status: **round 96 done: Muse hybrid tuning — 2-row IQ3_XXS GEMV with LDS tables '
        '(FFN 0.72 -> 0.48 ms, ~106 GB/s), greedy VRAM fit (default `--ngl 31` + GPU head; '
        '`--ngl 40` ~37 + CPU head), AVX2/FMA attention (ctx ~220: CPU attention 57 -> 37 ms, '
        'CPU decode 490 -> 440 ms, hybrid 300 -> 238 ms), Q8_K-aligned GPU activations. '
        'Bench with ~7.3 GiB VRAM free: CPU 414-424 ms/tok vs default 234-237 (1.78x) and '
        '`--ngl 40` 230-239 (1.80x); under ~4 GiB free greedy picked 19 layers + CPU head '
        '(362-405 vs 489-519 ms/tok = 1.32x). Default 31 matches CPU greedy ids on short '
        '16-gen, p2 16-gen and the 24-gen run; `--ngl 40` flips near-ties; CPU-only is the '
        'strict parity reference. Long ctx ~220 tokens: CPU 438-455 vs hybrid 250-270 ms/step. '
        'Qwen4 re-verified (2-row IQ shader; model moved to S:\\qwen4\\qwen4-35b-iq3\\); '
        'workspace green (engine 44 + 8 ignored). **round 95 done:', 1)
    old = '- Round 95: Muse-Glimmer layer offload (Vulkan projections/FFN/head + AVX2 rest).'
    assert old in s
    s = s.replace(old,
        '''- Round 96: Muse hybrid tuning — 2-row IQ3_XXS, greedy VRAM fit, AVX2 attention, Q8_K-aligned GPU inputs.
  - `gemv_iq.comp`: IQ3_XXS large in_dim (`> 512`) processes 2 rows/wave with the
    x slice loaded once (`iq3xxs_pair`, `subgroupAdd` per row); 4-row was slower
    (register pressure). Bench: gate/up 0.72 -> 0.48 ms (71 -> 106 GB/s), down
    0.86 -> 0.51 ms (59 -> 101 GB/s), wq 0.31 -> 0.14 ms; Q5_K head 8.3 ms.
  - `MuseGpu::open` greedy fit: allocate layers until a layer allocation fails,
    then head only if it still fits; single pass, no repeated rejected uploads.
    Session default back to 31 (31+GPU head when it fits) for id parity; `--ngl 40`
    requests max layers (37 + CPU head on an empty 8 GiB card).
  - `muse_cpu.rs` AVX2/FMA attention (`attention_avx2`, unit test vs scalar
    <2e-5): ctx ~220 CPU attention 57 -> 37 ms, CPU decode 490 -> 440, hybrid
    38 layers 300 -> 238; prompt prefill 14.2-16.6 -> 13.3 s. rmsnorm AVX2 was
    tried and reverted (shifted 24-gen token 20 near-tie, no speed gain).
  - `q8k_dequant`/`gpu_input`: feed GPU GEMVs the same Q8_K-quantized-then-
    dequantized activations the CPU kernels use; `INF_MUSE_Q8K=0` = raw f32.
    Default 31 matches CPU ids on short 16, p2 16, 24-gen, DFlash 14/14,
    prompt-lookup 15/15, serve "Italy is Rome". `--ngl 40` (37) flips short token
    6 (France vs Italy) and 24-gen token 18; `r97_scan.py` records the split
    matrix. Strict parity reference = `--ngl 0`.
  - Measurements: bench (7.3 GiB free) CPU 414-424 vs default 234-237 ms/tok
    (1.78x), `--ngl 40` 230-239 (1.80x); under ~4 GiB free default -> 19 layers
    + CPU head 362-405 vs CPU 489-519 (1.32x). Runs: default short 16-gen
    251.5 ms/step, 24-gen 259.8-275.4, p2 249.9; `--ngl 40` 230-233; long ctx
    (~220 tok) CPU 438-455 vs default 250-270 / 38 layers 234-242. llama
    b13171 `-ngl 31`: 200-216 ms/step in its quiet window (noisy later).
  - Qwen4: 2-row IQ3_XXS shader re-verified via `run` on moved model path
    (`S:\\qwen4\\qwen4-35b-iq3\\`): ids + logits unchanged (17.591295/16.203796/
    16.121712; cold prompt 234.5 ms, decode 53.3 ms). Workspace tests green
    (engine 44 + 8 ignored; gguf 7; model 1; serve 6; tokenizer 2).
    Details `tools/ref/round96_handoff.md`.
''', 1)
    old = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    assert old in s
    sec = '''
### 2.100 Round 96: Muse hybrid tuning — 2-row IQ3_XXS, greedy VRAM fit, AVX2 attention, Q8_K-aligned GPU inputs

**What.** Follow-up to round 95 ([docs/MUSE_LAYER_OFFLOAD.md](MUSE_LAYER_OFFLOAD.md)).
- `gemv_iq.comp`: for IQ3_XXS with `in_dim > 512`, two output rows per wave
  share one x load (`iq3xxs_pair`); 4-row was tried and was slower. Microbench:
  gate/up 0.72 -> 0.48 ms (71 -> 106 GB/s), down 0.86 -> 0.51 ms (59 -> 101
  GB/s), wq 0.31 -> 0.14 ms; Q5_K head unchanged (8.3 ms / 111 GB/s).
- `MuseGpu::open`: greedy VRAM fit (allocate layers until failure, then head
  only if it fits); one pass, no repeated rejected uploads. Session default =
  31 layers + GPU head when it fits; `--ngl 40` = max layers (37 + CPU head on
  an empty 8 GiB card); `--ngl 0` = CPU-only.
- `muse_cpu.rs`: AVX2/FMA attention (`attention_avx2`; unit test vs scalar
  <2e-5) for CPU decode/prefill and GPU-layer host attention; at ctx ~220 ms
  CPU attention stage 57 -> 37 ms, CPU decode 490 -> 440 ms, hybrid 38 layers
  300 -> 238 ms, long prompt prefill 14.2-16.6 -> 13.3 s. rmsnorm AVX2 was
  tried and reverted (24-gen token-20 near-tie flipped, no speed gain).
- Q8_K-aligned GPU activations (`q8k_dequant`/`gpu_input`; `INF_MUSE_Q8K=0` =
  raw f32): the GPU receives the same block-scaled int8 activation values the
  CPU IQ3_XXS/Q5_K kernels use.

**Results (RX 6600M, ~7.3 GiB free).** `bench`: CPU 414-424 ms/tok vs default
`--ngl 31` **234-237 ms/tok** (4.24 t/s, 1.78x) and `--ngl 40` 230-239 ms/tok
(1.80x); prompt unchanged (924-1271 ms for 6/14 tok). Under ~4 GiB free VRAM
(Chrome/Steam) greedy selected 19 layers + CPU head: 362-405 vs 489-519 ms/tok
(1.32x). Runs: default short 16-gen 251.5 ms/step, 24-gen 259.8-275.4, p2 base
249.9; `--ngl 40` 231-232 ms/step. Long ctx (~220 tokens, ctx 2048): CPU
438-455 ms/step vs default 250-270 / 38 layers 234-242; prompt ~13.3 s both.
Spec: prompt-lookup 15/15 (2544 ms); DFlash k14 p2 14/14, exact, 2504 ms
(verify CPU). Serve default: "Paris. The capital of Italy is Rome", 2919 ms
cold. llama b13171 Vulkan `-ngl 31`: 200-216 ms/step in its quiet window
(prompt 197-202 ms/tok); later windows were system/VRAM-noisy (347-374 ms/step)
so no clean same-window head-to-head. Our best hybrid (218-246 ms/step) is
within ~5-15% of llama's best window.

**Parity.** Default `--ngl 31` matches CPU greedy ids on short 16-gen (Italy/
Rome...), p2 16-gen, the 24-gen run, DFlash 14/14 and prompt-lookup 15/15.
`--ngl 40` (37 layers + CPU head) flips the short prompt's token 6 (France vs
Italy near-tie) and 24-gen token 18; `--ngl 30/32/36` flip 24-gen token 18;
`--ngl 27/34` flip short. Hybrid is f32 GEMV + host f32 attention vs CPU
integer Q8_K dots, so near-ties can flip depending on the split; `--ngl 0` is
the strict parity reference. `r97_scan.py` records the matrix.

**Verification.** Workspace green: engine **44 + 8 ignored** (new
`attention_avx2_matches_scalar`; `muse_gemv_bench` ignored), gguf 7, model 1,
serve 6, tokenizer 2. Qwen4 re-verified on the moved model path
(`S:\\qwen4\\qwen4-35b-iq3\\`): ids `[11751,13,561,6511,314,9338,369,11751]`,
logits 17.591295/16.203796/16.121712 (<=2e-6 drift), cold prompt 234.5 ms /
decode 53.3 ms. Artifacts + next levers: `tools/ref/round96_handoff.md`.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    return s.replace(old, sec, 1)

rw('docs/M6_RESULTS.md', m6)

# ---------------- README ----------------
def readme(s):
    s = s.replace('rounds 1–68 done + rounds 70-95 Muse-Glimmer text decoder', 'rounds 1–68 done + rounds 70-96 Muse-Glimmer text decoder', 1)
    s = s.replace('rounds 70-95 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity) + Vulkan layer offload', 'rounds 70-96 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity) + Vulkan layer offload', 1)
    s = s.replace('**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-95, CPU backend + Vulkan layer offload).**',
                  '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-96, CPU backend + Vulkan layer offload).**', 1)
    i = s.index('- **Layer offload (round 95)**:')
    j = s.index('\n\n- `inferdna2-model`', i)
    new = '''- **Layer offload (rounds 95-96)**: `muse_gpu.rs` keeps the first `ngl` decoder
  layers' projections + FFN (and the 924 MiB Q5_K head when VRAM allows) in VRAM;
  the host keeps attention/qk-norm/RoPE/KV/snapshots, and prompt prefill + spec
  verify stay CPU. Default `--ngl 31` + GPU head (greedy VRAM fit: fewer layers
  or CPU head when VRAM is short); `--ngl 0` = CPU-only; `--ngl 40` = max layers
  (~37 + CPU head on an empty card, faster but near-ties can flip). Round 96 adds
  a 2-row IQ3_XXS GEMV with LDS tables (~106 GB/s), AVX2/FMA host attention
  (ctx ~220: CPU attention 57 -> 37 ms; CPU decode 490 -> 440 ms; hybrid 300 ->
  238 ms), and Q8_K-aligned GPU activations. `bench` with ~7.3 GiB VRAM free:
  CPU 414-424 ms/tok vs default **234-237** (1.78x) and `--ngl 40` 230-239
  (1.80x); under ~4 GiB free greedy picks 19 layers + CPU head (362-405 vs
  489-519 ms/tok, 1.32x). Default 31 matches CPU greedy ids on short 16-gen,
  p2 16-gen and 24-gen; DFlash 14/14, prompt-lookup 15/15. llama b13171 Vulkan
  `-ngl 31` is 200-216 ms/step in its quiet window; our best 218-246 ms/step.
  Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.100.'''
    s = s[:i] + new + s[j:]
    s = s.replace('M6 sections 2.74-2.99', 'M6 sections 2.74-2.100', 1)
    old = 'M6 §2.99 / `tools/ref/round95_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''

- **Muse hybrid tuning (round 96)**: 2-row IQ3_XXS GEMV with LDS tables (~106
  GB/s on FFN matrices), greedy VRAM fit (default 31 + GPU head; `--ngl 40` max
  layers), AVX2/FMA attention (long ctx CPU attention 57 -> 37 ms, hybrid 300 ->
  238 ms), Q8_K-aligned GPU activations. Bench with VRAM free: CPU 414-424 vs
  default **234-237 ms/tok** (1.78x) and `--ngl 40` 230-239 (1.80x); under
  desktop VRAM pressure 19 layers + CPU head 362-405 vs 489-519 (1.32x). Default
  31 matches CPU ids on short 16/p2/24-gen; DFlash 14/14; `--ngl 40` flips
  near-ties (r97_scan.py). Long ctx ~220: CPU 438-455 vs hybrid 250-270 ms/step.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.100 / `tools/ref/round96_handoff.md`.''', 1)
    old = '`docs/MUSE_LAYER_OFFLOAD.md`, `tools/ref/round95_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''

Round 96 (Muse hybrid tuning): 2-row IQ3_XXS LDS GEMV; greedy VRAM fit (default
31+GPU head, `--ngl 40` max layers); AVX2 attention; Q8_K-aligned GPU
activations; bench 234-237 ms/tok vs 414-424 CPU when VRAM free (1.78x), 362-405
vs 489-519 under VRAM pressure (1.32x); default 31 ids exact on short/p2/24-gen;
`--ngl 40` flips near-ties; M6 §2.100, `round96_handoff.md`.''', 1)
    return s

rw('README.md', readme)

# ---------------- STRETCH_STATUS ----------------
def stretch(s):
    s = s.replace('# Stretch objective status (rounds 1-95)', '# Stretch objective status (rounds 1-96)', 1)
    s = s.replace('M6_RESULTS 2.29-2.99', 'M6_RESULTS 2.29-2.100', 1)
    s = s.replace('## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload (rounds 70-95; CPU backend + Vulkan layer offload)',
                  '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload (rounds 70-96; CPU backend + Vulkan layer offload)', 1)
    old = '| Layer offload (round 95) |'
    assert old in s
    s = s.replace(old, '| Layer offload (rounds 95-96) | **Done; tuned** | `muse_gpu.rs` + `--ngl` (default 31 + GPU head when VRAM fits; greedy fit; `--ngl 40` ~37 + CPU head; `0` = CPU-only): first `ngl` layers\' projections/FFN (IQ3_XXS/Q4_K) + optional 924 MiB Q5_K head on Vulkan; host AVX2/FMA attention/qk-norm/RoPE/KV/snapshots; prefill/spec verify CPU. Round 96: 2-row IQ3_XXS GEMV + LDS (~106 GB/s), AVX2 attention (ctx ~220: CPU 438-455 vs hybrid 250-270 ms/step), Q8_K-aligned GPU activations. Bench (7.3 GiB free) CPU 414-424 vs default 234-237 ms/tok (1.78x), `--ngl 40` 230-239; under ~4 GiB free 19 layers + CPU head 362-405 vs 489-519 (1.32x). Default 31 ids exact short/p2/24-gen, DFlash 14/14, prompt-lookup 15/15; `--ngl 40` flips near-ties; strict parity = `--ngl 0`. `docs/MUSE_LAYER_OFFLOAD.md`, M6 2.100. |', 1)
    s = s.replace('engine **43 + 7 ignored** (incl. capabilities resolver/flow, Muse, Qwen4 CPU/GPU oracles ignored)',
                  'engine **44 + 8 ignored** (new attention_avx2 test; `muse_gemv_bench` ignored)', 1)
    s = s.replace('Muse hybrid verified manually (ids/24-gen/p2/spec/serve) and Qwen4 GPU oracle re-run (`tools/ref/r96_workspace.txt`, `r96_qwen4_oracle.txt`).',
                  'Muse hybrid verified manually (ids/24-gen/p2/spec/serve); Qwen4 re-verified via `run --dump-logits` on the moved model path (`S:\\qwen4\\qwen4-35b-iq3\\`) — run logs `r97_workspace_final2.txt`, `r97_qwen4_run.*`, `r97_scan.py`; the hardcoded Qwen4 oracle test paths still point at the old location.', 1)
    return s

rw('docs/STRETCH_STATUS.md', stretch)

# ---------------- ARCHITECTURE ----------------
def arch(s):
    s = s.rstrip() + '''

- **ADR-33 — Muse hybrid tuning: 2-row IQ3_XXS, greedy VRAM fit, AVX2
  attention, Q8_K-aligned GPU activations (round 96).** Follow-up to ADR-32.
  - `gemv_iq.comp` runs two IQ3_XXS output rows per wave for `in_dim > 512`
    with one 32-value x load (`iq3xxs_pair`); 4-row was slower (register
    pressure). With LDS tables this reaches ~101-106 GB/s on Muse FFN matrices
    (was ~50-59 before round 95), and benefits Qwen4 IQ3_XXS paths (oracle
    re-verified).
  - `MuseGpu::open` fits greedily: allocate layers `0..ngl` until a layer
    allocation fails, then add the Q5_K head only if it fits; one pass, no
    repeated uploads. Session default is 31 layers + GPU head when VRAM allows
    (matches CPU greedy ids on the short/p2/24-gen checks); `--ngl 40` chooses
    the max layers that fit (37 + CPU head on an empty 8 GiB card; a bit faster
    in short runs, equal in the bench average, but flips near-ties); `--ngl 0`
    is CPU-only.
  - Host attention is AVX2/FMA (`attention_avx2`, unit test vs scalar <2e-5):
    at context ~220, CPU attention stage 57 -> 37 ms/token, CPU decode 490 ->
    440 ms/step, hybrid 38-layer 300 -> 238 ms/step; long prompt prefill
    ~14.2-16.6 -> ~13.3 s. rmsnorm AVX2 was tried and reverted (flipped the
    24-gen token-20 near-tie, no speed gain).
  - GPU activations are Q8_K-quantized-then-dequantized (`q8k_dequant`), the
    same activation quantization the CPU IQ kernels use; `INF_MUSE_Q8K=0` is
    the raw-f32 A/B. Hybrid is still f32 GEMV + host f32 attention vs CPU
    integer Q8_K dots, so near-ties can flip depending on the split; `--ngl 0`
    is the strict parity reference.
  - Results (RX 6600M, ~7.3 GiB VRAM free): bench CPU 414-424 ms/tok vs default
    234-237 (1.78x) and `--ngl 40` 230-239 (1.80x); under ~4 GiB free greedy
    selected 19 layers + CPU head (362-405 vs 489-519 = 1.32x). Long context
    (~220 tokens): CPU 438-455 vs default 250-270 / 38 layers 234-242 ms/step.
    llama b13171 Vulkan `-ngl 31`: 200-216 ms/step in its quiet window (noisy
    later), so our best 218-246 is within ~5-15%. Still open: GPU attention/KV,
    GPU spec verify/prompt pass, faster CPU IQ decode.
'''
    return s

rw('docs/ARCHITECTURE.md', arch)

# ---------------- ENGINE_FLOW ----------------
def ef(s):
    s = s.replace('## 4b. Example: muse-glimmer (rounds 70-95, CPU backend + Vulkan layer offload)', '## 4b. Example: muse-glimmer (rounds 70-96, CPU backend + Vulkan layer offload)', 1)
    old = '  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.99 / `round95_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 96 Muse hybrid tuning: 2-row IQ3_XXS GEMV with LDS tables (~106 GB/s),
  greedy VRAM fit (default 31 + GPU head; `--ngl 40` max layers), AVX2/FMA
  attention (ctx ~220: CPU attn 57 -> 37 ms; hybrid 300 -> 238 ms), Q8_K-aligned
  GPU activations; bench 234-237 vs 414-424 ms/tok when VRAM free (1.78x),
  1.32x under desktop VRAM pressure; default 31 ids exact on short/p2/24-gen,
  `--ngl 40` flips near-ties. Details: `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.100 /
  `round96_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

# ---------------- QWEN4_ORACLE ----------------
def oracle(s):
    s = s.rstrip() + '''

## Round 96: shared `gemv_iq` 2-row IQ3_XXS change; model moved to `S:\\qwen4\\qwen4-35b-iq3\\`
- `shaders/gemv_iq.comp` now runs two IQ3_XXS rows per wave for `in_dim > 512`
  (LDS tables from round 95). Re-verified Qwen4 with `run --dump-logits` on the
  moved model path
  `S:\\qwen4\\qwen4-35b-iq3\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`:
  ids `[11751,13,561,6511,314,9338,369,11751]`; logits 17.591295 / 16.203796 /
  16.121712 (expected 17.591295 / 16.203794 / 16.121710, <=2e-6 drift); cold
  run prompt 234.5 ms / decode 53.3 ms/step (round-95 range 380-457 / 50.5-55.0
  cold; this was warm page cache). The ignored GPU/CPU oracle tests in
  `qwen4_cpu.rs` still hardcode the old `S:\\qwen4\\Qwen4...` path and will fail
  with "file not found" until the path is updated; the `run` check above covers
  the numerical parity. Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.100.
'''
    return s

rw('docs/QWEN4_ORACLE.md', oracle)

# ---------------- REQUIREMENTS / PLAN / validation ----------------
for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 96 (Muse hybrid tuning; M6 2.100).** 2-row IQ3_XXS GEMV with LDS tables (FFN 0.72->0.48 ms, ~106 GB/s; down 0.86->0.51 ms; wq 0.31->0.14); greedy VRAM fit (one pass, no repeated uploads; session default back to 31 + GPU head when it fits; `--ngl 40` max layers ~37 + CPU head; 0 = CPU-only); AVX2/FMA attention (ctx ~220: CPU attention 57->37 ms, CPU decode 490->440, hybrid 38 layers 300->238; long prompt 14.2-16.6 -> 13.3 s; rmsnorm AVX2 tried/reverted); Q8_K-dequantized GPU activations (`INF_MUSE_Q8K=0` A/B) keep default-split ids exact. Bench (7.3 GiB free): CPU 414-424 vs default 234-237 ms/tok (1.78x), `--ngl 40` 230-239 (1.80x); under ~4 GiB free 19 layers + CPU head 362-405 vs 489-519 (1.32x); long ctx ~220 tokens CPU 438-455 vs hybrid 250-270 ms/step; default 31 ids exact short 16-gen/p2/24-gen, DFlash 14/14, prompt-lookup 15/15, serve Italy/Rome; `--ngl 40` flips near-ties (France vs Italy at token 6; 24-gen token 18); strict parity = `--ngl 0`. Qwen4 re-verified on moved path (`S:\\qwen4\\qwen4-35b-iq3\\`): ids/logits unchanged; workspace green (engine 44 + 8 ignored). `tools/ref/round96_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 96 (Muse hybrid tuning; M6 2.100).** `gemv_iq.comp` 2-row IQ3_XXS (`iq3xxs_pair`) + dispatch grid; `muse_gpu.rs` greedy fit + `muse_gemv_bench`; `muse_cpu.rs` `attention_avx2` + `attention_avx2_matches_scalar`, `q8k_dequant`/`gpu_input`, rmsnorm AVX2 reverted; `session.rs` default 31, `main.rs` help, `capabilities.rs`; docs/MUSE_LAYER_OFFLOAD.md round-96 section; round96_handoff.md. Bench 234-237 vs 414-424 ms/tok when VRAM free (1.78x), 19 layers + CPU head 362-405 vs 489-519 under pressure; long ctx hybrid 250-270 vs CPU 438-455; default 31 ids exact on short/p2/24-gen; `--ngl 40` flips near-ties; Qwen4 re-verified on moved path.
'''),
    ('docs/m6_validation.txt', '''

Round 96 (Muse hybrid tuning; M6 2.100)
- gemv_iq.comp: 2-row-per-wave IQ3_XXS for in_dim>512 (iq3xxs_pair, LDS tables);
  4-row tried and slower (0.77 vs 0.49 ms). Bench: gate/up 0.72->0.48 ms
  (71->106 GB/s), down 0.86->0.51 ms (59->101), wq 0.31->0.14; Q5_K head 8.3 ms.
  Dispatch grid for IQ3_XXS large in_dim = out_dim.div_ceil(2).
- MuseGpu::open greedy VRAM fit: allocate layers until failure, then head only
  if it fits; single pass. Session default 31 + GPU head when it fits; --ngl 40
  max layers (37 + CPU head on empty 8 GiB card); --ngl 0 CPU-only. Under ~4 GiB
  free default greedily picks 19 layers + CPU head.
- muse_cpu.rs: AVX2/FMA attention (unit test <2e-5); q8k_dequant/gpu_input
  (INF_MUSE_Q8K=0 raw f32); rmsnorm AVX2 tried and reverted (24-gen token-20
  near-tie flipped, no gain).
- Bench (VRAM ~7.3 GiB free, 2 prompts x 2 runs x 32 gen): CPU 414-424 ms/tok
  (2.39 t/s); default 234-237 ms/tok (4.24 t/s, 1.78x); --ngl 40 230-239
  (1.80x). Prompt run1 6/14 tok: CPU 887/1209-1435 ms; default 924/1245-1271;
  --ngl 40 1012/1321-1346.
- Under ~4 GiB free (Chrome/Steam): default 31 -> 19 layers + CPU head:
  362-405 vs CPU 489-519 ms/tok (1.32x); --ngl 40 -> 18 layers 362-443.
- Runs: default short 16-gen 251.5 (253-276 across runs); 24-gen 259.8-275.4
  vs CPU 536.4; p2 base 16-gen 249.9; --ngl 40 short 16-gen 232.3, 24-gen
  231.1-235.9, p2 230.3.
- Long ctx ~220 tokens (ctx 2048): CPU 438-455 ms/step; default 31 250-270;
  38 layers 234-242; CPU attention stage 57->37 ms with AVX2; prompt 13.3-13.7 s
  (unchanged, CPU prefill).
- Spec: prompt-lookup 15/15 (2544 ms); DFlash k14 p2 14/14 exact, 2504 ms
  (156.5 ms/step; verify CPU). Serve default 31: "Paris. The capital of Italy
  is Rome", 2919 ms cold.
- Parity (default 31): short 16-gen ids exact [13796,26,589,7963,323,26049,373,
  30827,26,589,7963,323,31154,373,19305,26]; p2 16 exact; 24-gen exact; DFlash
  14/14; prompt-lookup 15/15. --ngl 40 (37) flips short token 6 (France 11698 vs
  Italy 26049) and 24-gen token 18; --ngl 30/32/36 flip 24-gen token 18; --ngl
  27/34 flip short; r97_scan.py matrix. Strict parity = --ngl 0.
- Qwen4: model moved to S:\\qwen4\\qwen4-35b-iq3\\; run --dump-logits verified
  ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/
  16.121712 (<=2e-6 drift), cold prompt 234.5 ms / decode 53.3 ms. Ignored
  qwen4 oracle tests hardcode the old path and fail with file-not-found.
- Tests: cargo test --release --workspace green: engine 44 + 8 ignored (incl.
  attention_avx2_matches_scalar; muse_gemv_bench ignored), gguf 7, model 1,
  serve 6, tokenizer 2; no leftover processes.
- llama b13171 Vulkan -ngl 31 -c 2048: quiet-window 200-216 ms/step
  (4.6-5.0 t/s), prompt 197-202 ms/tok; later windows 347-374 ms/step / noisy
  ngl sweep (321/570/514 for 20/25/31) -> no clean same-window head-to-head.
- Docs: docs/MUSE_LAYER_OFFLOAD.md (rounds 95-96), M6 2.100, README/STRETCH/
  ARCHITECTURE ADR-33/ENGINE_FLOW/ORACLE/REQUIREMENTS/IMPLEMENTATION_PLAN/
  capabilities, round96_handoff.md, r97_scan.py.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

print('r96 docs updated')
