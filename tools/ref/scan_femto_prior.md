# femto-mini prior art — PrismML fork, Arcan, project-maya, BitNet (round 117 P7)

Status: 2026-12-24 ~10:05 AEDT. Verifies round-116 list claims and mines
phase-2 material for `femto-mini-1.0_26B` (`inkling2_loop`, 26 B; PTQ1_0 experts
5.35 GB + Q3_K dense 675 MB; prism Hadamard folding). Clones under
`tools/ref/scan_work/` (gitignored); **no source copied**. Line numbers are
against the pins below.

## 0. Method, pins, licences

All remotes reachable (git ls-remote / shallow clone / raw.githubusercontent /
GitHub API) on 2026-12-24 ~09:50–10:05 AEDT. All clones `--depth 1 --single-branch`;
"full" = all files read/grepped, not every line; no GPU kernel built or run.

| Target | Pin | Commit time | Licence | Read |
|---|---|---|---|---|
| `PrismML-Eng/llama.cpp` (`prism`) | `d9963a723f05424ff5608f6484d07d3b9f70c1c1` | 2026-12-22 10:43 -0800; pushed 12-23 | MIT (+`licenses/`) | full: README/docs, ggml-vulkan/cuda/cpu/metal/sycl, llama-model/arch, tests |
| `Azcar15/Arcan` (`main`) | `788da26a14210d7ecff198e2e925c52c21a2d433` | 2026-12-09 02:21 +0100 (v0.36) | MIT | full: README, `kernels/*.h*`, `scripts/run_inkling.py`, loop/verify headers |
| `mw00/project-maya` (`main`) | `ea1ad0c38782ab3852cd30e4df2e78b42cb4165d` | 2026-12-23 22:25 UTC (v1.2.38) | MIT root; `src/qwen4moe`, `src/nemochonk` = `LicenseRef-Maya-Attribution-1.0` | README, `LICENSES.md`, `docs/INKLING2.md`, `docs/MODELS.md`, listing; **no `src/qwen4moe/` read** |
| `microsoft/BitNet` (`main`) | `0b341e582afbf9e1011f24744b554c96a3477eb5` | 2026-07-27 13:52 +0800 | MIT | full: README, `src/README.md`, `docs/codegen.md`, `gpu/README.md`, `include/bitnet-lut-kernels.h` |
| `ggml-org/llama.cpp` master | `8fc66207115f6d567061819b19b01c632b1d4de9` | 2026-12-23 22:42 UTC | MIT | raw fetch + grep of `llama-model.cpp`, `llama-arch.cpp`, Vulkan/CUDA/Metal/CPU/SYCL; not full tree |

Not fetched: HuggingFace cards/GGUFs; Aether/Seppia/basalt (timebox).
Arcan/Maya/PrismML performance claims are **self-reported, not reproduced**.

## 1. PrismML-Eng/llama.cpp (`prism`) — the top find

**Repo:** active fork, branch `prism`, README: "the main line behind the Bonsai
models", developed as `prism-v7` (`README.md:4`); 1161 stars, pushed 12-23.

**No Inkling support at all.** `LLM_ARCH_INKLING*` / `inkling2_loop`: **0 hits**
in the fork's `src/`, `ggml/`, `include/` (only vocab models + a
`test-backend-ops.cpp` string). Upstream has the arch (`llama-model.cpp:336-339`);
the fork does not. Prism whitelist = llama/qwen3/qwen3moe/qwen35/qwen35moe/
qwen3next/dspark/gemma4/dflash only (`src/llama-model.cpp:2166-2184`).

**Formats.** `PQ2_0=142`, `PTQ1_0=143` (`ggml/include/ggml.h:435-436`).
PTQ1_0 is **the same type 143 / same 28-B block as our file**: `qs[24]` (5
trits/B), `qh[2]` (4 trits/B), `ggml_half d`, group 128
(`ggml/src/ggml-common.h:234-245`). `dequantize_row_ptq1_0` (`ggml-quants.c:2376-2405`)
uses the same `uint8` wrap + `xi=(q*3)>>8`, `(xi-1)*d` and the same
`qs[0..15]`/`qs[16..23]`/`qh` walk as `femto_oracle.md:85-125`; Vulkan docs the
same map (`vulkan-shaders/ptq1_0.glsl:11-14`). **Read-level match only** — not
run against our golden vectors. PQ2_0 = 2-bit codec at group 128 (2.125 bpw);
Q2_0=42 (group 64).

**Backends with PTQ1_0 GEMV (verified in-tree):**
- **CPU:** generic + x86 AVX2/AVX512 `ptq1_0_trit`/`ptq1_0_dot`
  (`ggml-cpu/arch/x86/quants.c:603-809`), ARM (`arch/arm/quants.c`).
- **CUDA (NVIDIA), dedicated:** `ggml-cuda/mmvq-ptq1_0.cuh:1-50` "PTQ1_0
  mat-vec inner loop on a planar-transposed Q8_1 activation layout"; fused
  2–4-column, L2 prefetch, gated multi-column; HEAD = "cuda : fix register
  spills in the gated PTQ1_0 mat-vec at 3-4 columns" (PR #546). CUDA also
  fuses FWHT→q8_1→PTQ1_0 and norm+FWHT (`ggml-cuda.cu:3581+`), "~390 launches
  per decode step" on Bonsai 2 (`:3797`); MMQ prefill present (`mmq.cu:24`;
  Ampere config has PTQ1_0 rows).
- **HIP (AMD), generic only:** "the PT path is CUDA only; HIP keeps the
  block_q8_1 layout and the old vec_dot" (`mmvq-ptq1_0.cuh:50-56`);
  `mmq-config-rdna2.cuh` has PQ2_0 rows but no PTQ1_0 rows; `mmq.cu` lists it.
- **Vulkan — yes, headline.** Dedicated shaders: `mul_mat_vec_ptq1_0.comp`
  (28-B block as seven u32, base-3 recurrence two bytes at a time, half-block
  items, `sum w*y = d*(Σ trit*y − Σ y)`; f32 and f16 activations);
  `mul_mat_vecq_ptq1_0.comp` (PTQ1_0 × q8_1 integer dot, optional
  `GL_EXT_integer_dot_product`, DP4A or `bitfieldExtract` fallback for
  Polaris/Vega; 2 lanes/block; multi-column group `CG=3` — **"3 measured best
  on RDNA2"**, shader:38); `mul_mat_vec_id_*`; dequant/get_rows; `mul_mm`
  mat-mat via `ptq1_0_trit` (scalar + coopmat1; no coopmat2 for PTQ1_0,
  `vulkan-shaders-gen.cpp:611`). Selection: `ggml-vulkan.cpp:2209-2213, 2959,
  2990, 3023-3024, 3123-3190, 5610-5821, 15779, 15897`.
- **SYCL:** `ptq1-t2.cpp` (TernSYCL 2-bit repack) + MMVQ; Arc B390 27B
  PTQ1_0: tg128 15.8 t/s, pp512 353 t/s (`docs/backend/SYCL-bonsai.md:40-44`;
  not RDNA2). **Metal:** `mul_mv.metal`, `mul_mm.metal`, dequant.
- **OpenCL / WebGPU: no PTQ1_0 hits.**

**Vulkan selection on AMD (code, unmeasured):** q8_1 path only if
`VK_KHR_shader_integer_dot_product` present, contiguous F32 `src1`, and
`ggml_vk_should_use_mmvq`; for AMD that returns false at `k < 2048`
(`ggml-vulkan.cpp:6779`; Intel `:6814`; gate `:6879`). So femto `ffn_gate_up`
(k=2304) is eligible; `ffn_down` (k=1152) stays on f32/f16 dequant. q8_1
shaders compile only with `GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT`; else only
f32/f16 exists. f32/f16 uses exact activations (closer to our CPU reference
than the oracle's q8_0-activated path). Only perf datum found: Intel Arc B390
27B "1.62 -> 13.16 t/s" with integer-dot (`ggml-vulkan.cpp:6791-6796`);
**no RDNA2 numbers**, only the `CG=3` RDNA2 comment.

**FWHT/folding.** Prism Hadamard present: version 1/2, `tied_output`, global
`block_size`, `weight_names`, `sign_widths/values`, `inverse_weight_names`
(`llama-model.cpp:2090-2265`; `llama-arch.cpp:495-505`). Vulkan has real FWHT
kernels (`fwht.comp`, f32/f16 + signed; sub-group) with widths **64,128,256,
512,1024,2048,4096,8192** (`ggml-vulkan.cpp:7269-7282`); CUDA same 64..8192
(`fwht.cu:201-264`); fuses MUL(signs)→RESHAPE→MUL_MAT(hadamard)
(`ggml-vulkan.cpp:7338+`). **Gaps vs femto:** (a) no
`prism.hadamard.weight_block_sizes` (0 hits) — one global block size; (b) no
Inkling arch; (c) `attn_rel` not in `is_foldable_weight` (`:2186-2225`);
(d) `sign_widths` 1152/2304/3072 fails `width % block_size` at 256 (`:2144`);
(e) **FWHT width 32 not in either list** (femto `ffn_down_exps` block=32).
So the fork cannot load femto; it contributes the PTQ1_0 kernels/format and
256/1024 FWHT machinery. `dspark` = DSpark drafters via mainline draft-dspark +
fork patches (`LLM_ARCH_DSPARK`, `conversion/dspark.py`); irrelevant to femto
(no drafter in GGUF).

**`Ternary-Bonsai*`:** the fork is the reference engine for PrismML's Ternary
Bonsai 2 (2/4/9/27 B; PTQ1_0, PQ2_0, Q2_0, MTP-Q8_0; `cuda-gdn-verify.md:34-37`),
a different model family (its kernel set includes GDN verification) — not
Inkling. If ever added, this fork's
formats/kernels are directly reusable; none of its Inkling/loop/per-weight
prism support exists.

**List claims:** "Prism fork for 1-bit/ternary Bonsai (`PQ2_0`,`PTQ1_0`,`dspark`)" —
confirmed. "Backends unstated" → resolved: CPU, CUDA, HIP(generic), Vulkan,
SYCL, Metal; **no** upstream Vulkan/CUDA. "prism code feeds femto" → yes for
PTQ1_0 (same bytes) + FWHT concepts; no for loader/metadata/32-wide FWHT.

## 2. Azcar15/Arcan — Inkling-2-Mini HIP engine, design study

MIT, 8 stars, last push 2026-12-09 (`v0.36`); README opens "Vibecoded with
Gemini and a human in the loop" (`README.md:3`). From-scratch HIP C++ for
**RDNA3 `gfx1100`** (RX 7900 XT 20 GB, Win11 + ROCm 6.2), "zero llama.cpp /
ggml / PyTorch / rocBLAS runtime dependency" (`README.md:5-6`).

**Same model?** Yes at architecture/semantics level: "`Inkling-2-Mini`
(`inkling2_loop`)" with 24-layer ×3 loop = 48 visits, 128 experts top-8, vocab
200,058. Constants match our oracle: qk clip `22.627416610717773f`, rel clip
`8.0f` (`kernels/inkling_decode.hip.cpp:5941,5960`), tau floor 8192 / alpha
0.1 (`:5949`), 4-tap shortconv + dynamic taps + un-convolved residual, divisor
3 / √5 (`conv4_ch`, `:5971-5985`), sink (`:6499,6535`), four loop streams
Q/K/V/FFN rank 64 with previous-pass bank (`kernels/inkling_loop_controls.h:17-30`).
An **independent implementation of the same Inkling-2-Mini graph** — useful
semantics cross-check, not a different variant.

**Cannot read femto.** Dense: Q8_0/BF16 only (`scripts/run_inkling.py:537-558`);
experts: ids `{8,13,20,40}` = Q8_0/Q5_K/IQ4_NL/NVFP4 (`:755-758`); 5 variants
14.5–16.4 GiB (`README.md` matrix). **No PTQ1_0(143), no Q3_K, no
prism/hadamard/FWHT** (grep = 0 hits). Weights are consumed as stored → it must
run un-folded Inkling-2-Mini GGUFs (inference; not proven by downloading one).
So it cannot run the folded femto file.

**Transferable mechanisms:** (a) **2-stage LM head** — `INKLING_HEAD_BITS=2`
screens 200,058 rows in Q2 in a 144 MiB shadow, then "Stage 2: Exact Q8Tile16
rerank" (`inkling_decode.hip.cpp:5049,5224,5391,5566`; `README.md:32`):
0.633→0.207 ms, bit-exact on 384/384 + 992/992 — maps to femto's Q3_K
`output.weight` (199 MB). (b) **KV split 40 local SWA + 8 global paged**
(`README.md:31`: 40 Q8 window-1024 layers + 8 global Q4/Q8 pages, 2048
tok/page, 512 pages=1M) = exactly femto's 48 visits − 8 full; cleanest
blueprint for per-slot state. (c) **Fused tails/megakernel** —
`inkling_fused_tail.hip.hpp:3` "fused layer-tail kernels for gfx1100 decode"
folds convs/router/control messages; 4-launch 216-block decode
(`README.md:30`). (d) **Split loop controls** — `inkling_loop_controls.h:24-33`:
`prepare` computes previous-pass down half before current input; `apply`
gain/forget + merge; stage 0 Q/K/V, stage 1 FFN. (e) **Do not transfer:**
WMMA (`inkling_wmma.hip.hpp:6-8,25`: `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`,
`wmma_i32_*`) does not exist on RDNA2; HIP/ROCm and DFlash2/UBTree/MTP
(410–425 tok/s, 186.2 t/s batch-1 claims) are not Vulkan/RDNA2 material.

**List claims:** RDNA3 gfx1100 HIP, no llama/ggml/rocBLAS, Wave32 WMMA, fused
tails, 2-stage LM head, DFlash2+UBTree, quiet, MIT — confirmed. Not a femto
quant/runtime reference; a design/blueprint source.

## 3. Project Maya (`mw00/project-maya`) — `maya-ik2`

MIT root (4442 stars; pushed 2026-12-23, v1.2.38). `src/ik2` is MIT;
`src/qwen4moe/`, `src/nemochonk/` are `LicenseRef-Maya-Attribution-1.0` and
were **not read**. `maya-ik2` = Inkling-2-Small/Mini; Mini section
`docs/INKLING2.md:231+`.

**Backends/formats.** CUDA (Volta sm_70+, Linux/Windows) and **HIP/ROCm on
AMD** (Linux+Windows; `INKLING2.md:645-659`), SYCL attention path (`:664+`).
No Vulkan. AMD: RDNA3/3.5/4 matrix-core kernels (`src/ik2/ik2_rdna.inc:1-10`);
**RDNA2 `gfx1030`/`gfx1031` accepted via "portable non-WMMA kernels, not
validated yet"** (`:657`); `gfx1032` not named. So not a Vulkan/RDNA2 source,
but the best public description of Inkling-2-Mini's runtime shape. Quants:
`UD-Q4_K_XL` 17.6 GB (layers 0–19 experts NVFP4, 20–23 + dense Q8_0),
`UD-IQ3_XXS` 11.7 GB (IQ2/IQ3 experts, NVFP4/IQ4_NL down, Q4_K embedding/attn_q,
Q5_K head), `UD-Q8_K_XL`; Maya-L 17.6 GB same layout (`INKLING2.md:250-257`).
**No PTQ1_0, no Q3_K dense, no prism**; Hadamard only for EXL3/Trellis
(`ik2_exl3.*`, `ik2_exact_x3.h`). Cannot read femto either.

**Spec cross-check (high value):** `:238-245`: each pass restarts from the
stream/block states the core was first given; pass-after-first messages are a
gated mix `(1 − tanh(F g)) x + tanh(G g) m`, `g = D [rms(x); rms(m)]`; weights
layer-owned, KV/conv history per visit. `:240`: 24 layers, loop 6..17 ×3 = 48
visits, width 2304, 24 q / 8 kv heads of 128, 128 experts top-8, F 1152,
window 1024 except 5/11/17/23, rel bias, sinks, clips, short convs, attention
residuals block 6. `:265`: "eight visits of the layers without a window keep
32 KB a token in FP16" (=8 full × 4 KB). No conflict with our oracle
(their old layout uses different tensor names; ours is the `inkling2_loop`
layout with folded convs).

**Perf claims (not reproduced):** RTX 3090 24 GB, UD-Q4_K_XL: 112/110 tok/s
at 47 deep (FP16/FP8), 124.8 after optimisations, 106–107 at 4k, 84–91 at 64k
(`:303-310`); RTX 5080 16 GB UD-IQ3_XXS: 63 tok/s (`:257`). Design hints:
resident path + graph replay; fused `mv_q8p_conv`; sinks into clip launch;
loop messages for all 12 core layers in one launch; bank normalized once per
pass (`:266-290`). Same "fuse the visits" lesson as Arcan, minus CUDA.

**List claims:** native CUDA/HIP/SYCL, `maya-ik2`, MIT root + Attribution on
`src/qwen4moe/` — confirmed. Not Vulkan/PTQ1_0; attribution caveat only if
`src/qwen4moe` used (not touched).

## 4. microsoft/BitNet — LUT ternary, low leverage

MIT, 42.9k stars, last push 2026-07-27. CPU LUT kernels: **TL2 (x86)**, **TL1
(ARM)**; newer I2_S CPU/GPU (`README.md:104-145`). GPU is a separate **CUDA**
W2A8 kernel (packed 16×32 blocks, `dp4a`; `gpu/README.md`); **no
Vulkan/HIP/Metal/SYCL hits**. LUT lineage: "built on the Lookup Table
methodologies pioneered in T-MAC" (`README.md:393`).

**Mechanism:** 2-bit/weight encoded ternary; per output group the kernel
precomputes int8 tables of partial activation sums (`three_lut_ctor`/
`two_lut_ctor` build 16-entry int8 LUTs, `include/bitnet-lut-kernels.h:101-250`);
inner loop = table lookups + adds instead of multiplies; per-row scale after.
TL2 splits K into `threeK`/`twoK` because `BK % 6 == 0` (`docs/codegen.md:40-48`).
I2_S is a different 2-bit layout (`src/ggml-bitnet-mad.cpp`).

**Relevance: low.** Not a GPU LUT source; format is 2.0 bpw I2_S/TL vs PTQ1_0's
1.75 bpw base-3 + per-128 f16 `d`; per-block scaling and base-3 packing make
LUT grouping awkward; Prism's DP4A path is the closer Vulkan fit. Only a
possible future AVX2/AVX512 CPU-fallback experiment, not phase-2 priority.

## 5. Upstream llama.cpp master — still no femto support

At `8fc6620` (after oracle pin `70138320`): `weight_block_sizes` **0 hits**
(`src/llama-model.cpp`, `llama-arch.cpp`; global `block_size` only);
`attn_rel` still absent from `is_foldable_weight` (`:2331-2361`); prism arch
whitelist = LFM3/llama/qwen3(moe)/qwen35(moe)/qwen3next/qwen4exp, **no
inkling2** (`:2313-2326`); sign widths still `width % block_size` (`:2289-2290`),
so 1152 fails at 256. PTQ1_0 upstream: CPU (`ggml-cpu/quants.c` 10 hits) and
SYCL (`ggml-sycl/ggml-sycl.cpp` 5 hits) only; **0 hits** in Vulkan/CUDA/Metal.
So the local 4-edit oracle patch (`femto_oracle.md:12-41`) remains required;
"no upstream GPU PTQ1_0" is still true — false only for the PrismML fork.

## 6. Phase-2 leverage ranking

Femto composition (`inferdna2 gguf --verbose`, local read-only): PTQ1_0 48
tensors = 5,350,883,328 B = **86.6% of tensor bytes** (6,177,024,768 B; file
5,902.3 MiB / 5.76 GiB); Q3_K 146 = 674,784,000 B (token_embd 199 + output 199
+ 24×6 folded attn ~277 MB); F32 478 = 147.5 MB; BF16 32 = 3.8 MB.
`prism.hadamard.version=1`, `tied_output=false`, blocks 32 (`ffn_down_exps`),
1024 (`attn_output`), 256 else; 193 weights + inverse `token_embd`.

1. **PrismML Vulkan PTQ1_0 GEMV + q8_1 variant — highest.** The 5.35 GB expert
   pool is the model. A token reads `8/128` of each expert tensor per visit ×
   48 visits = **~669 MB PTQ1_0/token** (estimate from tensor bytes × visit
   counts). An expert cache only helps when the model doesn't fit VRAM or for
   cross-token hotness; it does not reduce bytes/token while resident. The
   fork gives two designs: exact f32/f16 dequant mat-vec and q8_1 DP4A
   mat-vec. On AMD `k=2304` (gate_up) qualifies for q8_1, `k=1152` (down)
   stays f32 unless the heuristic changes; `CG=3` says the multi-column path
   was tuned on RDNA2, but there are no RDNA2 numbers and no `gfx1032`/
   Adrenalin validation. *Effort:* port two shaders + dispatch; verify golden
   blocks and `femto_cpu` logits. *Risks:* integer-dot extension may be absent
   → f32 (slower but fine); q8_1 activation error needs the oracle-style
   logit/top-k check; do not trust Intel-measured speedups. The format can't
   be exercised via the fork's loader (gaps above); port into our engine.
2. **PrismML FWHT/sign-fusion + our missing H_32 — high, paired with #1.**
   Fork's Vulkan FWHT (`fwht.comp`, signed variant, 64..8192) + CUDA
   FWHT→q8_1/norm fusion show the shape. Femto needs 32/256/1024: 256/1024
   covered; **32 is in neither backend's list**; `ffn_down_exps` is PTQ1_0
   with block 32, so its input needs `H_32(D x)`. Add a 32-wide FWHT (or a
   generic shared-memory/barrier FWHT for all three widths; safer than the
   fork's subgroup-forced kernels on RDNA2). Small, self-contained; loader
   metadata stays our `femto_prism`.
3. **Arcan 2-stage LM head — medium, later.** Q3_K `output.weight` (199 MB)
   can be screened cheaply and reranked top-K exactly (Arcan 0.633→0.207 ms,
   bit-exact 384/384 + 992/992). Saves ~100–140 MB/token if the screen is
   ~2 bpw; must prove exact argmax vs CPU f32 near ties; effort medium.
4. **Arcan/Maya launch-fusion + KV split — medium-high for long context.**
   40 sliding visits as 1024-token rings + 8 full visits paged/linear (exact
   match to Arcan's 40 local + 8 global); Q8/FP8 KV option; fuse shortconv,
   sink/clip, loop messages per visit; normalize the 2 bank rows once/pass;
   12 core layers' messages in one launch. Byte estimate with no reuse:
   669 (PTQ1_0) + ~553 (Q3_K attn, 48 visits × ~11.5 MB) + 199 (head) + ~340
   (F32 loop controls, 36 core visits × 9.44 MB) + ~57 (router F32, 48 ×
   1.18 MB) ≈ **1.8 GB/token** (arithmetic from shapes; loop re-reads core
   weights 3×). This is why fusion/bandwidth matter more than FLOPs on RDNA2.
   Arcan's megakernel and Maya's CUDA graphs are RDNA3/CUDA-specific: port the
   fusion idea, start per-visit, not a megakernel.
5. **Maya/Arcan semantics + long-context cross-check — medium.** 40/8 split,
   32 KB/token FP16 full KV (1M → 32 GB), per-visit state, gate formula agree
   with oracle; use for SWA/long-context validation and 48-slot state design.
   Nothing to borrow for Vulkan/prism/PTQ1_0.
6. **BitNet LUT — low.** CPU LUT / CUDA W2A8 only; format/packing differ.

**Does NOT transfer:** RDNA3 wave32 WMMA and any RDNA3/3.5/4-only kernels;
HIP/ROCm/hipBLASLt and CUDA graphs; Arcan/Maya model files/quant types;
Prism fork's `dspark` (separate drafter), `PQ2_0`/`Q2_0` (not our expert type)
and prism loader; upstream CPU/SYCL-only PTQ1_0. Nothing here makes femto
loadable upstream or in the fork without our prism patch/extensions.

## 7. Attribution / clean-room / open items

- **PrismML fork (MIT):** shader logic/element map read for design; if code
  is ported keep MIT notice + llama.cpp attribution and record the commit in
  `tools/ref/` / `PRIOR_ART §4`. Preferred: reimplement in our shader dialect
  against our golden vectors.
- **Arcan (MIT), project-maya (MIT root; `src/ik2` MIT):** concepts only, no
  code copied. Do not read/copy `src/qwen4moe/` or `src/nemochonk/`
  (`LicenseRef-Maya-Attribution-1.0`) — untouched.
- **BitNet (MIT), upstream llama.cpp (MIT):** read-only; add notices if LUT/
  FWHT ideas adopted. No BUSL/proprietary source fetched.
- **Open:** no GPU run (Prism shaders not built on `gfx1032`; integer-dot
  support unknown; RDNA2 perf unmeasured); project benchmarks unverified;
  "un-folded GGUFs" for Arcan/Maya is inference (files not fetched); Bonsai
  architecture not inspected; Aether/Seppia/basalt not checked.
