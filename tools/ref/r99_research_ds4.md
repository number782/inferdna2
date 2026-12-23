# antirez/ds4 ("DwarfStar") — research report for inferdna2

Research date: 2026-12-23. Repo state inspected: `main` at
`dd23541a2df726dae82fbba1cbb4fb233a6e5f02` (2026-12-19), full git history
fetched (1,192 commits, 2026-05-07 → 2026-12-19).

**Fetching note / limitation:** the GitHub REST API was rate-limited
(`api.github.com/repos/antirez/ds4` → HTTP 403, "API rate limit exceeded"), so
repo metadata (stars/forks/watchers) was scraped from the rendered GitHub page
and all source evidence comes from a full `git clone` into a temp directory
(deleted after writing this report) plus `raw.githubusercontent.com` for the
README. No GitHub releases feed entries exist (`releases.atom` returned an empty
feed) and `git ls-remote --tags` returned zero tags. All claims below are from
the cloned tree at `dd23541` unless stated; "inference" marks my own judgment.

---

## 0. TL;DR

- `antirez/ds4` is **DwarfStar**, a from-scratch, model-specific C/C++/Metal/
  CUDA/ROCm inference engine for a deliberately narrow set of large
  open-weight models (DeepSeek V4/V4.1 Flash & PRO, GLM 5.2/5.3, Qwen3.8 Flash
  Next, **Qwen4-35B-A3B**, Mistral 5 Nano/Flash). It is **not** a general GGUF
  runner and does not ship Vulkan or Windows support.
- Scale/health (2026-12-23 scrape): **25,233 stars, 2,472 forks, 177 watchers**;
  1,192 commits in ~7.5 months, 80 contributors (antirez 694 commits ≈ 58%),
  90 merge commits, 8 remote branches, **0 tags, 0 releases/binaries**. MIT
  license (+ GGML/DeepSeek notices, Apache-2.0 eval data, `third_party/iris`).
  README explicitly discloses heavy AI coding-agent assistance and calls the
  software **beta quality**.
- **It supports the exact model family inferdna2 is working on** —
  Qwen4-35B-A3B is the same `qwen4exp` architecture as Qwen3.8 Flash Next:
  3 GDN (gated delta-net) layers + 1 gated GQA layer with QSA indexer repeating,
  4-stream hyper-connections, hashed n-gram PLE, 8-of-256 MoE + shared expert,
  and an in-GGUF MTP layer. Its Qwen4 path was added 2026-12-05 and has a
  complete MTP implementation with adaptive depth, predictor-cache prefill,
  subset draft head, sample-exact acceptance, and state-snapshot rollback.
  This is the most directly reusable blueprint for inferdna2's "Qwen4 MTP path
  in progress" and for QSA/PLE/GDN/mHC correctness/perf work.
- **It cannot run on the RX 6600M / 8 GB / Windows target as-is**: no Vulkan,
  no Windows build, ROCm only qualified on gfx1151 (Strix Halo 128 GB unified
  memory), and the smallest model files are still 23.56–41.73 GiB of resident
  weights (Qwen4-35B Q4 = 61.7 GiB incl. a 38.15 GiB disk-only n-gram table).
  A CPU "spill" tier exists in the layer palette code but CPU execution is
  explicitly **not wired** (engine aborts if CPU spill is selected). The CPU
  backend is a scalar reference/debug path, no x86 SIMD.
- **Most transferable items** (ranked for inferdna2):
  1. Qwen4 MTP mechanics: predictor K/V-only prefill from trunk hidden states,
     norm(embedding)+norm(HC stream) input staging, 2-row/3-row fused verify
     with state snapshots instead of replay, match-sample acceptance for
     temp>0, 98,304-token draft-head subset + on-GPU argmax, adaptive depth-3
     policy, and a per-request probe/bypass scheduler.
  2. The Qwen4 CPU reference (`ds4.c:72368+`) as an independent oracle for
     GDN/QSA/PLE/mHC/MTP arithmetic, and its 3:1 GDN:attention layout.
  3. QSA indexer block selection (mean-pooled 4-token block keys, RMSNorm+RoPE,
     ReLU-sum head score, radix/tile-max top-k), PLE hash + sorted/deduped
     parallel `pread` + next-chunk prefetch, GDN register-resident scan with
     row-batching, HC gate/mix/low-rank structure.
  4. MoE dispatch policy: per-token row kernels vs grouped kernels vs tiled
     GEMM chosen by token count and expert sharing; shared expert as a slot vs
     dense GEMM; bound work per expert by token count; fused down+reduce.
  5. Measurement/QA methodology: fixed greedy probe, incremental prefill
     frontiers with snapshot restore outside timed windows, ABBA/BAAB blocks
     with A/A control and block-bootstrap CI, bandwidth/roofline model, and
     exactness gates before speed claims.
  6. Quant/kernel details where applicable: Q4_K header/word register reuse,
     MXFP4 half-LUT/half-scale path, paired gate+up in one fragment, Q8
     activation Q8_1/DP4A MMQ style prefill (vendored llama.cpp), and the
     "spend more bits on down projections" mixed-precision recipe.
- **Main red flags:** young, extremely fast-moving AI-assisted monolith
  (`ds4.c` alone is 91k lines / 4.5 MB; `ds4_metal.m` 52k lines);
  no releases; model-specific custom GGUFs and layout hacks; no independent
  benchmarks; CPU-spill and Windows/Vulkan absent; benchmark numbers are
  self-reported on M5 Max / DGX Spark / Strix Halo; some QA notes show
  batched-verify rounding changing expert selection and continuations, and
  internal hostnames/IPs are checked into `QA_BEFORE_RELEASES.md`; MIT is
  compatible but attribution to GGML/llama.cpp and DeepSeek is required.

---

## 1. What the project is

### 1.1 Identity and intent

- Repo: <https://github.com/antirez/ds4> — GitHub description: "DeepSeek 4
  Flash and PRO local inference engine for Metal, CUDA and ROCm". Project name
  in README/logo: **DwarfStar** (`logo.svg`).
- Author: Salvatore Sanfilippo (antirez; Redis author), with substantial
  community contributors (Tarjei Mandt, Donato Capitella, Giorgio Oppo, Ivan
  Fioravanti, David Berard, kyuz0, nazeshinjite, etc.).
- Intent (`README.md`, `AGENT.md`): a "small native inference engine optimized
  first for DeepSeek V4 Flash / V4.1 Flash ... and additionally ..." a handful
  of large open-weight models; "The code is self-contained and deliberately
  narrow, not a general GGUF runner: you need to use the GGUF files the project
  produces". The README asks users with coding agents to treat the code as "a
  working template" and specialize it for their hardware — the project is
  explicitly built to be forked/tuned, not adopted as a library.
- `AGENT.md` states the goal: "small, readable, high-performance C codebase",
  keep the Metal graph the production path, keep model loading mmap-backed,
  make SSD streaming explicit, keep CPU backend as reference/debug only, prefer
  correctness before speed.
- **AI full disclosure** (`README.md`): "developed with strong assistance from
  AI coding agents and with humans leading the ideas, testing, and debugging".
  `AGENT.md` is a coding-agent instruction file; `gguf-tools` + QA harness are
  largely script/tool-driven. Treat code quality as "AI-fast-mover beta", even
  where tests are extensive.
- Status (`README.md`): "very fast changing. Consider it beta quality. Before
  each release, a big QA run is executed, however instabilities and regressions
  are definitely possible."

### 1.2 Repo activity / stats (scraped 2026-12-23)

| Metric | Value | Source |
|---|---|---|
| Stars / forks / watchers | 25,233 / 2,472 / 177 | rendered repo page JSON |
| Commits | 1,192 (first 2026-05-07, head 2026-12-19) | `git rev-list --count` |
| Contributors | 80; antirez 694 commits (486 + 200 alias emails) | `git shortlog -sne` |
| Merges | 90 | `git log --merges` |
| Branches | 8 remote heads (`main`, `ds4f-mxfp4`, `ergo`, `glm-5.3-flash`, `glm5.2`, `kimi-k3`, `laguna-s2.1`, `responses-api`) | `git ls-remote --heads` |
| Tags / releases | **0**; `releases.atom` empty | `git ls-remote --tags`, feed |
| Commits/month (2026) | May 268, Jun 65, Jul 82, Aug 197, Sep 285, Oct 151, Nov 28, Dec 116 | `git log --date=format:%Y-%m` |
| Repo size (no models) | ~215 MB, 3,566 files; `gguf-tools/` 173 MB, `tests/` 4.5 MB | `du`/`Measure-Object` |

Activity is continuous and extremely high (285 commits in Sep 2026; the rare
quiet month is Nov, then 116 in Dec). Qwen4-35B support was added with 10
commits on 2026-12-05→12-09 (`279e37a`, `9004a48`, etc.).

### 1.3 License

- `LICENSE`: **MIT**, "Copyright (c) 2026 The ds4.c authors / 2023-2026 The
  ggml authors / 2023 DeepSeek". MIT is compatible with reuse with attribution.
- `gguf-tools/README.md`: `quants.[ch]` is a small local quantizer supporting
  `q8_0`, `q8_K`, `q4_K`, `q2_K`, `iq2_xxs`; `cuda/mmq/` contains ~11k lines
  **vendored verbatim from llama.cpp** at pin `5c0e9468378e...` (2026-05-14),
  MIT, with a ~600-line adapter (`cuda/mmq/VENDOR.md`). This is the only
  llama.cpp code reuse: ds4 is not a fork and does not link GGML.
- `licenses/Apache-2.0.txt` covers redistributed benchmark material
  (MMLU-Pro, OlympiadBench, LiveBench) used by `ds4-eval`; `third_party/iris`
  is a small JPEG/PNG decoder with its own LICENSE. `EVAL_DATA.md` lists
  sources/revisions.

### 1.4 Supported models and quant formats

Model families (`ds4.c:532-536`, `README.md`, `docs/MODELS.md`):

| Family | Models | Notes |
|---|---|---|
| DeepSeek V4 | Flash 284B/13B (1M ctx), PRO 1.6T/49B, Vision Exp, V4.1 Flash | 43 layers; CSA/HCA compressed attention, mHC; Engram disk tables |
| GLM DSA | GLM 5.2, GLM 5.3, GLM 5.3 Flash | KDA recurrent layers, DSA sparse attention, mHC, MTP |
| Qwen4-exp | Qwen3.8 Flash Next, **Qwen4-35B-A3B**, Qwen4 mini (synthetic test) | GDN + gated GQA/QSA, HC, PLE n-grams, MoE, MTP |
| Mistral 5 | NemoChonk Nano 95B/A7B, Flash 422B/A24B | GDP/NoPE MQA, latent-shortcut MoE, MXFP4; supports Metal/CUDA/ROCm |
| (others) | Mistral 5 added 2026-12-17; `kimi-k3`/`laguna-s2.1` branch names only | No Muse-Glimmer / Glimmer / DFlash2 model support in tree |

Quant tensor types actually supported (`ds4.c:2700-2716`): F32, F16, Q4_0, Q4_1,
Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, Q8_K, **IQ2_XXS**, I8, I32, BF16, **MXFP4**
(17-byte block: 1 E8M0 exponent + 16 bytes for 32 values; `block size 32`).
**IQ3_XXS is not in `ds4.c`'s enum and has no runtime support** (only a GGML type
constant in the vendored `cuda/mmq` stubs). Q5_K/Q6_K appear for GLM routed
experts; Q4_K/IQ2_XXS/MXFP4/Q2_K are the main routed-expert recipes. The
`DS4_TENSOR_*` table also lists `iq1_m`/`iq3`-style type descriptors only in
the GGUF metadata table (`ds4.c:2690-2697`), not as runtime formats.

Recipes (`docs/MODELS.md`, `docs/QWEN4_35B.md`, `docs/QWEN38_FLASH_NEXT.md`,
`docs/MISTRAL5.md`):
- DeepSeek Flash Q2: **IQ2_XXS gate/up + Q2_K down** routed experts, imatrix-
  calibrated; Q8 dense projections, shared experts/output; F16/F32 elsewhere.
- Qwen4-35B Q4: **all routed experts Q4_K**, everything else BF16 (including
  MTP, shared expert, dense, and the original BF16 n-gram table); optional
  `--down mxfp4`; BF16 unquantized variant exists.
- Qwen3.8 Q4: Q4_K gate/up + **MXFP4 down**; Q2: IQ2_XXS gate/up + Q2_K down
  with down rows padded 640→768; Q2/Q4 keep original BF16 n-grams on SSD.
- GLM: IQ2_XXS/Q2_K/Q4_K mixed; Mistral: native MXFP4 experts, optional Q2_K
  up/down, Q8_0 dense.
- `gguf-tools/README.md` says these are the only shipped quant formats: q8_0,
  q8_K, q4_K, q2_K, iq2_xxs (+ MXFP4 copy-through). Not a generic quantizer.

---

## 2. Platforms, hardware, and the 6600M/Windows question

### 2.1 Supported build targets

`Makefile` uses `uname -s`; targets are `make` (Metal, macOS), `make cpu`
(`-DDS4_NO_GPU`), `make cuda-spark`, `make cuda-generic`, `make cuda`,
`make strix-halo` / `make rocm`. CUDA requires `nvcc` + `-pthread` + CUDA
libraries; ROCm uses `hipcc`, hipBLAS/hipBLASLt/rocBLAS/rocWMMA/hipCUB and
`ROCM_ARCH ?= gfx1151`. There is **no MSVC/MinGW build, no `_WIN32` code path
in the engine** (only `gguf-tools/deepseek4-quantize.c:40` and a linenoise
comment mention Win32), no Vulkan, no D3D/DirectML/wgpu anywhere
(`git grep` over all source). POSIX `mmap`/`pread`/`pthread`/`unistd.h`,
`clock_gettime`, `dispatch` (macOS), Linux `O_DIRECT` fallback paths are used
throughout. Windows would require WSL2/container (Linux) or a real port.

| Backend | Target hardware (documented) | Notes |
|---|---|---|
| Metal | Apple Silicon: M1 Max 32 GB, M2/M3/M4 Max/Ultra, M5 Max 128 GB (primary dev) | ObjC runtime `ds4_metal.m`; `metal/*.metal` kernels; M5 "NAX/TensorOps" matmuls and M1 simdgroup optimizations |
| CUDA | DGX Spark (GB10, sm_121), multi-GPU Ada/Lovelace/L40S (up to 8 L40S), sm_120/121 native FP4, CUDA graphs, RDMA TP/pipeline | `ds4_cuda.cu` + `.cuh`; vendored llama.cpp MMQ for prefill |
| ROCm | **Strix Halo gfx1151 only**, 128 GB unified (Radeon 8060S/8065S) | `rocm/*.cuh`; wave32 WMMA/rocWMMA, hipBLASLt zero-workspace; "Other AMD GPU architectures have not been qualified" (`QWEN38_FLASH_NEXT.md:270`) |
| CPU | `make cpu`: **reference/debug only**; `make cpu` is a compile check in QA; no x86 SIMD intrinsics (ARM NEON only) | `AGENT.md:12`, `CONTRIBUTING.md:75-77`, `QA_BEFORE_RELEASES.md:51-52` |

### 2.2 Why this cannot be run on RX 6600M / 8 GB / Windows

1. **No Windows and no Vulkan code.** The only AMD path is HIP/ROCm on
   gfx1151. A 6600M is RDNA2 `gfx1032`: unqualified by DwarfStar, not in the
   Makefile, and ROCm-on-Windows is not a supported target. The gfx1151 kernels
   use `__builtin_amdgcn_wmma_*`, `rocWMMA`, hipBLASLt, wave32 assumptions, and
   Strix-Halo-specific tuning; they are not portable to RDNA2 or Vulkan.
2. **Model size vs VRAM.** Qwen4-35B Q4 needs **23.56 GiB** of resident weights
   plus a **38.15 GiB** n-gram table (61.70 GiB file), and its per-token working
   set is estimated at **~5.54 GB** (`QWEN4_35B.md:184`). Qwen3.8 Q2 needs
   41.73 GiB resident + 95.37 GiB n-grams. DeepSeek/GLM/Mistral are far larger.
   DwarfStar's answer to memory pressure is **SSD streaming of routed experts**
   and n-gram rows on a large unified-memory host, not an 8 GB VRAM / host-RAM
   split. There is no partial-layer GPU/CPU execution path that would let 8 GB
   VRAM run these models.
3. **CPU-spill tier is designed but aborts.** `ds4_layer_pack.c` implements a
   monotonic-contiguous multi-tier layer placement packer (GPU0..N, then CPU),
   and `ds4_layer_pack.h` says "the CPU tier is always available". But
   `ds4.c:78509-78517` explicitly does:
   `if (has_cpu_spill) { fprintf(stderr, "CPU-spill placement detected; CPU-tier execution wiring lands in ... Aborting engine creation."); return -1; }`.
   So layer-level CPU offload is **not implemented** at `dd23541`; the packer is
   used only for GPU↔GPU placement. (This is a useful negative result: do not
   assume DwarfStar has a working hybrid CPU/GPU offload to copy.)
4. **CPU path is not a performance path.** `CONTRIBUTING.md:75-77`: "The CPU
   backend is a reference/debug path, not the production performance target."
   `AGENT.md:12`: "Keep the CPU backend CPU-only and use it only as
   reference/debug code." The CPU code has ARM NEON `#if` blocks
   (`ds4.c:405,1620,4140,4398,4895,...`) but no AVX2/AVX-512/SSE intrinsics;
   x86 relies on compiler autovectorization. So `ds4.c`'s CPU path will not
   solve inferdna2's CPU prefill/verify needs.
5. **No IQ3_XXS support.** inferdna2's Qwen4/Muse quants (IQ3_XXS, GSQ-RCO) are
   not in DwarfStar's tensor enum; only IQ2_XXS, Q2_K, Q4_K, MXFP4, Q5_K/Q6_K
   etc. The vendored CUDA MMQ has GGML type slots for IQ3_XXS but ds4's host
   never produces such tensors. You can borrow the *ideas* and the quant layout
   reference, not the loader/kernels for IQ3_XXS.

---

## 3. Architecture and implementation

### 3.1 Codebase shape

The project is not a small single file, despite early appearance. Approximate
size at `dd23541`:

| File | Lines | Bytes | Role |
|---|---:|---:|---|
| `ds4.c` | 91,409 | 4.47 MB | engine: GGUF loader, tensor table, tokenizer, CPU reference, layer placement, per-model GPU graph orchestration, sessions, KV/payload, SSD policy, sampling, speculation policy |
| `ds4_metal.m` | 52,431 | 2.69 MB | Objective-C Metal runtime, pipelines, dispatch, memory, caches |
| `ds4_cuda.cu` | 35,029 | 1.61 MB | CUDA backend/runtime |
| `ds4_server.c` | 21,689 | 955 KB | OpenAI/Anthropic-compatible HTTP server, workers, sessions |
| `ds4_agent.c` | 13,292 | 588 KB | native coding agent / TUI tool loop |
| `ds4_distributed.c` / `ds4_tp.c` | 7,916 / 3,778 | 333 KB / 169 KB | pipeline + tensor-parallel protocols |
| `ds4_eval.c` | 4,728 | 240 KB | eval harness |
| `metal/*.metal` | 35,438 | 1.7 MB | Metal kernels (28 files) |
| `rocm/*.cuh` | 33,929 | 1.6 MB | HIP/ROCm kernels (27 files) |
| `cuda/` (incl. `cuda/mmq`) | 34,097 | 1.7 MB | CUDA kernels + vendored MMQ |
| `tests/` | 86,897 | 4.5 MB | 249 files, 166 test sources (C/ObjC/CUDA/Python) |
| `gguf-tools/` | — | 173 MB | conversion, quantization, imatrix, quality testing, validation, data |

Overall ~207k lines of C, 55k ObjC, 63k CUDA `.cu`, 48k `.cuh`, 35k Metal,
26k Python (my count over `git ls-files`; includes generated data).

Model-specific graph code is in `ds4.c` behind compile-time/feature-gated
blocks (`DS4_HAS_QWEN4_GPU`, `DS4_HAS_QWEN4_METAL`, `DS4_ROCM_BUILD`, etc.;
`ds4.c:55-170`). Backend APIs are a thin C ABI in `ds4_gpu.h` (e.g.
`ds4_gpu_qwen4_*`), implemented per backend. There is no stable library API or
Python binding: the unit of use is the five executables (`ds4`, `ds4-server`,
`ds4-bench`, `ds4-eval`, `ds4-agent`). `ds4.c` is compiled CPU-only
(`-DDS4_NO_GPU`) for reference and tests, and with the appropriate GPU object
files otherwise.

### 3.2 GGUF loading and weight layout

- Custom loader/validator in `ds4.c`: mmap-backed weights (`map`, `size`),
  tensor table with absolute offsets, strict per-model layout checks
  (`weights_validate_qwen4_layout`, `tensor_expect_*`, `config_expect_u32`
  around `ds4.c:7855-7935, 6099-6230`), fixed implementation constants
  validated against GGUF metadata.
- Model-specific layouts are deliberately non-generic:
  - Qwen `qwen4exp`: `per_layer_token_embd.weight` n-gram table must be the
    **last** language tensor, **page-aligned to 16 KiB** and followed by the
    vision encoder in the single-file release; the engine rejects/re-packs
    other orders (`ds4.c:3152-3174`, `3258-3291`; `QWEN4_35B.md:64-66`).
    `qwen4_pack.py` / `qwen4_native_ngrams.py` enforce this. Down projections
    for Qwen3.8 Q2 are padded 640→768 in the file; MTP weights are in the main
    GGUF; the vision encoder is appended to the same file for Qwen4-35B.
  - DeepSeek V4.1: Engram tables are disk-only, page-aligned; Q2/Q4 use
    calibrated routed experts; MXFP4 preserves released experts.
  - Loader calls `mlock`-ish "non-routed weights locked" and `mmap` prefetch
    helpers (`ds4.c:2990`, `model_prefetch_cpu_mapping`).
- `ds4` reads just the requested parts when streaming: routed experts via
  `pread` from the GGUF file (Metal SSD path; `m5_ssd_*` functions at
  `ds4.c:74787+`; CUDA variants), n-gram/Engram rows via a separate
  uncached fd (`ds4_engram.h`, `ds4.c:61570+`). `O_DIRECT` tried on Linux,
  buffered fallback.

### 3.3 Model architectures

#### DeepSeek V4/V4.1 (what DwarfStar was built for)

`MODEL_CARD.md:23-72`: DeepSeek-V4 Flash 284B/13B, PRO 1.6T/49B, 1M context,
43 layers. Hybrid **CSA + HCA** compressed attention: raw sliding-window KV for
the latest 128 tokens; from layer 2 onward, even layers have ratio-4 compressed
KV + indexer (64 heads × 128 dim, top-k 512 compressed rows), odd layers have
ratio-128 compressed KV with no indexer. Also mHC (Sinkhorn-constrained
hyper-connections). `ds4` implements this in `ds4.c` (DeepSeek graph) with
`M5`-specific kernels (`metal/moe.metal`, `metal/dsv4_*.metal`,
`metal/flash_attn.metal`), and on CUDA/ROCm for selected configurations.
V4.1 adds its own graph, DSpark support file, FFN steering, and disk-only
Engram tables (2 layers × 4-gram × 8 heads × 24 columns × 256 dim, 264-byte
rows = E4M3 payload + E8M0 scales; `ds4_engram.h`).

Relevance to inferdna2: only as background for compressed-KV/indexer ideas and
mHC; Muse is not a DeepSeek model, and DSpark is a separate support GGUF
mechanism.

#### Qwen4 (`qwen4exp`): Qwen4-35B-A3B and Qwen3.8 Flash Next

`ds4.c:810-888` is the clean authoritative config. Qwen3.8 and Qwen4-35B share
one family; the 35B is smaller.

| Property | Qwen3.8 Flash Next (`DS4_SHAPE_QWEN4_EXP`) | Qwen4-35B-A3B (`DS4_SHAPE_QWEN4_35B`) |
|---|---|---|
| Total layers incl. MTP | 49 (48 trunk + 1 MTP) | **41 (40 trunk + 1 MTP)** |
| Layer pattern | 3 GDN + 1 gated GQA (QSA indexer), repeating | same: **30 GDN + 10 attention + 1 MTP** |
| `n_embd` / vocab | 2560 / 248,320 | **2048 / 248,320** |
| Q heads / KV heads / head dim / value dim / rot | 24 / 2 / 256 / 256 / 64 | **16 / 2 / 256 / 256 / 64** |
| Experts | 512, top-10, 1 shared, ff 640 | **256, top-8, 1 shared, ff 512** |
| Indexer | 4 heads × 128, top-k 2048 | **4 heads × 128, top-k 2048** |
| Hyper-connections | 4 streams, low-rank 320 | **4 streams, low-rank 256** |
| GDN (linear attention) | 16 k-heads, 48 v-heads, 128 dim, conv 4 | **16 k-heads, 32 v-heads, 128 dim, conv 4** |
| PLE n-gram layer | layer 1; 3-gram; 8 heads/ngram (16 heads); dim 160; conv 4 | **layer 1; 3-gram; 16 heads; dim 128; conv 4** |
| RoPE base / orig ctx | 1e7 / 262,144 | 1e7 / 1,048,576 |
| Vocab/EOS | 248,320 / 248,044 | same |

QSA/blocks: attention layers run **QSA with ratio 4**: 4-token blocks; block
key = mean of 4 raw indexer keys, then RMSNorm + RoPE; score per block =
Σ over 4 indexer heads of `ReLU(q_h · k_block)`; select top-k (2048 tokens =
512 blocks) + incomplete tail (`qwen4_ref_select`, `ds4.c:72789-72853`;
`ds4.c:7883-7898` validates `compress_ratios` = 0 for GDN, 4 for attention/MTP).
K/V cache is f16; raw indexer keys are f32; block keys are f16.

**Qwen4-35B MTP layer (high relevance):**
- Predictor input (`qwen4_graph_mtp_input`, `ds4.c:63617-63660`; `mtp_stage`
  and `mtp_combine` in `rocm/ds4_rocm_qwen4.cuh:1518-1540`): per row,
  - row 0: `[norm(next_token_embedding) * nextn_enorm, 0]` (2E);
  - rows 1..hc: `[0, norm(trunk_stream_s) * nextn_hnorm_s]` (2E each);
  - one shared `nextn_eh_proj` (2E×E) per row, then per HC stream
    `R_s = proj_e + proj_s` (so every stream gets embedding + its trunk
    stream contribution);
  - predictor = one attention layer + one MoE layer using the standard Qwen
    layer path; final head uses `nextn_hc_head_norm/down/up` (low-rank HC
    mix, no inject) → output head; draft can run on GPU argmax over a subset
    of head rows (`qwen4_graph_mtp_steps`, `ds4.c:63729-63790`).
- **MTP prefill is cache-only for history:** `qwen4_graph_mtp_cache_steps`
  (`ds4.c:63662-63686`) computes predictor input + only the predictor's
  attention K/V + indexer keys (`qwen4_graph_attention_cache(..., cache_only=true)`)
  and skips attention output, MoE and vocabulary head. It reuses existing draft
  scratch and **never streams predictor experts** during prefill. The last
  hidden row of a chunk is retained (`mtp_tail_R`) until the next real token
  is known, so predictor KV can be completed exactly at the boundary.
- `DS4_QWEN4_MTP_PREFILL` policy (`auto`/`on`/`off`): default only prepares
  historical predictor cache with SSD streaming; resident `auto` skips it and
  zeroes cache rows (cold prefix; zero keys still participate in attention; may
  reduce draft acceptance); `on` prepares it for resident too (costs prefill
  time, improves acceptance). `off`/`auto` still draft and verify.
- **Verify cycle** (`ds4_session_qwen4_spec_cycle`, `ds4.c:83494+`): evaluates
  first token + up to 2 drafts in one **2- or 3-row** pass. A 3-row verify sets
  `verify_rows_exact`, splitting attention into 2/1-row sub-batches and HC
  gate/mix into 2-row pair + 1-row kernels so each row's rounding matches
  T≤2 (and thus single-token) arithmetic as closely as possible.
  - Rollback uses **state snapshots taken inside the kernels** at row 0 and
    row 1 (`snap_lin_state`, `snap_lin_hist`, `snap_ple_hist`, positions;
    `snap_state`/`snap2_state` in `metal/qwen4.metal`), so a rejected draft
    restores state instead of replaying the prefix. A third pre-verify
    snapshot (`snap0`) exists for sampling-mode-boundary rewinds (exact
    sampling tool syntax), avoiding a full replay of the kept context.
  - Attention KV is not snapshotted (position-addressed; overwritten on
    replay/replacement).
- **Depth policy** (`qwen4_spec_depth`, `ds4.c:83460-83492`): default depth 2;
  depth 3 is a chained second draft conditioned on the first draft's own
  stream; engages only on a perfect recent 8-bit window of first-draft
  acceptances (8/8, ≥8 cycles, no `reject2` streak), disengages when the
  window drops below 6/8 or after 2 consecutive second-draft rejections.
  `DS4_QWEN4_MTP_DEPTH=2|3` forces a depth; `DS4_QWEN4_NO_MTP_BATCH` forces
  depth 2 / non-batched.
- **Draft vocabulary restriction** (`qwen4_draft_prefix` / `qwen4_mtp_draft_head_load`,
  `ds4.c:83440-83458, 62428-62478`): normally scores only the first **98,304**
  vocab rows for the draft when the last 32 tokens are mostly within that range
  (>=2 outside → full vocab; chat delimiters ignored). Since the Qwen4 output
  head is ~1.02 GB, this saves ~600 MB of weight read per draft. The target
  verify always evaluates all 248,320 tokens. A corpus-specific ranked vocab
  file (`DS4_QWEN4_MTP_DRAFT_VOCAB`, "MTPLX FR-Spec idea") can upload a gathered
  copy of selected output rows and map the argmax back. Draft argmax is done on
  GPU (`gpu_argmax`), so only 4 bytes come back.
- **Sampling/acceptance:** at temperature 0, greedy drafts are compared with the
  target argmax. For Qwen4-35B at temp>0, default `match_sample` (when
  `--mtp-exact-sampling`/exact mode): the target's **actual sample** is drawn
  at the verify position; the draft is accepted iff it equals that sample,
  otherwise the sampled token is used as the next token (no extra draw). This
  preserves the target distribution exactly with one target sample per cycle.
  Qwen3.8 / other models have an exact point-mass/ratio fallback
  (`speculative_point_accept`/`replacement`). There is also an opportunistic
  non-exact mode for DSpark and a `--quality`/`--dspark-strict` mode that
  disables speculation for exact baseline comparisons.
- **MTP impact on quality/behavior:** QWEN4_AGENT_QA found a real case where
  batched verify changed expert ranking: experts 23 and 253 differed by ~2.4e-6
  at one position; 43 of 3,640 expert sets differed across positions, leading
  to a different greedy continuation at token 92 on ROCm. This is documented as
  a reproducible finding, not hidden; they recommend matched teacher-forced
  checks and distinct "exact" modes.

#### GLM and Mistral (brief)

- GLM (KDA recurrent + sparse DSA attention + hyper-connections + MTP): similar
  patterns (mHC, KDA, indexer); `glm53` in `ds4.c`, `rocm/ds4_rocm_glm.cuh`,
  `metal/*`. Not directly relevant to Muse/Qwen beyond mHC/KDA/indexer.
- Mistral 5 (Nano 95B/A7B, Flash 422B/A24B): GDP/NoPE MQA + latent-shortcut
  MoE + MXFP4; has a documented quality/perplexity study (`docs/MISTRAL5.md`)
  and an MXFP4 half-LUT path. Native MXFP4 experts on Metal/CUDA/ROCm.

### 3.4 Tokenizer, sampling, API surface

- Tokenizer is in `ds4.c` with generated Unicode class data
  (`ds4_qwen4_unicode.inc`, 53 KB); tests compare tokenizer output against
  official token IDs (`tests/test_qwen4_35b_tokenizer.py`, 5,025 IDs across 12
  cases, 1,495 encoded strings, 32 chat renders). No third-party tokenizer
  library.
- Sampling in C on host: temperature, top-k, top-p, min-p, presence penalty,
  repetition penalty; OpenAI-ish parameter mapping; Qwen4 mode defaults
  (thinking temp 1.0/top-p 0.95/top-k 20; non-thinking 0.7/0.8/20/presence
  1.5). GPU argmax/top-k helpers exist for draft/verify; final sampling is
  host.
- Executables: `ds4` CLI (interactive REPL, `/help`, `/read`, `/ctx`, `/save`,
  `/list`, `/switch`, `/del`, `/strip`), `ds4-agent` (native tool-loop coding
  agent; native model tool formats; session logs `~/.ds4/chatlogs/`; KV
  sessions `~/.ds4/kvcache`), `ds4-server` (HTTP: `/v1/models`,
  `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages`;
  SSE streaming; tools; multiple sessions via `--batched-session`; disk KV
  checkpoints; `--trace`), `ds4-bench`, `ds4-eval`.
- `docs/SERVER.md`: batched sessions are native only for selected Metal/CUDA
  layouts; many cases fall back to ordered per-request execution. Disk KV
  payloads include caches and recurrent state (`ds4_kvstore.c`,
  `ds4_kvstore.h`; Qwen payload versioning; `~444 MB` example checkpoint in
  `QWEN4_AGENT_QA.md:68`), `/strip` removes large KV payload while keeping
  text; session snapshots are stored by content hash.

### 3.5 Memory management and offload

- **Host/weights:** mmap-backed; non-routed weights may be locked; no eager
  copy of the whole GGUF on Metal.
- **GPU memory:** backend tensors allocated in an arena/workspace; scratch
  shared across sessions where the engine serializes sessions
  (`ds4_qwen4_gpu_graph` scratch fields `ds4.c:61806-61813`); per-session
  caches/state/recurrent histories stay private. `ds4_layer_pack` does
  monotonic-contiguous placement across multiple GPUs by per-GPU budget
  (embedding + layers + output head), with a CPU spill that currently aborts.
- **SSD streaming** (`docs/SSD_STREAMING.md`, `docs/QWEN38_FLASH_NEXT.md:35-61`):
  - bounded cache of routed experts; missing experts read from the GGUF with
    `pread` (O_DIRECT when possible); hotlist/profile-driven seeding,
    LRU/eviction with "retain hot" rules, popularity preload; per-layer
    read-ahead of next layer's likely experts; overlapping expert reads with
    shared-expert and cached-expert compute; progressive dispatch when gate/up
    arrive; temporary staging when a batch needs more experts than the cache;
    full-layer fallback when staging is unsupported.
  - Qwen4 SSD: Metal only; `--ssd-streaming-cache-experts` (byte budget or
    dynamic slot count); Qwen fills cache on demand (no popularity preload);
    predictor experts are not streamed during cache-only prefill.
  - CUDA: prefill reads selected experts in file order and combines adjacent
    reads; single-token decode uses the original order; shared expert runs on
    a separate CUDA stream while CPU reads missing experts (Spark).
  - n-gram/Engram tables are read from disk in all modes (never mapped as a
    resident table), including DeepSeek V4.1 Engram (189 GiB) and Qwen PLE
    (38.15/95.37 GiB). Rows are read by `pread`, sorted by row id to dedup
    adjacent identical rows, with **16 parallel readers** (up to 64 GCD readers
    on macOS), request lists capped at 8192×16 IDs; a prefetch thread reads the
    next prompt chunk while the GPU runs the current one.
- **KV / recurrent state:** DeepSeek compressed CSA/HCA caches; Qwen per-layer
  GDN state `[Hv][D][D]` + conv history, attention f16 K/V + raw indexer f32
  keys + f16 block keys, PLE conv history; snapshots for MTP rollback and
  sampling rewind; disk KV payloads store all of it (per-layer serialization,
  `ds4.c:67600+`).
- **Power control:** `--power` (DeepSeek) and `--power 100` requirement for some
  models; not relevant to 6600M.

---

## 4. Qwen4-35B-A3B: the directly relevant model path

### 4.1 What DwarfStar implements

`docs/QWEN4_35B.md` + `docs/QWEN38_FLASH_NEXT.md` + `ds4.c`:

- Same `qwen4exp` graph as Qwen3.8 (see §3.3); 40 trunk layers = 30 GDN + 10
  gated GQA/QSA attention, + 1 MTP attention layer; 4 HC streams; PLE n-gram
  layer at trunk index 1; 8/256 MoE + 1 shared.
- **GDN kernel** (`metal/qwen4.metal:802-860`): sequential gated delta scan;
  one simdgroup per `(v-head, dv)` state row; lane `j` owns `S[dk]` slice in
  registers for the whole token loop; per token: `S *= g; u = S k; delta =
  beta (v-u); S += k delta; o = S q`; value head h reads key head
  `h % n_k_head` (tiled GGUF layout). Variants: `gdn_scan_r4` (one simdgroup
  per 4 consecutive dv rows; loads k/q/g/beta once; 8 reductions overlap);
  `gdn_scan_rows` / `rows2` pack multiple batch rows/sessions into one
  dispatch (per-session state addresses; snapshot after first token for MTP
  verify). Snapshot support inside the scan at `snap_tok`/`snap2_tok`.
- **Conv stream**: causal depthwise conv over token axis with K-1 history,
  optionally SiLU'd; one thread per channel over tokens sequentially; row
  variants for decode batching; snapshots of history for MTP.
- **QSA attention**: prepare q/k/v with RoPE + L2 norm + gate; store K/V f16,
  raw indexer key f32; block key per 4 tokens (mean → RMSNorm → RoPE) in f16;
  indexer score vectorized with query staged in threadgroup, half4 key loads,
  head sum of ReLU; `tile_max` per 8 blocks for a radix select (fallback
  argsort `DS4_QWEN4_NO_IDX_SELECT=1`); prefill has a matrix-unit scorer
  (`16 tokens × 64 blocks`) with both operands staged as half, 4 heads summed
  per token; attention decode is split-K (64 splits) with a merge; batched row
  kernels read per-row cache tables.
- **mHC (`qwen4_ref_hc_mix`, `ds4.c:72603-72633`)**: grouped RMSNorm per
  stream → `xn`; low-rank `down(E→rank)` → `silu(lo/hc)` → `up(rank→E)` →
  `gate`; `mixed[d] = mean_s sigmoid(gate[s,d]) * xn[s,d]`; a separate
  `inject` projection gives `inj[s] = 2*sigmoid(inj[s]/hc)`, used to scatter
  block output back: `R[s] += inj[s]*out` (`qwen4_ref_hc_combine`). This is the
  Qwen "mHC" shape, not DeepSeek's Sinkhorn mHC. Metal kernels:
  `hc_norm`, `hc_gate_mix`, `hc_gate_mix_f16_pf`/`_reuse`/`_pair`,
  `hc_combine`; prefill uses the low-rank GEMM path above T>8 when up is not
  Q8_0; T=3 verify splits into a 2-row pair + 1-row kernel for rounding parity.
- **PLE n-gram layer** (`qwen4_ple_step`, `ds4.c:72642-72664`): per token,
  16 rows (2-gram: 8 heads, 3-gram: 8 heads); hash =
  `XOR_j token_j * multiplier_j` per n-gram length, then `% head_vocab[h] +
  head_offset[h]`; history is newest-first and cut at EOS; rows are 128-dim
  BF16 = 256 B each (4 KiB/token). The 16 rows are concatenated to `E=2048`
  and go through `ple_key`/`ple_value` projections → grouped RMSNorm →
  sigmoid+sqrt-magnitude gate (`g = sigmoid(sign(g)*sqrt(|g|))`) → dilated
  depthwise conv (kernel 4, dilation 3) → add into HC streams. The table is
  **38.15 GiB**, last tensor, page-aligned, read on demand; `--ngrams-in-ram`
  is optional. Disk reads: sort by row, dedup identical rows, parallel
  `pread`s; prefetch next chunk; on macOS single-token decode overlaps PLE
  reads with layer 0.
- **MoE** (`ds4.c:62810-63020`): router + shared-gate logit; softmax top-k by
  probability (ties lower index), renormalized; shared expert contribution
  weighted by `sigmoid(shared_gate)`; HC injection/reduce. Dispatch:
  - `T > mm_min` → tiled expert GEMM (Metal `mm_min=64`; CUDA/ROCm `mm_min=8`
    for non-BF16, 64 for BF16); shared expert as dense GEMM (`T > 8` on Metal);
  - else per-token/per-slot row kernels; decode batch with `shared_dense` uses
    dense shared GEMM; single token/verify keeps shared as an extra slot;
  - Metal grouped kernels when shared dense and experts are Q4_K gate/up and
    MXFP4 down (or Qwen4-35B all-Q4_K at `T <= mm_min`): read each expert once
    per 4 rows that chose it instead of once per row;
  - single-token Q2_K down can fuse weighted reduce (`moe_down_reduce`).
  - `DS4_QWEN4_MOE_PROFILE`, `DS4_QWEN4_NO_GROUP`, `DS4_QWEN4_NO_DOWN_REDUCE`
    are diagnostic toggles.
- **Prefill/draft graph:** one command batch per forward; token embeddings
  from mapped weights; n-gram rows via `pread` before batch; `DS4_QWEN4_TIMING`
  per-stage GPU timing; `DS4_QWEN4_FLUSH_LAYER` to flush/stage overlap.

### 4.2 Measured performance (all self-reported)

From `docs/QWEN4_35B.md:105-123` and README (greedy decode, 96 new tokens,
start of *I promessi sposi* prompt, routed experts resident, n-grams on warm
OS page cache; medians of 2–3 runs):

| Machine | Prefill 128 | 512 | 2,048 | 8,192 | 16,384 | Generate | `--mtp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| M5 Max (40 GPU cores, Metal) | 915 | 1,647 | 1,906 | 1,832 | 1,780 | 69.2 | 79.3 |
| DGX Spark (CUDA) | 983 | 1,879 | 2,330 | 2,300 | 2,233 | 35.7 | 40.5 |
| Gorgon Halo (Radeon 8065S, ROCm) | 630 | 1,177 | 1,428 | 1,445 | 1,374 | 25.5 | 30.1 |

C prompt (*Write a complete C hash table...*), 1,024 tokens, MTP gain
(`QWEN4_35B.md` / README): Mac 71→105 t/s; Spark 36→50; Gorgon 26→38.

Per-token traffic model (`QWEN4_35B.md:184`): active trunk/output projections
~5.25 GB; vocab projection 1.02 GB; 8 selected experts ~0.57 GB across the
trunk; at 8K context, state + KV reads ~0.13 + 0.17 GB → **~5.54 GB/token**.
Bandwidth comparison (`QWEN4_35B.md:186-192`): M5 Max 614 GB/s peak / 556 GB/s
1 GiB read → 111 t/s at peak, 100 t/s at measured; DGX Spark 273/240 → 49/43;
Gorgon 273/251 → 49/45. Actuals 69.2/35.7/25.5 are ~60–70% of the
measured-read estimate.

Qwen3.8 Q2/Q4 on Strix Halo ROCm (`QWEN38_FLASH_NEXT.md:272-280`): Q2 480 t/s
prefill / 21.5 decode at 0 history, 413/21.2 at 32K; Q4 364/20.0, 324/19.7.
MTP on two coding prompts: Q2 21.5–21.8 → 23.9–24.9; Q4 20.2–20.4 → 22.4–23.1.
So MTP gains here are ~+10–15%, much smaller than the 35B C-prompt numbers.

### 4.3 Quality validation for Qwen4 quant (worth mirroring)

`docs/QWEN4_35B.md:82-101`:
- Q4 build: 123 Q4_K tensors across 41 layers; calibration 217,088 tokens in
  424 windows of 512; 31,458 of 31,488 expert projections observed, rest via
  weight-energy fallback; all 46,764,858,880 payload bytes in 789 untouched
  language tensors compared against BF16 and matched exactly.
- Down-projection relative L2: Q4_K 7.1–7.4%, MXFP4 11.6–11.9% on 12 experts;
  median 7.37/7.34/7.32% for gate/up/down.
- Held-out ppl: Italian prose BF16 22.0588 vs Q4_K 21.6487; C source 1.5604 vs
  1.5767. Nine teacher-forced cases: same top token 42/45; mean KL 0.0794.
- Backend parity: native Metal/CUDA/ROCm vs llama.cpp: 42/45 BF16, 43/45 Q4_K
  top-token agreement; n-grams disk vs RAM bit-identical logits; identifier
  retrieval at 276/4,736/15,136 tokens.
- Tokenizer: all 248,320 decoded IDs, 1,495 encoded strings, 32 chat renders.
- Agent QA (`docs/QWEN4_AGENT_QA.md`): 4-request coding sessions, independent
  graders; candid notes on failures; MTP/verify rounding divergence case.

---

## 5. Speculative decoding: DSpark and MTP

`docs/SPECULATIVE_DECODING.md` + `QA_BEFORE_RELEASES.md` + code:

- **DSpark** (DeepSeek V4/V4.1): separate support GGUF (e.g., 8.04 GiB for
  V4.1), up to 5 future tokens; drafter has 3 stages, feature capture from
  target hidden states, a **Markov head**, confidence pruning
  (`--dspark-confidence`, defaults 0.4 single-Spark Q2, off for two-Spark
  MXFP4, 0.7 Strix coding), seed batching, scheduler that can pause drafting
  after poor acceptance (32 cycles) or bypass entirely when unproductive.
  Strix Halo gfx1151 scheduler (ROCM 10.0): probes 4 speculative cycles and
  requires an average of 4 accepted tokens/cycle; below that, bypass for the
  rest of the request; measured low-acceptance overhead ~1.1% (15.40 vs 15.57
  t/s ordinary) while 100%-acceptance 16K ran 25.71/26.77 t/s
  (`speed-bench/gfx1151-prefill-results.md:45-56`). A "unpredictable prose"
  Spark case is slower with DSpark (18.81 vs 19.53 t/s) — the project reports
  this openly (`QA_BEFORE_RELEASES.md:1338-1347`).
- **Qwen MTP** (in main GGUF, no second file): `--mtp` opt-in; described in
  §3.3. Default opportunistic at temp 0 / Qwen4 match-sample at temp>0;
  `--mtp-exact-sampling` for exact; `--quality`/`--dspark-strict` to disable
  speculation for comparison.
- **MTP design constants** (`docs/QWEN38_FLASH_NEXT.md` / `SPECULATIVE_DECODING`):
  predictor usually scores 98,304/248,320 vocab rows; target checks all;
  2-row default, 3-row adaptive; cache-only predictor prefill; 40 KiB/row
  retained final row (Qwen3.8: 4 streams × 2560 f32; Qwen4-35B: 32 KiB/row)
  and at most ~160 KiB for three verifier snapshots; snapshot restore instead
  of replay; pre-verify snapshot for sampling-mode rewind.
- **DSpark/MTP QA guidance** (`QA_BEFORE_RELEASES.md:1304-1307, 1385-1404`):
  keep generated text + draft acceptance stats; repetition loops can inflate
  throughput; "a faster bad answer is not a win"; use matched teacher-forced
  ordinary decode to separate continuation/acceptance from kernel cost; test
  code and prose; 256 generated tokens; sweep 2K/4K/8K/16K; record ordinary,
  old drafter, new drafter separately.
- **DFlash naming:** in-tree comments use "DFlash" for the target-verified
  block in the opportunistic DSpark path (`ds4.c:40536, 95634-95640`;
  `QA_BEFORE_RELEASES.md:281-288`); there is no separate DFlash model. This is
  not the same thing as inferdna2's DFlash2; only the scheduler/verification
  policy ideas transfer.

---

## 6. Other performance work and what drives it

### 6.1 Qwen Q4_K raw-load register reuse (`docs/QWEN38_Q4_REGISTER_REUSE.md`)

- Change (`e73e516`, 2026-10-09): in Metal NAX gate/up and down lookahead
  loops, retain the Q4_K header (16 B per 256 weights) across the 8 groups and
  the quant words across a low/high nibble pair; initial loads and non-Q4
  loaders unchanged; dequantizer, arithmetic order, barriers, geometry
  unchanged.
- Measured on M5 Max 128 GB (Qwen3.8 Q4 resident, 8192 chunks, 16K prefill):
  **+2.376%** text and **+2.274%** C-source prefill; ordinary decode −0.061%
  and −0.622%. ABBA/BAAB blocks; geometric mean of block ratios; conditional
  95% block-bootstrap interval; A/A block false −1.83%; 6–7% first-to-last
  drift disclosed; cold-process excluded. 24 warmed runs matched full
  frontier logits; 87,492,020 output bytes byte-compared in focused fixture;
  3,107/3,642 token reference checks.
- The ROCm `matrix_q4_register` (`rocm/ds4_rocm_qwen4.cuh:901-985`) is a
  related design: each wave holds one tile of Q4_K weights in registers; two
  half-waves read complementary halves of each 32-byte code group; **a gate row
  and its matching up row occupy the same matrix fragment**; dequant to FP16
  then WMMA 16×16×16 with FP32 accum; header retained within a 256 block.

### 6.2 MXFP4 half-LUT / half-scale (`metal/moe.metal:2433-2505`, `generate_mxfp4_half_lut.py`, `docs/QWEN38_FLASH_NEXT.md:102-128`)

- E8M0 is a pure power of two and E2M1 magnitudes are exact in binary16, so
  for exponents 103..142 the product `half(E8M0)*half(E2M1)` equals the
  correctly rounded half of the float product. A 16-entry half table (32 B)
  replaces a 64 B float table and per-element f32→f16 narrowing; E8M0=0xff
  (inf/NaN) and out-of-band exponents use the original arithmetic.
- A 4096-entry `ushort` table (`[256][16]`, index = exponent<<4 | code) is
  generated by `generate_mxfp4_half_lut.py` with SHA-256 validation and used
  by `dequantize_mxfp4_half_lut`; tests compare all 4096 pairs.
- Results: gate/up+down time 70.65→66.31 ms (32 experts) and 81.57→77.34 ms
  (256 experts), −6.1%/−5.2%; two-token down rows 176.62→150.70 µs (Q8 shared)
  and 216.20→188.48 µs (MXFP4 shared). All bit-identical.
- Also `docs/QWEN38_FLASH_NEXT.md:102`: each 16-value half-block decoded with
  one exponent read and packed byte loads.

### 6.3 AMD gfx1151 / ROCm prefill (`speed-bench/gfx1151-prefill-results.md`)

DeepSeek V4 Flash pure prefill, 2K increments, 4K context: clean 187.26 t/s →
tuned 231.91 (2K) / 292.86 (warm 4K) = **+56.4%**, with frontier logits
byte-identical. Retained changes: tuned x64/y64 IQ2 MMQ gate/up bounded per
expert by input token count; shape-specific wave32 rocWMMA kernels for hot Q8
and F16 projections; 32-head/80-key rocWMMA attention tiles with vectorized
F32→F16 staging + specialized attention-output B projection; vectorized Q8
activation staging; stage each Q2_K weight block once per 256-value K slab.
Also notes a compact IQ2 worklist was removed after a GPU memory fault.

### 6.4 Other reported numbers

- DeepSeek V4 Flash Q2 (`docs/PERFORMANCE.md`): M5 Max 790.18 t/s prefill /
  39.35 decode at 2K; 398.50 / 27.64 at 64K. DGX Spark 825.76 / 18.05 at 2K;
  822.98 / 13.84 at 64K. The 1M-context compressed KV is what makes long
  decode possible at all.
- Qwen3.8 Q4 SSD K32 (`speed-bench/qwen38-m1-q4-k32.md`): controlled 8-run
  comparison +4.65% prefill, −0.21% decode, 166.14 GiB requested expert reads
  on the long prompt; 1,908 cached experts (4.82 GiB); half shadows + Q8
  scratch; 331M exact FP32 + 121M half comparisons.
- M1 Max 32 GB SSD streaming: 8.25→8.44 t/s decode (+2.3%) with compact split
  schedule; Q4 SSD 6.07→6.42 (+5.8%); both explicitly "observed, not
  guaranteed".
- 8×L40S multi-user: ~126 t/s aggregate with 16 sessions; multi-GPU TP and
  pipeline across 2 Macs/Sparks documented (`docs/DISTRIBUTED.md`).
- `--power` trades throughput for lower GPU duty cycle (DeepSeek only).

### 6.5 What actually drives the results

From the docs/code, the large wins come from, in order: (a) model/quant
specialization and memory traffic reduction (IQ2_XXS/Q2_K, MXFP4, disk-only
n-grams, compressed KV); (b) SSD read overlap + expert cache + progressive
dispatch on huge models; (c) MTP/speculation; (d) batching/grouping shared and
routed MoE work; (e) kernel micro-optimization (Q4_K reuse, MXFP4 half path,
paired gate/up, half-precision WMMA/NAX). On a 100 GB/s RDNA2 card, (a)–(d)
are the only interventions with big leverage; (e) is a few percent.

---

## 7. Transferable ideas for inferdna2 (RX 6600M / 8 GB / Windows / Rust-Vulkan)

Ordered by expected value for the current work (Muse hybrid + Qwen4 MTP).

### 7.1 Qwen4-35B MTP blueprint (highest priority)

DwarfStar's Qwen4 MTP is a working, tested reference for the same
architecture. Adopt the design, not the code:

1. **Build the predictor cache during prefill without running the predictor's
   expensive parts.** Project trunk hidden states + next-token embedding into
   the MTP layer's K/V (+ indexer keys); skip predictor attention output, MoE,
   and vocabulary head. Cache the last chunk's hidden row until the next token
   is known. This makes MTP prefill cheap enough to run even on an 8 GB card
   (the predictor MoE never streams). (`ds4.c:63662-63686`; `SPECULATIVE_DECODING.md:143-157`.)
2. **Snapshot recurrent state instead of replaying.** For Qwen4 the mutable
   state is GDN `[Hv][D][D]` + conv histories + PLE history + position; K/V is
   position-addressed and does not need copying. Snapshot after row 0 (and row
   1 for 3-row verify) *inside* the kernels during verify; on rejection
   restore, not replay. Keep an extra pre-verify snapshot for sampler-boundary
   rewinds. For 8 GB, consider host-RAM snapshots (per Qwen4-35B: 30 GDN
   layers × 32×128×128 f32 ≈ 60 MiB per snapshot set; 3 sets ≈ 180 MiB) or
   allocate lazily only when MTP is on. (`ds4.c:83670-83726`, `63103-63121`,
   `61786-61800`; `metal/qwen4.metal:791-800, 863-927`.)
3. **Use a 2-row default verify, add 3-row only adaptively.** Depth 3 is a
   *chained* second draft conditioned on the first draft's stream; engage on
   8/8 recent first-draft accepts + ≥8 cycles + no second-draft rejection
   streak; disengage at <6/8 or 2 reject2s. For 8 GB, depth 2 + snapshot is
   likely the sweet spot; depth 3 doubles the verify pass and adds a snapshot
   set. (`ds4.c:83460-83492`.)
4. **Restrict draft vocabulary / head work.** Score only a subset of output
   rows for the draft (DwarfStar: first 98,304 of 248,320 when recent tokens
   are in-range; full head on 2+ out-of-range among last 32, ignoring chat
   delimiters), and do argmax on GPU so only 4 bytes return. On an 8 GB card
   with a 1.02 GB BF16 output head this is a large per-draft saving; even with
   IQ3_XXS/Q4_K heads, avoid reading all logits back. A per-corpus ranked
   subset file (`DS4_QWEN4_MTP_DRAFT_VOCAB`) is a useful optional optimization.
   (`ds4.c:62428-62478, 83440-83458`.)
5. **Exact sampling policy.** At temp>0, Qwen4-35B uses "match-sample": draw
   the target sample at the verify position; accept draft iff it equals the
   sample; otherwise use the sampled token (no extra draw). This is exactly
   distribution-preserving and cheap to implement; no ratio math required. At
   temp 0, compare argmax. Offer a strict/quality mode that disables
   speculation for baseline comparisons. (`ds4.c:83537-83726`.)
6. **Keep verify arithmetic identical to single-token arithmetic where it
   matters.** DwarfStar splits 3-row attention into 2+1 and HC gate/mix into
   2-row pair + 1-row so each row matches T≤2 rounding. Even so, batched verify
   can flip near-tie expert rankings (documented: 43/3,640 expert sets, 2.4e-6
   margin). For inferdna2: decide explicitly whether accepted tokens' state
   may differ from single-token decode; test greedy continuations against
   single-token decode on code + prose; add a "verify rows exact" mode.
   (`QWEN4_AGENT_QA.md:72-80`; `ds4.c:62519-62529, 83594-83598`.)
7. **Adaptive probe/bypass scheduler.** DwarfStar's gfx1151 DSpark scheduler
   probes 4 cycles, requires average ≥4 accepted tokens/cycle, else bypasses
   speculation for the request (1.1% overhead at low acceptance, 25.71→26.77 at
   high). The same paper design fits DFlash2 + prompt lookup: measure recent
   acceptance before paying another draft; reset on new prompt. (`gfx1151-prefill-results.md:45-56`; `QA_BEFORE_RELEASES.md:1391-1396`.)
8. **MTP prefill policy knob.** `auto/on/off` mapping for resident vs streamed:
   with a 2-shard IQ3_XXS model on 8 GB, prefill-time predictor cache
   preparation may cost more than it saves; make it a switch and measure total
   wall time on long prompts, not just per-token decode.

### 7.2 QSA / attention

- DwarfStar's QSA recipe (exact constants for Qwen4-35B): ratio 4, 4 indexer
  heads × 128, top-k 2048 tokens = 512 blocks; block key = mean of 4 raw
  indexer keys → RMSNorm → RoPE at block start; score = Σ_h ReLU(q_h · k);
  select top blocks + incomplete tail; attend over the selected token rows.
  (`ds4.c:72789-72853`, `72789-72853`; `metal/qwen4.metal:1695-1779`.)
- Transferable kernel/algorithm ideas:
  - store raw indexer keys FP32, block keys **f16**, score block keys via
    `half4` loads with query staged once in shared/threadgroup memory; keep
    the dot accumulation in index order so vectorization does not change sums
    (they explicitly claim bit-identity for the vec row kernel);
  - compute a per-8-block `tile_max` key and do radix-select top-k (fallback
    argsort via env); for prefill use a matrix-unit / tiled scorer
    (16 tokens × 64 blocks) summing the 4 ReLU'd heads per token; for decode
    and verify rows use a per-row table of cache pointers (so batched sessions
    work);
  - split-K attention decode (64 splits + merge) and `rows` kernels for
    batched verify (shared dispatch, per-row cache tables);
  - QSA's ratio-4 block selection means KV for attention layers needs only
    f16 K/V plus f32 raw indexer keys plus f16 block keys. On 8 GB, estimate
    per-layer cache cost and gate `ctx`/batch accordingly (DwarfStar uses a
    native 262144 ctx and YaRN factor 2/4 beyond; not relevant to 8 GB).

### 7.3 GDN

- One subgroup per `(v-head, dv)` state row; state slice in registers across
  the token loop; online delta rule. r4 variant shares q/k/g/beta loads across
  4 dv rows; "rows" variant batches multiple sessions/verify rows into one
  dispatch because 16 short dispatches don't reach steady state. For Vulkan,
  this is a natural fit: persistent state in registers/workgroup, token loop
  inside the shader; snapshot writes at chosen token indices.
- Key arithmetic detail: `g = exp(ssm_a * softplus(a + dt_bias))`,
  `beta = sigmoid(b)`; L2-normalize q/k (q scaled by 1/sqrt(D)); value heads
  tile k-heads (`h % n_k_head`). Convolution history K-1 raw qkv rows, causal
  depthwise conv over tokens. (`metal/qwen4.metal:558-900`,
  `ds4.c:72368-72787`.)
- For batched verify, pass per-row state pointers (or offsets) into one
  dispatch and write the snapshot after row 0/1 within the same kernel.

### 7.4 PLE / n-gram table

- Hash: for each n-gram length n=2..3, `mixed = XOR_j token_j * multiplier_j`;
  each head `h` uses `row = mixed % head_vocab[h] + head_offset[h]`; newest
  first; EOS cuts context; 8 heads per n-gram → 16 rows; rows are 128-dim BF16
  (256 B) concatenated to E=2048. (`ds4.c:72642-72664`.)
- Read path: sort requests by row, dedup adjacent identical rows, parallel
  `pread` with 16 workers (64 GCD on macOS), request lists capped at
  8192×16; prefetch the next prompt chunk in a worker thread; for single-token
  decode, overlap the 16-row read with layer 0 (layer 1 is the only PLE layer).
  (`ds4.c:61590-61690, 63050-63101, 84810-84872`.)
- If inferdna2's Qwen4 keeps the PLE table on disk (38.15 GiB > 8 GB), this is
  the main non-MoE I/O path (4 KiB/token, ~4 GiB per 1M prompt tokens before
  dedup); sorted dedup + prefetch matters even when the OS page cache is warm.
  On Windows/Vulkan, use an async read worker + staging upload overlapping
  compute of the previous chunk or layer 0.
- PLE math: grouped RMS over 4 HC streams; key/value projections; per-stream
  gate `sigmoid(sign(g)*sqrt(|g|))`; conv kernel 4 dilated by 3; add to R.
  (`ds4.c:72666-72750`; `metal/qwen4.metal:1060-1160`.)

### 7.5 mHC

- Qwen4's mHC: 4 streams, low-rank rank 256 (35B) / 320 (3.8), grouped RMSNorm
  per stream, low-rank gate with `silu(lo/hc)`, mean over streams with per-
  stream sigmoid gate, separate inject projection `2*sigmoid(x/hc)` for the
  scatter `R[s] += inj[s]*out`. (`ds4.c:72603-72640`.)
- DwarfStar's efficiency ideas: fuse norm+low-rank+gate+mix in one/few
  kernels; for prefill `T>8` use `hc_lo_act` + GEMM for the up projection;
  pair two rows in one kernel for verify; separate `hc_combine`; `hc_inject`
  partials reduced once. For 8 GB, watch transient buffers (`hc` low-rank fits
  easily; the mHC kernels are bandwidth-light relative to MoE).

### 7.6 MoE / expert scheduling / cache

- Dispatch policy is the most portable part (`ds4.c:62810-63020`):
  - choose **tiled GEMM** only when each expert sees enough tokens
    (`T > mm_min`), **grouped row kernels** when several rows share an expert
    (read each expert once per group, e.g. 4 rows), else per-token/per-slot
    row kernels;
  - shared expert: dense GEMM when `T > 8`, extra slot for single token/verify;
  - fuse single-token down+reduce when the down quant is Q2_K (and `moe_reduce`
    otherwise); router + shared-gate logit fused in one kernel; softmax top-k
    by probability with lower-index tie break;
  - on gfx1151 the tuning that mattered was bounding each expert's work by
    input token count and specializing shapes; on CUDA/ROCm the MMQ prefill
    path is llm.cpp's.
- For inferdna2's 2-shard IQ3_XXS Qwen4 on 8 GB: the *grouped* path is the one
  to copy for verify batches (2–3 rows) and small prefill chunks; it avoids
  re-reading the same expert for each row when routing correlates. The
  `mm_min` threshold must be re-tuned for Vulkan/110 GB/s (measure both
  regimes; DwarfStar's 64/8 are device-specific).
- Expert cache/SSD: DwarfStar's hotlist + LRU + read-ahead + overlap with
  shared/cached compute is for huge unified memory; on 8 GB the analogue is
  an expert cache in VRAM/host + sorted reads + overlap. The observable
  pattern: read selected experts sorted by file offset, dedup, and start reads
  for the next layer while computing the current shared expert; stop
  predicting when hit-rate is high; full-layer fallback when staging fails.
  (`SSD_STREAMING.md`; `ds4.c:74787+`.)
- Expert-cache/hotlist profiling: `ds4_streaming_hotlist.inc` (205 KB
  generated per-layer/expert hit table) and `ds4_ssd.c` budget parsing; a
  profiler (`--expert-profile`?) writes hotlists. Could inspire an offline
  frequency-tuned expert placement for the 8 GB card if an expert cache is
  added.

### 7.7 Quantization and GEMM/GEMV kernel tricks

- **Q4_K raw-load register reuse** (portable to Vulkan): 16-byte header per
  256 weights kept in registers across the 8 groups; reuse 16-byte code words
  across low/high nibble pair; gate and matching up row in the same tile;
  gate/up pair shares activation loads. DwarfStar measured +2.3–2.4% prefill
  and ~0 decode change (`QWEN38_Q4_REGISTER_REUSE.md`; `rocm/ds4_rocm_qwen4.cuh:901-985`).
  On a 110 GB/s card, expect less; still free.
- **MXFP4**: block = 1 E8M0 byte + 16 nibble bytes per 32 values. Two paths:
  (a) 4096-entry exact half LUT `[e][code]`; (b) 16-entry half value table +
  exact half scaling for exponents in [103,142], fallback arithmetic otherwise.
  For Vulkan/RDNA2, E2M1 dequant can use a small LUT or bit manipulation, and
  multiply by E8M0 via exponent manipulation; if you use FP16 packed math, the
  half-scale band condition is a precise correctness trick. (`metal/moe.metal:2433-2505`,
  `metal/generate_mxfp4_half_lut.py`.)
- **Mixed-precision recipe data**: Q4_K down error 7.1–7.4% vs MXFP4 11.6–11.9%
  on Qwen4 experts; DwarfStar keeps gate/up at one format and down at
  Q2_K/MXFP4 for other models. If inferdna2 uses IQ3_XXS for Qwen4, consider
  spending more bits on the down projection (or on a subset of layers) and
  measure with the same quality protocol (rel L2, KL, top-token agreement,
  held-out ppl, long-context retrieval) — DwarfStar's data says down is the
  sensitive one. `docs/MISTRAL5.md` shows the same pattern (`MXFP4 up + Q2_K
  down` barely changes log ppl vs full MXFP4).
- **IQ2_XXS reference** (`ds4.c:72476-72495`): 66-byte block per 256 weights,
  1 f16 scale + 8×8 bytes, 256-entry 8-byte grid + 128-entry sign LUT; dequant
  = `d * (0.5 + aux_s>>28) * 0.25 * grid * sign`. Useful as a CPU/Vulkan
  oracle and for thinking about IQ3_XXS; DwarfStar has no IQ3 dot kernel.
- **Prefill rotation/precision:** DwarfStar's ROCm Qwen expert prefill uses
  FP16 operands + FP32 accumulation (`matrix_half_tile`, `matrix_q4_register`),
  with `--quality` retaining FP32. Its CUDA prefill uses vendored llama.cpp
  MMQ (Q8_1 activations, DP4A/tensor cores). For Vulkan/RDNA2: FP16 packed
  math (`V_PK_FMA_F16`) or int8 dot (VK_KHR_shader_integer_dot_product) are
  the analogues; note the earlier round-98 finding that IQ3_XXS is
  memory-bound at ~110 GB/s, so dequant ALU changes won't move much.
- **Gate+up fusion**: gate and up rows use the same activation; DwarfStar
  computes them in one pass where possible (`matrix_q4_register` puts a gate
  row and its matching up row in the same fragment; V4.1 has "hot IQ2 gate and
  up together"). On Vulkan, a single dispatch computing both (and SiLU) halves
  activation reads and saves a pass; the earlier `fused gate+up+SwiGLU` in
  llm.asm is the same idea.

### 7.8 Measurement / QA methodology (very transferable, cheap)

- **`ds4-bench`** (`ds4_bench.c:7-15`): walks one fixed token sequence to
  context frontiers; times **only the newly added prefill interval** at each
  frontier; snapshots the session (default ≤1 GiB; restore time excluded) or
  replays prefix for larger/TP; runs a fixed **greedy decode without EOS** of
  128 tokens per frontier; outputs CSV; `--step-mul` for exponential spacing.
- **Bandwidth/roofline probe** (`QWEN4_35B.md:186-192`): 1 GiB sequential GPU
  read, median of 12 GPU-timed passes; divide measured bandwidth by modeled
  per-token traffic (5.54 GB) to get an upper bound; compare actual. For
  inferdna2: run the same 1 GiB probe on the 6600M (both compute-shader read
  and a copy/RAM path) to check whether 105–112 GB/s is a hardware/power/clocks
  ceiling or a kernel-access pattern; desktop 6600 at 197–218 GB/s suggests
  either mobile power/clock limits or a probe/pattern difference. DwarfStar's
  Gorgon gets 251/273 = 92% of peak on a 1 GiB read; 110/224 = 49% on the
  6600M is the anomaly to explain first.
- **A/B statistics** (`QWEN38_Q4_REGISTER_REUSE.md`): ABBA or BAAB blocks;
  block ratio = mean(B)/mean(A); geometric mean of block ratios; gain =
  `100*(1/ratio - 1)`; conditional 95% block-bootstrap interval; disclose
  A/A null result and drift; exclude cold-process runs; keep identical
  executable and one source; report per-run durations; fix model/token counts.
  This is a stronger standard than a single median and directly applicable to
  MTP/kernel A/Bs on the 6600M.
- **Exactness gates before speed**: full frontier logits equality, token-ID
  equality, byte-compare dumps, reserved-slot/sentinel checks, independent CPU
  oracle, all exponent/code pairs, tail/empty cases, snapshot/restore/rewind,
  repeated-call and growth tests. `ds4-bench` also supports `--quality` /
  `--dspark-strict` to remove speculation from baselines.
- **Per-stage timing**: `DS4_QWEN4_TIMING=2` syncs between stage groups and
  reports GPU ms (diagnostic only, adds sync overhead); separate isolated
  kernel benches (`ds4_gemv_bench`, `speed-bench/*`) for micro-opt; do not
  compare different chunk sizes/batch shapes as if they were kernel changes.
- **Report acceptance + text** for speculation: seed/draft counters, generated
  text, code *and* prose; "a faster bad answer is not a win"; repetition loops
  can inflate throughput.
- **QA release gates** (`QA_BEFORE_RELEASES.md`): warning-free builds, CPU
  build as compile check, per-backend checks, speed regression >5% needs
  investigation, >10% release blocker unless documented; keep full CSV; record
  commit/GGUF checksum/prompt/context/flags; skipped checks listed.

### 7.9 Engineering/build practices

- Narrow scope + per-model graph dispatch + explicit constants validated from
  GGUF metadata; no generic abstraction layer.
- Kernel tests are model-free where possible (synthetic mini model, CPU
  oracle); full-model tests are separate; test names encode exact cases
  (e.g. `test_qwen4_ssd_experts`, `test_qwen4_mtp_policy`,
  `test_qwen4_ngram_state`, `test_mxfp4_rocm`, `test_qwen4_kernels`).
- Env diagnostic switches for every tunable (NO_GROUP, NO_FUSE, NO_DOWN_REDUCE,
  TIMING, MTP_DEPTH, etc.); no permanent semantic variants; defaults are the
  validated path.
- Comments explain "why" at the implementation site (AGENT.md). Good model for
  Rust code docs around odd Qwen/PLE/MTP/RCO layouts.
- Commit hygiene: one focused change + measured evidence + QA notes in PR
  description; model-specific support landed in a small series with tests.

---

## 8. Incompatible, irrelevant, or do-not-copy

- **Vulkan/Windows/RDNA2:** nothing to reuse directly; no shaders, no build,
  no RDNA2 path. The ROCm kernels use gfx1151-specific WMMA builtins and
  hipBLASLt; CUDA uses Blackwell FP4; Metal uses simdgroup/NAX. Do not port
  them literally.
- **CPU backend:** reference/debug only; no x86 SIMD; `make cpu` is a compile
  check. Do not use its performance or threading model as a target for
  inferdna2's CPU prefill/verify.
- **Hybrid CPU/GPU layer offload:** the layer packer has a CPU tier but CPU
  spill aborts; not implemented. Do not cite DwarfStar as precedent for
  partial-layer offload.
- **Models > 8 GB:** all supported models exceed 8 GB VRAM many times over;
  DwarfStar assumes 64–512 GB unified memory and SSD streaming. Its expert
  cache/SSD code is not a discrete-VRAM budget manager.
- **IQ3_XXS/GSQ-RCO:** unsupported; no loader/kernel. Only the generic quant
  principles transfer.
- **Muse-Glimmer / DFlash2 / prompt lookup:** no support. DSpark is a different
  mechanism (DeepSeek support GGUF, feature capture, Markov head); "DFlash" in
  QA comments is the target-verified block of DSpark, not inferdna2's DFlash2.
- **GGUF compatibility:** DwarfStar GGUFs are project-specific (n-gram/Engram
  tables, page alignment, padded rows, appended vision encoder, MTP in main
  file); its loader rejects other layouts. Do not assume its GGUF files will
  load in a generic runner or vice versa.
- **Single-file monolith:** porting `ds4.c` to Rust/Vulkan is not realistic;
  use it as algorithm/reference source. The CUDA MMQ vendoring is the one place
  where reusing llama.cpp code was worth it; for Vulkan, llama.cpp's Vulkan
  shaders/`ggml` quant tables are the analogous base (and are what ds4's quant
  formats/CPU dot logic derive from, per README acknowledgements).
- **Don't copy the "AI-fast-mover" style wholesale:** e.g., unchecked
  invariants in some places (the register-reuse doc itself notes masked-row
  loaders can form out-of-bounds read addresses past a 65-row tensor, present
  in both arms and left unpatched; `qwen4_ngram_read` uses `160`-float guard
  rather than actual row width), internal IPs/hostnames in QA docs, and
  model-specific magic constants. Verify anything you lift.

---

## 9. Red flags / risks

1. **Maturity/hype:** 25k stars in ~7.5 months, 1,192 commits, explicit "beta
   quality"; no releases/tags/binaries; API/format churn likely. Pin a commit
   or keep copies.
2. **AI-generated code at scale:** README says "strong assistance from AI
   coding agents"; 400k+ lines of C/ObjC/CUDA/Metal, giant files with
   model-specific branches. Treat as a fast-moving lab artifact, not a
   maintained SDK. No third-party security review; giant GGUF parser attack
   surface; `download_model.sh` and QA scripts run Python/HF CLI; model files
   are 60–483 GiB from external hosts.
3. **Self-reported benchmarks:** no independent measurements; hardware is
   M5 Max / DGX Spark / Strix Halo; no RDNA2, Windows, or 8 GB data. Numbers
   are "recorded baselines, not a fresh benchmark of every commit"
   (`PERFORMANCE.md`). Some tables are single runs or two runs; some gains
   are explicitly "observed, not guaranteed".
4. **Batching/speculation can change output:** documented expert-ranking and
   continuation changes under ROCm/batched verify; MTP is opt-in and
   acceptance-dependent; "unpredictable prose" can be slower with DSpark;
   repetition can inflate throughput. Any MTP numbers must be paired with
   output checks and acceptance stats.
5. **Custom GGUF/layout coupling:** supports only project-produced files;
   model may be removed when a better one arrives; n-gram/Engram/vision/MTP
   packing is non-standard; upgrading requires re-download/re-pack.
6. **License:** MIT for ds4; but if copying, preserve GGML/DeepSeek notices
   and the vendored llama.cpp pin; Apache-2.0 eval data/third_party terms.
   Verify any borrowed bit of `cuda/mmq` against upstream.
7. **Platform mismatch:** no Windows/Vulkan; the ROCm path is one GPU family
   with bespoke builtins; CPU path is a reference. Effort spent trying to
   compile ds4 on the 6600M would be wasted relative to porting algorithms.
8. **Privacy:** `QA_BEFORE_RELEASES.md` contains internal hostnames/IPs and an
   explicit permission-only machine; `~/.ds4` session/chat logs are private
   by default but checkpoints/traces may contain conversations. Don't commit
   traces.
9. **Data/quality claims:** calibration/quality numbers are from small
   samples (8×512-token windows, 45 positions, 12 experts etc.); treat them as
   directional. The long-context and coding-agent trials are honest but
   partial (some trials missed requirements or timed out).

---

## 10. Open questions / not verified

- Whether DwarfStar's Qwen4-35B Q4 numbers hold with the **specific
  `GSQ-RCO IQ3_XXS` 2-shard quant** inferdna2 uses: unverified; DwarfStar has
  no IQ3_XXS. Its Q4_K/MXFP4 quality deltas are the closest data.
- Exact GPU kernel time breakdown of the 25.5 t/s Gorgon Qwen4 decode and the
  69.2 t/s M5 decode: not published by stage (only totals + per-stage
  diagnostics in code). The r98 110 GB/s ceiling means DwarfStar's kernel
  micro-opts (2–6%) are not the answer; MTP and traffic reduction are.
- Whether a Vulkan QSA indexer with radix select is worth it on RDNA2 at
  ctx<8K: DwarfStar's QSA top-k is 2048 tokens; at lower context the dense
  path may be cheaper (its `qwen4_attention_dense_rows` / `n_blocks <= k_blocks`
  selects all tokens). Estimate from own context lengths.
- Whether DwarfStar's snapshot sizes/algorithm map exactly to inferdna2's
  Qwen4 implementation (head counts/dims depend on the actual checkpoint; the
  constants above are from DwarfStar's config, which should be checked against
  the GGUF metadata of the inferdna2 2-shard file).
- The `Q4_K` register-reuse claim is M5-specific; effect on Vulkan/RDNA2
  untested. The `2.38%` is a prefill gain; at 110 GB/s the ceiling is memory.
- No release artifacts/checksums; `download_model.sh` targets were not run here
  (hundreds of GiB). No model weights were downloaded or executed.

---

## Appendix A — key commits and URLs

Repo: <https://github.com/antirez/ds4> (main @ `dd23541a2df726dae82fbba1cbb4fb233a6e5f02`, 2026-12-19)

- Qwen4-35B added: `279e37a447436510e178c4be612a365f9ffdc41b` (2026-12-05)
- Qwen4 timings/MTP explanation: `9004a48bf9a0a1ef18ebb60b0ac5bd709d89341e` (2026-12-07)
- Qwen4 MTP draft vocab adapt: `bfa6ff324a1c4103a7d93951c95bea4fd6740ff3`
- Qwen4 draft depth policy restart: `831e7d35c8578415bd7042581fce6fa743c9b9be`
- Qwen4 verify vs sample: `434ac1de343ebae6c74c5d97725f667d24bde360`
- Qwen MTP n-gram overlap: `5f8a439e7c0ccbc6960f727ebd9e2319597b94be`
- Q4_K register reuse: `e73e516e75763a99306c24008f258680f49b23e3` (2026-10-09)
- ROCm Q4_K register/WMMA: `066dd2e6223ff9990db67f7a8fe17f42dc87bcab`
- CUDA Q4_K tensor cores: `c2c280a9631d3ff3be8e959f131053a45c011acb`
- Qwen4 grouped short prefill: `ea6a2584d2ffdb93895c35c13e73ba8304d13670`
- PLE prefetch parity: `64baaa0678d70b8baf7143d38a461b4a034b4d89`
- Docs: `README.md`, `AGENT.md`, `CONTRIBUTING.md`, `QA_BEFORE_RELEASES.md`,
  `docs/MODELS.md`, `docs/PERFORMANCE.md`, `docs/QWEN4_35B.md`,
  `docs/QWEN38_FLASH_NEXT.md`, `docs/QWEN38_Q4_REGISTER_REUSE.md`,
  `docs/SPECULATIVE_DECODING.md`, `docs/SSD_STREAMING.md`,
  `docs/STRIX_HALO.md`, `docs/SERVER.md`, `docs/TESTING.md`,
  `docs/MISTRAL5.md`, `MODEL_CARD.md`, `EVAL_DATA.md`,
  `speed-bench/gfx1151-prefill-results.md`, `speed-bench/qwen38-m1-q4-k32.md`.
- Raw README: <https://raw.githubusercontent.com/antirez/ds4/main/README.md>
- Qwen4 model files: <https://huggingface.co/antirez/qwen4-35b-a3b-gguf>

## Appendix B — line map (at `dd23541`)

| Topic | Path:lines |
|---|---|
| Qwen4 shape/config | `ds4.c:810-888`; `ds4.c:7855-7935` (validation) |
| Qwen CPU reference | `ds4.c:72368-73350` (GDN/QSA/PLE/HC/MTP) |
| Qwen graph scratch/state | `ds4.c:61786-61909` |
| Qwen graph forward / PLE staging / overlap | `ds4.c:63123-63420`; `63050-63101`; `84810-84872` |
| Qwen MTP input/project/combine | `ds4.c:63605-63660`; `rocm/ds4_rocm_qwen4.cuh:1518-1540` |
| Qwen MTP cache-only prefill / cold | `ds4.c:63662-63727` |
| Qwen MTP draft head + rows | `ds4.c:62428-62500` |
| Qwen MoE dispatch | `ds4.c:62810-63020` |
| Qwen spec cycle / depth / draft prefix | `ds4.c:83418-83726` |
| Qwen PLE hash/read | `ds4.c:72642-72664`; `61590-61690`; `63050-63101` |
| Qwen QSA select (ref) | `ds4.c:72789-72853` |
| Qwen mHC (ref) | `ds4.c:72603-72640` |
| Qwen GDN kernel | `metal/qwen4.metal:558-940` |
| Qwen QSA/indexer kernels | `metal/qwen4.metal:1695-1850` |
| Qwen PLE kernels | `metal/qwen4.metal:1060-1160` |
| Qwen router/top-k | `metal/qwen4.metal:1215-1350` |
| Qwen MoE down+reduce | `metal/qwen4.metal:3500-3570` |
| ROCm Q4_K register/WMMA | `rocm/ds4_rocm_qwen4.cuh:901-985` |
| MXFP4 LUT / half scale | `metal/moe.metal:2433-2505`; `metal/generate_mxfp4_half_lut.py` |
| Q4_K register-reuse note | `docs/QWEN38_Q4_REGISTER_REUSE.md` |
| Layer placement / CPU spill abort | `ds4_layer_pack.c/.h`; `ds4.c:78504-78522` |
| SSD streaming | `docs/SSD_STREAMING.md`; `ds4.c:74787+` |
| Bench | `ds4_bench.c:7-15`; `docs/PERFORMANCE.md` |
| Qwen4 QA | `docs/QWEN4_AGENT_QA.md`; `tests/test_qwen4_*` |
| MTP tests | `tests/test_qwen4_mtp_policy.c`, `test_qwen4_mtp_prefill.c`, `test_qwen4_mtp_limits.py`, `test_qwen4_ngram_state.c`, `test_qwen4_ple_prefetch.c` |
| CUDA vendored MMQ | `cuda/mmq/VENDOR.md` |
