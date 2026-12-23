# Prior-art survey

Scope: open-source LLM inference engines relevant to a single-GPU, 8 GiB, Vulkan,
RDNA2 (`gfx1032`) target running MoE GGUFs. CUDA-specific implementation details are
ignored; where an engine is CUDA-only we extract concepts and say so. The core survey
was fetched 2026-12-17; **round 116 (2026-12-24)** adds a scan of the 104-item
`list_of_llm_inference_engines.md` attachment — full coverage/open questions in
[engine_list_scan.md](../tools/ref/engine_list_scan.md), local copy of the source in
[engine_list_source.md](../tools/ref/engine_list_source.md). Items marked *(list)*
come from that list only and were not re-verified against repos.

## 1. Summary table

| Project | Stack | Licence | Why it matters to us |
|---|---|---|---|
| **llama.cpp / ggml** | C/C++, CPU+CUDA+Vulkan+Metal | MIT | GGUF v3 format, K-quant layouts, tokenizer/chat-template metadata, Vulkan shader inventory (`flash_attn_prefill`, `flash_attn_decode_phase_1/2`, `flash_attn_mmq_funcs`, `flash_attn_dequant`, split-K reduce), modern MoE cache flags. Primary format + numerics reference. *(list adds `--moe-cache-fit`, shared-prefix slots, static `ggml-hrx`/Loom linking.)* |
| **ik_llama.cpp** | C/C++ fork of llama.cpp | MIT | SOTA low-bit GGUF quants (IQK family, trellis-style), improved CPU/GPU MoE and prompt-processing ideas. Reference for extra quant formats later. *(list: `IQ1_KT`–`IQ4_KT`, Gyro Trellis, `NVFP4_KS`, `--moe-cache-cpu-share`.)* |
| **ExLlamaV3** | Python + CUDA (`sm_75+`) + ROCm 10 RDNA (`gfx10+`), no Vulkan | MIT | EXL3 trellis quantization (2–4 bpw), paged KV, **2–8-bit KV caches**, graph-captured decode. Concepts only for us (no Vulkan). |
| **Strata** (Niko1221) | C++/CUDA/HIP/SYCL | MIT (per Basalt credits) | Original MoE-on-consumer-GPU engine; expert placement, host-RAM streaming. PolyStrata and Basalt both build on it. |
| **PolyStrata** | C++/Python + CUDA/HIP/Metal/SYCL (`strata-poly` + second engine) | MIT | Three-tier expert handling (VRAM hot set, RAM cache, SSD), RAM-expert budget, expert placement, prompt cache, benchmark methodology. The 13 models run on the "PolyStrata engine"; Qwen3.8-Flash-Next runs on Strata's engine. *(list adds BasinKV, **Looped Qwen4**, **QSA prefill optimizations**; `atomic-engine` reuses `strata-poly` on 8–12 GB GPUs.)* |
| **RustingStrata** | **pure Rust**, Vulkan + CUDA + HIP | RustingStrata License 1.0 (source-available, no resale, share-alike) | **Closest architectural cousin**: pure-Rust GGUF engine, MoE experts beyond VRAM, Vulkan backend, calibration, OpenAI server. Its AMD docs give hard-won Vulkan-on-AMD facts. Read for design; do not copy code (licence). |
| **BigMoeOnEdge** | C++ on top of llama.cpp | Apache-2.0 | Planner that measures hardware/storage and decides weight placement; three tiers (VRAM, RAM, flash); auto-tuning. Concepts + methodology. |
| **Basalt** (jesdga95, aesoteric fork) | C++/CUDA (Blackwell `sm_120`; Ada/Ampere via forks) | MIT | MoE engine with "permanent VRAM homes" for some experts, RAM-streamed rest, unified KV pool, STQ-Trellis mixed-bitrate quants, multi-tenant KV. Concepts; CUDA code irrelevant. Forks add `.aether` packs (`qwen4exp`, `inkling2`, `deepseek41`), `--ple-io direct`, `k8v4` paged KV, Qwen4 persistent decode kernels. |
| **seppia** | C++20 + CUDA (`sm_86/89/120/121`; experimental RDNA 3 HIP fork separately) | BUSL-1.1 (→ Apache-2.0 after 4 years) | **SealKV/`seal2` KV formats** (`k8v4`, `tq3/4`, `seal3/4/2`), per-expert GPU LRU slot cache on 12–16 GB cards, zero-VRAM host-mapped embedding tables; targets Qwen4-35B-A3B, Qwen3.6-35B-A3B, NemoChonk-Nano-95B-A7B, Inkling-2-Mini. Concepts only (CUDA, BUSL; no Vulkan). |
| **caldera** | C++/HIP (fork of Basalt) | MIT | Port of a MoE engine to AMD RDNA2/3/4 via HIP — evidence that the Basalt design maps onto RDNA2, though we stay Vulkan. |
| **plinth** | Rust/Tauri launcher | Apache-2.0 | Not an engine; launcher that chooses between llama.cpp/Strata/PolyStrata/Basalt. Useful ecosystem context only. |
| **Strata-HotRod / UnbiasedStrata / strata-manager** | C++/TS | MIT | Derivatives/utilities of Strata; no new technique needed for our target. |
| **Gufo** ([gufo-org/gufo](https://github.com/gufo-org/gufo)) | C++/HIP + Rust components, AMD Strix Halo (`gfx1151`, ROCm/HIP, 128 GiB unified) | MIT | Closest *peer engine* (fast-moving, Dec 2026): one model per use case with per-model kernels; **host-planned grouped MoE prefill** (routed GEMM tiles from per-layer expert counts); **prompt-prefix checkpoint cache** in RAM/disk for coding agents; **DFlash2 / built-in MTP speculative decoding** and n-gram prompt lookup; SSD expert streaming; quality-first rule ("an optimization that changes the output isn't one") and prefill/depth benchmark methodology. Concepts only: different GPU class, ROCm/HIP, unified memory; no code copied. |
| **Magnitude** ([magnitudedev/magnitude](https://github.com/magnitudedev/magnitude)) *(list)* | cross-platform GGUF engine, Seismic backend CPU/Metal/CUDA/**Vulkan** | Apache-2.0 | **Vulkan-capable MoE engine** with predictive per-token expert prefetching, per-chip kernel auto-tuning, and flexing KV memory; VRAM/RAM/direct-I/O NVMe tiers. Closest new peer for our deferred prefetch/auto-tune/KV-flex ideas. Installer caveat: build from source. |
| **Citron** (`kazuho/citron`) *(list)* | Ruby + C/C++ + **Vulkan**, RDNA 3 `gfx1100` (+ macOS branch) | MIT | **Qwen4-35B-A3B on Vulkan** with deferred-commit drafting, `--looped`, `--langfix`. The only Vulkan Qwen4 in the list — compare Qwen4 shader/scheduling choices and speculation alternatives. |
| **Arcan** (`Azcar15/Arcan`) *(list)* | C++/HIP, RDNA 3 `gfx1100` | MIT, quiet | From-scratch **Inkling-2-Mini** engine (no llama.cpp/ggml/rocBLAS): Wave32 WMMA, fused tails, 2-stage LM head, DFlash2+UBTree speculation. Read before femto-mini phase 2; confirm whether its Inkling-2-Mini semantics match `inkling2_loop`. |
| **Strix / Radiance / Talus** *(list)* | Strix: C++ HIP/CUDA (gfx1151 / RTX PRO 6000); Radiance: C++20/HIP AMD; Talus: Rust+HIP (gfx1151, Strata lineage) | Apache-2.0 / Apache-2.0 / MIT | New **QSA/GDN/DFlash2 kernel** work and prompt-prefill tuning: Strix has "Wave32 DPP zero-spill prefill attention" and **QSA FP32 strip budgets**; Radiance ships QSA/GDN/DFlash2 kernels; Talus supports Qwen4+DFlash2 and its `strix` fork has **Prompt-Split** commits. Read for Qwen4 prefill (60.5 s / 2058 tokens) and GPU DFlash verify. |
| **Project Maya** (`mw00/project-maya`) *(list)* | native CUDA/HIP/SYCL | MIT root; **`LicenseRef-Maya-Attribution-1.0` on `src/qwen4moe/`** | `maya-ik2`, `maya-qwen4moe` for GLM-5.3, DeepSeek-V4.1, NemoChonk, Qwen4. Clean-room/reference only for `src/qwen4moe/`; attribution required if concepts/text used. |
| **PrismML-Eng/llama.cpp** (`prism`) *(list)* | C/C++ `llama.cpp` fork; backend coverage unstated | MIT | Maintained fork for 1-bit/ternary Bonsai models: `PQ2_0`, **`PTQ1_0`**, `dspark`. Relevant to femto-mini phase 2 and unsupported `Ternary-Bonsai*`; do **not** assume Vulkan/GPU coverage without checking. |
| **colibri** (`JustVugg/colibri`) *(list)* | pure C, 3-tier MoE (GPU→RAM→NVMe) | Apache-2.0 | Strict zero-approximation parity, built-in MCP tooling (`coli mcp`). Concept reference for parity discipline and 3-tier placement. |
| **atomic-engine** (`AtomicBot-ai/atomic-engine`) *(list)* | `strata-poly`-based, CUDA/MIT | MIT | Targets **8–12 GB GPUs + 16 GB RAM**: BasinKV, CUDA VMM adaptive VRAM borrowing, `--spec-auto` ("Auto 3"). Same memory class; CUDA only. |

Other relevant systems literature cited by these projects: *LLM in a flash* (Apple),
FlexGen, PowerInfer (hot/cold neuron caching), EdgeMoE, AirLLM, flash-moe (Metal
SSD-streaming), MoE expert-caching/prefetch work (MoE-Infinity-style), FlashAttention-2
(online softmax), FlashDecoding (split-K attention), KIVI / KVQuant / TurboQuant /
SealKV for KV quantization, FlashInfer / vLLM for paged KV and serving patterns.

## 2. Per-project notes

### 2.1 llama.cpp / ggml (MIT)
- **GGUF v3** container: metadata KV, tensor descriptors, quant type IDs, per-tensor
  data offsets; multi-shard support; vocab and chat template embedded in metadata.
  We parse this directly; block layouts for Q4_K/Q5_K/Q6_K/Q8_0/Q4_0 are defined in
  `ggml-common.h` and must match exactly for bit-level parity.
- **Vulkan backend** (`ggml/src/ggml-vulkan/`): runtime-compiled shaders (`.comp` +
  `.glsl`), per-op pipeline dispatch, descriptor sets, pipeline cache. Its shader
  directory confirms the modern feature set: `flash_attn_prefill.comp`,
  `flash_attn_decode_phase_1.comp` / `_phase_2.comp`, `flash_attn_split_k_reduce.comp`,
  `flash_attn_mmq_funcs.glsl` / `flash_attn_dequant.glsl` / `flash_attn_decode_quant.glsl`
  (quantized KV inside attention), `fwht.comp` (Hadamard transforms), `gated_delta_net*`
  (hybrid linear attention), `argsort.comp`, `get_rows.comp`, plus quantized matmul
  shaders generated per quant type via CMake.
- **MoE-in-VRAM features** in current builds (seen in third-party benchmark commands):
  `-cmoe` / `--moe-cache-mib N` / `--moe-cache-cpu-share`, and `-ncmoe`/`--n-cpu-moe`
  for expert offload to CPU. Verified through RustingStrata's benchmark docs, not by
  reading llama.cpp source in this survey.
- **Dec-2026 list additions (list claims, not re-verified):** `--moe-cache-fit`,
  shared-prefix slots, static `ggml-hrx` / AMD Loom linking; `am17an/llama.cpp`
  previews upstream-bound CUDA MoE-caching and hybrid-offload PRs. Shared-prefix
  slots and `--moe-cache-fit` are relevant to our multi-track prefix / cache auto-fit
  limits.
- **Borrow:** GGUF parsing rules, quant block layouts and dequant math, tokenizer
  metadata handling, chat-template conventions, K-quant reference values for tests,
  FlashAttention-2 algorithm and split-K reduction pattern. MIT — attribution file
  required (`NOTICE`/`THIRD_PARTY`).
- **Reject:** its runtime shader-generation and generic multi-backend dispatch; our
  kernels are hand-written for wave32 + int8 dot4 and compiled offline.

### 2.2 ik_llama.cpp (MIT)
Fork of llama.cpp by ikawrakow focused on additional SOTA quantizations and
performance. Relevant: more aggressive low-bit GGUF types (IQK/IQ-family, trellis
quants), deeper MoE tuning on consumer GPUs, faster prompt processing. No Vulkan
advantage for our target. Borrow: quant format definitions and dequant reference for
IQ types when we add them (MIT, attribute). *(list adds `IQ1_KT`–`IQ4_KT`, Gyro
Trellis, `NVFP4_KS`, `--moe-cache-cpu-share`.)*

### 2.3 ExLlamaV3 (MIT)
No longer CUDA-only: **(list, `[VERIFIED]` v1.7.5) CUDA `sm_75+` and ROCm 10 RDNA
(`gfx10+`)**, still no Vulkan; EXL3 trellis quantization (2–4 bpw, learned/
codebook-style), paged KV, **2–8-bit KV caches**, graph-captured decode. CUDA/ROCm
code is out of scope; the trellis-quantization concept overlaps with SealKV and STQ.
An earlier community `vcruz305/exllamav3-amd` gfx1151 port (WMMA GEMV, grouped MoE,
int8 mixers, MTP) is superseded by upstream ROCm 10 support. No code borrowed.

### 2.4 Strata (Niko1221) and PolyStrata (MIT)
PolyStrata is built on Strata and ships two engines; its own engine handles 13 models,
while Qwen3.8-Flash-Next and Hy4-Flash run on Strata's engine. Documented mechanics:

- **Three tiers:** VRAM (weights every token reads + most-used experts), RAM (expert
  cache, or every expert for models with cheap layers), SSD (whole model, read in
  place, never written). `--ram-experts-mib` limits how much RAM is held, letting the
  OS page cache hold the rest; `--lock-experts` pins expert pages.
- **Expert hotness / placement:** "experts used most" are chosen and the engine reports
  RAM/VRAM it holds per model; `--adapt-async` moves expert-cache updates to a helper
  thread; `STRATA_PIN_BY_NEED` locks the experts the card actually needs first
  (Windows can lock only ~half of RAM for the GPU).
- **Prompt reading** is chunked and the model's file is memory-mapped; Windows guides
  recommend reserving memory for the card.
- **Performance data on an 8 GB laptop GPU** (RTX 4070 Laptop, 32 GB RAM): Qwen3.6-35B-A3B
  ~106 tok/s decode, ~2,483 tok/s prefill; Flint 40B 64/2,643; Gemma 4 26B-A4B 92/2,187.
  These are CUDA, with a CPU+GPU split; they show what aggressive expert placement and
  caching achieve, not what a pure PCIe-streaming Vulkan path achieves.
- **Borrow:** hierarchical placement policy, "hot set + RAM shadow + file", adaptive
  placement thread, calibrate-once-per-model idea, benchmark reporting format.
- **Dec-2026 list additions:** Strata stack is C++/CUDA/HIP/SYCL; PolyStrata adds
  CUDA/HIP/Metal/SYCL (`strata-poly`), **BasinKV**, **Looped Qwen4**, and **QSA
  prefill optimizations**; `atomic-engine` reuses `strata-poly` for 8–12 GB GPUs +
  16 GB RAM (BasinKV, CUDA VMM adaptive VRAM borrowing, `--spec-auto`).

### 2.5 RustingStrata (Rust; custom source-available licence)
Most relevant project; read in detail. (License permits use/modify/distribute with
attribution, forbids reselling the engine itself, and requires derivative
distributions to stay under the same licence; therefore **concepts only, no code**.)

- **Architecture:** pure Rust, no ggml/C++ build step. `src/gpu_model.rs` (forward),
  `src/cuda/`, `src/vulkan/`, `src/hip/`; CLI (`serve`, `chat`, `generate`, `bench`,
  `calibrate`, `perplexity`, `score`); OpenAI/Anthropic-compatible server with streaming;
  prompt cache; RPC to use a GPU in another machine.
- **MoE handling:** experts that don't fit VRAM run **on the CPU concurrently with GPU
  work**; the engine keeps a calibratable number of *resident* experts in VRAM
  ("expert profiles", `calibrate` finds fastest settings per model/machine) and places
  the rest elsewhere. Example from its own docs (RTX 3060 12 GB, Flint 39.8B Q5):
  3,244 of 12,032 experts resident (7,157 MB VRAM), **54.7 % expert hit rate**,
  622.1 MB/token expert traffic.
- **Vulkan-on-AMD findings** (docs/AMD.md — directly actionable for us):
  - Requires Vulkan 1.3, int8/16/64 support, subgroup size 32 or fixed 64.
  - **RDNA2 and older have no cooperative matrices** (`prefill attention: tiled`);
    `STRATA_VK_NO_COOP` disables them.
  - `STRATA_VK_DP4`: int8 dot-product GEMM default when hardware supports it; float
    GEMM fallback. (Our `vulkaninfo` confirms 4×8-bit packed dot is accelerated.)
  - **The AMD proprietary driver reports `maxComputeSharedMemorySize = 32768` even on a
    64 KB-LDS card**; RustingStrata overrides toward 48 KB itself. We treat 32 KB as the
    safe contract and allow an opt-in override up to hardware LDS.
  - Needs **`VK_AMD_device_coherent_memory`** ("device-coherent memory must be `yes`
    when not all experts fit in VRAM") for its CPU-worker synchronization; without it,
    slow decode + worker stalls.
  - Uses a **separate transfer queue for expert uploads** (`STRATA_VK_NO_TQ`) and
    queue priorities (`STRATA_VK_PRIORITY=low`).
  - `STRATA_VK_ATTN_BUDGET` slices prefill attention per submit to avoid driver resets
    on long jobs (Windows watchdog is the analogue to guard against).
  - `STRATA_VK_SMEM_LIMIT` overrides reported shared memory.
  - `--chunk 0` prefills token by token (slower, but closer to CPU reference at ties).
- **Prefill:** chunked; with experts partly on CPU, prefill is bound by staging missed
  experts over PCIe; a later commit streams a chunk's missed experts through three VRAM
  slots.
- **Validation methodology (worth copying):** teacher-forced top-1 agreement against
  llama.cpp greedy tokens (typically 96–99 %), mean KLD and RMS Δp, perplexity ratio on
  fixed corpora, token-by-token vs batched agreement (llama.cpp's own modes differ
  ~1.7 %). Qwen3.6-35B-A3B UD-Q3_K_M: same top token 96.3 ± 0.2 %, mean KLD 0.0055,
  PPL ratio 0.9991.
- **Borrow:** calibration & expert-profile idea, split transfer-queue + queue-priority
  approach, attention-budget slicing, parity-test methodology, AMD driver quirks list.
  **Do not copy code** (licence).

### 2.6 BigMoeOnEdge (Apache-2.0; built on llama.cpp)
- Adds a **planner** (`--auto`) that reads the model header, measures memory, storage
  speed, CPU/GPU/NPU, and decides where each weight lives, cache sizes, threads, and
  which device does prompt vs decode; it times the first answer and keeps faster
  settings.
- Three tiers: VRAM (always-needed weights + most-used experts), RAM expert cache,
  flash (whole model read in place). Models run "any MoE GGUF that llama.cpp loads, in
  any quantization"; byte-for-byte agreement tests against in-memory reference.
- Performance reference points (same-machine, README): 8 GB + 31 GB RAM → Qwen3.6-35B-A3B
  (21 GB) 37–44 tok/s; 12 GB + 61 GB RAM → 99–102 tok/s; 16 GB + 125 GB RAM → 111–114 tok/s
  for a 29 GB model. Those use the CPU for non-resident experts and a GPU cache for
  hot ones.
- **Borrow:** planner/auto-fit methodology, "measure device characteristics, then place"
  design, benchmark reporting.

### 2.7 Basalt (MIT; fork of Strata, credits Infernix, ggml/llama.cpp, NInfer)
- MoE engine for NVIDIA Blackwell (`sm_120`; list and `r99` both say Blackwell,
  so earlier "Ampere/Hopper/Blackwell" was too broad; Ada/Ampere now live in forks:
  `Basalt-Ada`, `basalt_ada`/`fork_4090`, `adamant`): "unified KV pooling and
  RAM-streamed experts". Fork adds **permanent VRAM homes** for 100 % on-device
  experts, skips unused fetch scratch, and supports mixed-bitrate per-expert trellis
  packs (STQ-Trellis 1.5–4.0 bpw), multi-tenant KV isolation and TTL, read-only packs,
  and load-time full-rank overrides.
- **Dec-2026 forks (list):** Hadrian Aether — `.aether` (`AETHERMF v2`) packs for
  `qwen4exp`, `deepseek41`, `inkling2`, calibrated `--expert-profile`, `--vision
  dynamic`, DFlash2; Basalt-Ada — `hc_fused` cp.async, **`--ple-io direct`**, `k8v4`
  paged KV, mixed expert quants; BrackWhale — **Lite DFlash 2** + Rank-256 selector;
  `basalt_ada` fork — custom Qwen4 persistent decode kernels (`fork_4090` is the
  active branch; `main` frozen at 0.3.0).
- caldera (MIT) ports Basalt to AMD RDNA2/3/4 via HIP — evidence the design generalizes
  to RDNA2, though via a different API than our Vulkan target.
- **Borrow:** "permanent VRAM homes + streamed remainder" slot model, read-only model
  packs (never write to the GGUF), explicit KV budgeting, multi-bitrate per-expert idea
  (useful if we later offer a mixed-quant expert arena).

### 2.8 seppia (BUSL-1.1; concepts only, no code)
- C++20/CUDA engine (`sm_86/89/120/121`; list model set: Qwen4-35B-A3B,
  Qwen3.6-35B-A3B, NemoChonk-Nano-95B-A7B, Inkling-2-Mini); relevant because it
  **names and measures the KV formats we care about** and demonstrates a low-VRAM
  expert cache in a CUDA graph. An experimental community HIP fork (`seppia-hip`,
  RDNA 3) exists separately — no Vulkan path; clean-room only (BUSL-1.1).
- **KV formats** (`--quant kv=...`): `k8v4` 6.06 bits/val, TurboQuant `tq4` 4.06,
  `tq3` 3.06, SealKV `seal4` 4.41, `seal3` 3.41, **`seal2` 2.41**. Its README's table
  (Inkling-2-Mini, vs BF16, `dense=int8`): `k8v4` mean KL 0.003474, top-1 94.12 %;
  `seal4` KL 0.001062, top-1 100 %; `seal3` KL 0.002047, 97.06 %; `seal2` KL 0.004645,
  97.06 %. `seal2` runs at 98.2–98.3 % of `k8v4` decode speed while saving 3.3–3.6 GiB
  at 512K context. **"seal2" is the user's "seal2 KV"** — it is SealKV at 2 bits.
- **Expert LRU slot cache:** on 12–16 GiB cards with 128K context, an on-device
  per-expert GPU LRU slot cache (120–129 slots on 12 GiB; 183–192 on 16 GiB, out of 256)
  gives **83–90 % / 95–98 % hit rate**, bit-exact logits, zero overhead on 24 GB cards.
- Streaming of a 20.5 B host-resident embedding table at 0 VRAM; split-K flash decoding.
- **Borrow:** per-expert LRU slot cache design (which we adopt), KV quality/size
  tradeoff table (to select our default formats), and the 2-bit target for 128K.

### 2.9 SealKV and KV-quantization literature
- **SealKV** (arXiv 2612.02036, Yang, Dao, Netravali, Saha, Balın; Dec 2026):
  trellis-coded quantization for a continuously growing KV cache. Key ideas:
  (1) **sealed blocks** — quantize a block only when all its tokens have arrived,
  decoupling trellis coding from the newest token; (2) a **subtractable per-channel
  offset** shared by neighboring tokens, which lifts existing quantizers (up to 32
  points on GPT-OSS-120B retrieval); (3) short trellis windows are affordable online;
  (4) **fused dequant-attention kernels** read codes directly and reconstruct in
  registers; (5) calibration-free; effectively lossless at ≥3 bits, SOTA at 2 bits:
  6.6× shrink, −0.37 pts on Qwen3-14B; vLLM decode throughput 2.81× (4-bit) and 3.44×
  (2-bit) over BF16 at 64K. *No separate "SEAL2 paper" exists — "seal2" is seppia's
  SealKV-2-bit mode.*
- **TurboQuant** (arXiv 2504.19874): Hadamard-rotated 3-bit/4-bit KV.
- **KIVI**: per-channel keys and per-token values with low-bit blocks — the practical
  baseline for our `q4` KV.
- **FlashAttention-2 / FlashDecoding**: online-softmax tiling and split-K decode.
- **Flash-MoE caveat (list):** the 2-bit ~5.74 tok/s SSD-streaming headline was
  measured with broken JSON tool-call formatting; 4-bit ran ~4.36 tok/s; no licence
  file — cautionary reference only.
- **KV tiering (list):** buun-llama-cpp default-on **VBR KV** (`-ct vbr`,
  `--vbr-vram`, `--vbr-floor`); llamAmpere 4-bit `SJ-KVaRN` + **Dynamic Tiered KV**
  (`--kv-tier`, `--kv-gpu-tokens`) on 8–24 GB cards; LMCache KV persistence across
  GPU/CPU/NVMe; colibri `strict zero-approximation parity`; `bitnet.cpp` TL1/TL2
  ternary LUT kernels (CPU; precedent for ternary PTQ1_0 GEMV, different format).

### 2.10 Gufo (MIT; Strix Halo HIP/Rust engine, surveyed 2026-12-18)

Gufo targets one machine: AMD Strix Halo (Ryzen AI MAX+ 395, Radeon 8060S
`gfx1151`, up to 128 GiB unified memory), serving text/embedding/speech/image/video
models over OpenAI APIs from one binary; Linux and native Windows, broadly a
per-model extension architecture with HIP kernels (plus NPU/Loom experiments). It
is **not directly runnable on the RX 6600M** (`gfx1032`, 8 GiB discrete, Vulkan) and
its published speeds (Qwen4-35B-A3B Q4 ~125 tok/s decode, ~3,300 tok/s prefill;
Qwen3.8 27B/Flash-Next with DFlash2/MTP) come from unified memory with all experts
resident, so they are not comparable to our PCIe-streaming card. What we took from
reading its docs/source layout and design records (all MIT, concepts only):

1. **Host-planned grouped MoE prefill.** For prefill, Gufo reads each layer's routed
   expert counts on the host and plans grouped routed GEMM tiles (the routed MoE
   part is 402.6 ms of a 1,316 ms 2,060-token prefill on Flash-Next at 3,300 tok/s;
   dense attention/SSM projections are the rest). Our first optimization cut adopted
   this: host top-k per token after a batched attention+router chunk, group tokens by
   expert, load each touched expert at most once per layer, run grouped GEMMs over
   each expert's token group, scatter-add weighted outputs. See `M6_RESULTS.md`.
2. **Prompt-prefix checkpoint cache.** Gufo's design target is coding agents that
   resend long conversations: it keeps model state at checkpoints (RAM, optional
   disk) and resumes from the longest exact-prefix checkpoint; the published example
   is a 101,545-token second turn that drops from 280.4 s to 2.4 s (and a restart
   restore of a 24,866-token prompt from disk to 1.8 s). It also caches the
   system-prompt boundary and treats exact token equality as the match rule; changing
   tools/system text/order breaks reuse, sampling settings do not. Our plan: a
   single-session KV prefix reuse (KV already is position-addressed; a prompt cache
   with `cached_tokens` reporting) — designed in `M6_RESULTS.md`, implementation next
   (not yet in this cut).
3. **Speculative decoding.** DFlash2 (a small drafter model) and built-in MTP for
   Qwen4/Flash-Next, plus n-gram prompt lookup (`src/runtime/speculative/
   prompt_lookup.hpp`) and a verifier. Our Qwen3-30B-A3B GGUF has no MTP head; n-gram
   prompt-lookup speculation could still exploit repetitive/code-like output, and
   verifying a draft batch reuses the grouped MoE GEMM path (one expert load serves
   several draft tokens), so it is a natural later step once the grouped path is
   faster.
4. **SSD expert streaming** for a model far larger than RAM (DeepSeek V4.1 Flash),
   plus a RAM/disk cache hierarchy. Relevant if we ever add models whose experts do
   not fit in 96 GB host RAM; not needed for Qwen3-30B-A3B.
5. **Quality-first optimization rule** — "a speedup counts only if the output stays
   correct", checked against an independent reference per model, and speculative
   modes must reproduce greedy autoregressive output. We apply the same rule: every
   optimization here is validated with exact greedy-id / logits parity and a fixed
   validation prompt set.
6. **Benchmark methodology** — `gufo bench --n-prompt 2048 --n-gen 128
   [--n-depth ...]`; HTTP-level measurements as a client sees them, medians over
   repeated runs, depth tests because decode slows as context grows, and reporting
   repetitive-output speculation separately. Our `inf bench` should grow synthetic
   prompt-length and depth options to match; current validation uses fixed text
   prompts (13, 55, 109, 217 tokens).

Not adopted: HIP/CUDA-specific kernels, unified-memory placement assumptions (Gufo
keeps whole models resident; we stream experts over PCIe), NPU paths, ROS/extension
host, two-machine USB4 tensor parallelism. No Gufo code or text enters our tree.

## 3. What the prior art proves (and what it cannot tell us)

1. **Expert streaming is the whole problem.** With 8 GB VRAM and a ~18 GB MoE GGUF, the
   engine is an expert cache with a compute pipeline attached. Prior art converges on:
   static hot set + LRU cache + measurement-driven placement.
2. **Pure PCIe streaming is bandwidth-bound; CPU-expert hybrid wins on some setups.**
   RustingStrata/BigMoeOnEdge/PolyStrata all run non-resident experts on the CPU and
   report 37–110 tok/s on 8–16 GB cards. Our chosen pure-GPU path has a hard PCIe
   ceiling (see ARCHITECTURE §12) and depends on expert-cache hit rate. We keep an
   expert-execution backend abstraction so a CPU cold-expert path can be benchmarked
   after M3 without reshaping the engine.
3. **RDNA2 Vulkan is workable but constrained:** no usable cooperative matrices, wave32
   via subgroup-size control, 32 KB reported shared memory, int8 dot4 available, async
   compute + transfer queues exposed, device-coherent memory available for host-visible
   readback. These match our M0 spike plan.
4. **No existing open-source engine is simultaneously Rust, Vulkan, and tuned for one
   RDNA2 8 GB card.** RustingStrata is the closest (Rust+Vulkan+MoE streaming) but is
   multi-backend, licence-restricted and generalized. Our engine can be much leaner.

## 4. Borrow map and attribution obligations

| Source | Licence | What enters our tree | Obligation |
|---|---|---|---|
| ggml/llama.cpp | MIT | GGUF spec understanding, quant block layouts/dequant math (re-implemented in GLSL/Rust), reference test vectors | Keep copyright + licence text in `THIRD_PARTY_LICENSES` / `NOTICE` |
| ik_llama.cpp | MIT | IQ-family quant layouts (later), test vectors | Same |
| ExLlamaV3 | MIT | None (concept only) | None unless code used |
| PolyStrata / Strata | MIT | Concepts: tiering, placement, calibration | Attribution if any code/derived text |
| Basalt / caldera | MIT | Concepts: permanent homes, slot budgeting | Attribution if code used |
| BigMoeOnEdge | Apache-2.0 | Concepts: planner, auto-fit | Attribution if code used |
| seppia | BUSL-1.1 | Concepts only (SealKV format set, LRU slot cache) | No code; cite paper |
| RustingStrata | RustingStrata License 1.0 | Concepts only, documented in this file; **no code** | If any code were ever copied, it would force this licence on the engine — avoid |
| Gufo (gufo-org/gufo) | MIT | Concepts only: grouped MoE prefill from host counts, prompt-prefix checkpoint cache, speculative/benchmark methodology; **no code** | Attribution in `NOTICE`/`THIRD_PARTY_LICENSES` (done) |
| Magnitude / Citron / Arcan / Strix / Radiance / Talus / colibri / PrismML fork / AMD Loom / Hadrian Aether (list-only, round 116) | Apache-2.0 / MIT | Concepts only; **no code fetched or copied** | Attribution in `NOTICE`/`THIRD_PARTY_LICENSES` if any concept/text or later code is used |
| Project Maya (`src/qwen4moe/`) | MIT root + `LicenseRef-Maya-Attribution-1.0` on `src/qwen4moe/` | Concepts only, clean-room; no code from that subtree | Attribution terms if referenced; avoid code |
| Seppia / Rabbit / Flash-MoE / Hypura / Halogen / LM Studio | BUSL-1.1 / none / none / none / proprietary / proprietary | Concepts only; no code, no mirrors | Clean-room / benchmark reference only |
| SealKV paper | arXiv | Algorithm (implemented independently) | Cite paper |

Engine code written for `inf` is our own; we intend to release it under an
OSI licence (Apache-2.0 or MIT) with a `NOTICE` covering the above.

## 5. Survey gaps

- llama.cpp's Vulkan backend (`ggml-vulkan.cpp`) was surveyed via its shader
  inventory and third-party documentation, not a line-by-line read; source-level
  borrow will be limited to quant layout/dequant math anyway.
- ik_llama.cpp and ExLlamaV3 were confirmed by repository metadata/README, not deep
  source reading (both are CUDA-oriented and outside the engine's build path).
- Basalt/BigMoeOnEdge/PolyStrata performance numbers are from their READMEs, not
  reproduced on our hardware. Our own numbers start at M0/M3.
- Gufo was surveyed via its README, docs (`cache.md`, `benchmarks.md`,
  `reference-projects.md`, per-model pages) and repository layout/design records
  (`docs/internal/design/expert-stream/RFC.md`, `cache.md`, `hrx-migration/
  EXPERIMENTS.md`), not a line-by-line kernel read; its code is HIP-first and not
  runnable on our target. Its measured numbers are from Strix Halo and are quoted
  as published, not reproduced here.
- **Round 116 engine-list scan (list claims):** the attached
  `list_of_llm_inference_engines.md` (104 items, AI-generated, veracity audit
  2026-12-23) was compared item-by-item against active docs and `tools/ref` research
  notes — see [engine_list_scan.md](../tools/ref/engine_list_scan.md) and the local
  copy [engine_list_source.md](../tools/ref/engine_list_source.md). **No repos were
  fetched for that scan**; `[VERIFIED]` tags there are the list's, and anything not
  previously covered in this file or the `r99_research_*` notes is a list claim to
  re-verify before use. The list is non-exhaustive and omits our closest r99 cousins
  (RustingStrata, ocak, Keyhole, AfroPK RDNA2 patch, llm.asm), so it complements
  rather than replaces [r99_research_prior_art.md](../tools/ref/r99_research_prior_art.md),
  [r99_research_llm_asm.md](../tools/ref/r99_research_llm_asm.md) and
  [r99_research_ds4.md](../tools/ref/r99_research_ds4.md).

## 6. Dec-2026 engine-list scan — new adjacent work and follow-ups (round 116)

Full 104-item coverage table (C 8 / P 15 / N 81) and per-item evidence live in
[engine_list_scan.md](../tools/ref/engine_list_scan.md). Most of the 81 "new"
entries are out of scope (NVIDIA datacenter/Blackwell, Apple, Intel/NPU, desktop
wrappers, archived projects). The ~25 adjacent items that matter to this target,
and the resulting follow-ups (ranked; no experiments run yet):

1. **Magnitude (Apache-2.0, list) — Vulkan-capable GGUF MoE engine with the three
   things we defer.** Seismic backend runs on CPU/Metal/CUDA/**Vulkan**, tiers
   VRAM/RAM/direct-I/O NVMe, and claims **predictive per-token expert prefetching,
   per-chip kernel auto-tuning, and flexing KV memory**. Our `ARCHITECTURE §6.2`
   already designs confidence-gated next-layer prefetch but leaves it off; §11 says
   prefetch/online adaptation are deferred; `calibrate` profiles expert hotness only;
   KV is fixed at `--ctx`. *Follow-up:* read the predictor/auto-tune source (0.5–1 d),
   prototyped confidence-gated prefetch + kernel-config sweep (1–2 wk), verify the
   installer caveat and build from source.
2. **Citron (MIT, list) — the only Vulkan Qwen4-35B-A3B engine in the list** (Ruby +
   C/C++ + Vulkan, RDNA 3 `gfx1100`, macOS branch): **deferred-commit drafting**,
   `--looped`, `--langfix`. Our Qwen4 speculation is off and `blk.40` MTP deferred;
   deferred-commit is a distinct alternative to MTP/DFlash2. *Follow-up:* compare
   shader layout/scheduling with `Qwen4Gpu`; verify deferred-commit mechanics
   (0.5 d read; 3–5 d prototype if no new draft weights are needed).
3. **Qwen4 QSA prefill is a known community problem.** PolyStrata "QSA prefill
   optimizations", Strix "QSA FP32 strip budgets", Talus fork "Prompt-Split",
   PolyStrata "Looped Qwen4". Our 2058-token Qwen4 prefill is 60.5 s GPU vs 35.5
   ms/step decode (token-by-token), and batched prefill is both the listed gap and
   the MTP-verify blocker. *Follow-up:* read those three (0.5–1 d), feed the Qwen4
   batching/MTP work (1–2 wk).
4. **Qwen4 speculation alternatives are moving outside MTP.** Hadrian Aether
   (`qwen4exp` + DFlash2), Talus (Qwen4 + DFlash2), Radiance (QSA/GDN/DFlash2
   kernels), BrackWhale (Lite DFlash 2 + Rank-256 selector), atomic-engine
   `--spec-auto` ("Auto 3"), Citron deferred-commit. *Follow-up:* locate the
   `qwen4exp` DFlash2 draft asset (if any) and estimate batched GPU verify; compare
   against the r94 MTP estimate (1.2–1.35×, 3–5 rounds).
5. **llama.cpp moved on; multi-track prefix and cache auto-fit are prior art.**
   List adds `--moe-cache-fit`, **shared-prefix slots**, static `ggml-hrx`/Loom
   linking; `am17an/llama.cpp` previews upstream MoE-caching/hybrid-offload PRs.
   Our serve has a single LCP track and a fixed cache-reserve formula.
   *Follow-up:* read shared-prefix-slots design, multi-track prefix experiment
   (3–5 d), compare `--moe-cache-fit` with our `VK_EXT_memory_budget` auto-fit.
6. **Wave32/LDS/attention tuning signals (adjacent, not RDNA2-proven).** Strix
   "Wave32 DPP zero-spill prefill attention"; Nathanw1014 (gfx1151 Vulkan RADV)
   "wave32 retile, LDS pad tuning, quantized KV depth scaling"; Arcan "fused
   tails", "2-stage LM head"; Libosmos "0-spill DeltaNet", wave-0 softmax WMMA;
   Basalt-Ada `hc_fused` cp.async, `--ple-io direct`. Caveat: gfx1151/Linux/RADV
   and `gfx1100` do not automatically transfer to `gfx1032`/Windows/Adrenalin.
   *Follow-up:* read LDS-pad/retile and `--ple-io direct`; A/B on IQ3_XXS
   GEMV/prefill attention and Qwen4 PLE (1–3 d each).
7. **femto-mini phase-2 pre-study.** `PrismML-Eng/llama.cpp` fork for
   `PTQ1_0`/`PQ2_0`/`dspark` Bonsai models (backends unstated); **Arcan**
   (RDNA 3 HIP Inkling-2-Mini: wave32 WMMA, fused tails, 2-stage LM head,
   DFlash2+UBTree); Project Maya `maya-ik2`; `bitnet.cpp` TL1/TL2 ternary LUT;
   superposed with Aether/Seppia Inkling-2-Mini entries. *Follow-up:* inspect
   the PrismML fork's quant/backends and Arcan's kernels before writing our
   Vulkan PTQ1_0/MoE path (1–2 d read).
8. **Serving small wins.** UnbiasedHalo (llama.cpp-compatible `/slots`, `/metrics`),
   SGLang (grammar/JSON-constrained decoding, RadixAttention), colibri (`coli mcp`),
   LMCache (KV persistence across RAM/NVMe), vLLM/SGLang paged/radix prefix caches.
   Our server has `/health`, `/v1/models`, chat/completions and one prefix track;
   `/metrics` + cache/prefix introspection is ~1 d; grammar/JSON ~1–2 wk.
9. **KV tiering / budget-flex options.** buun VBR KV, llamAmpere dynamic tiered KV
   (`--kv-tier`, `--kv-gpu-tokens`) on 8–24 GB, LMCache persistence, ExLlamaV3 2–8
   bit KV, TurboQuant fork `turbo2`–`turbo6`. Mostly CUDA; read for whether any
   generic format/eviction idea fits Qwen4 QSA history or Muse host KV before
   investing; our `q4` remains simple per-32 f16-scale (KIVI-style research only).
10. **Benchmark/parity hygiene.** Flash-MoE 2-bit headline had broken JSON
    tool-call formatting (4-bit ~4.36 tok/s; no licence); Kinetic warns to verify
    exactness per backend (Vulkan/`sm_89` edge cases); colibri claims strict
    zero-approximation parity; DGPP deterministic greedy. Our per-path ids/logits
    evidence stays the standard; do not generalise Vulkan parity across drivers.
11. **Unsupported/phase-2 landscape.** List names `nemochonk` (Seppia, Project
    Maya), `Inkling-2-Mini` (Aether, Arcan, Maya, Seppia), `GLM-5.2/5.3`,
    `DeepSeek-V4/V4.1`, `Kimi K3` (Rabbit, clean-room/no licence), `Qwen3.6-35B-A3B`
    (Seppia), `Qwen3.8-Flash-Next` (Gufo, PolyStrata). No help for `gemma4`,
    `lfm3`, `minicpm5_moe`, `laguna`, `llama`/Devstral, or Qwen3.5-DFlash.
    `KTransformers` (AVX2/AVX-512 + CUDA/ROCm hybrid MoE) is context for extending
    our Q4_K/Q6_K-only CPU-share; r99's IQ CPU-kernel/`G=4` GQA/`qsa_select`
    leads remain stronger than anything in this list.

**Claims re-checked against the list (no flips):** Qwen4 `blk.40` MTP deferred is
not contradicted; Muse DFlash CPU-verify is our implementation limit, not a general
one; GQA-shared slower has no RDNA2 counter-measurement in the list; PTQ1_0 has no
*upstream* GPU/Vulkan kernel (the PrismML fork exists, backend coverage unverified);
no Rust+Vulkan+RDNA2-8 GB engine appears in the list (Kinetic is a general Rust
Vulkan runtime; Citron is Ruby/C++/Vulkan; Arcan is C++/HIP), so the design thesis
in §3.4 stands.

**Attribution if any of these concepts are adopted:** add Magnitude (Apache-2.0),
Citron (MIT), Arcan (MIT), Strix (Apache-2.0), Radiance (Apache-2.0), Talus (MIT),
colibri (Apache-2.0), PrismML fork (MIT), AMD Loom (Apache-2.0/MIT), Hadrian Aether
(MIT) to the §4 borrow map; **do not copy** from Project Maya `src/qwen4moe/`
(`LicenseRef-Maya-Attribution-1.0`), Seppia (BUSL-1.1), Rabbit/Flash-MoE/Hypura (no
licence), or Halogen/LM Studio (proprietary). Concepts only; no code fetched.
