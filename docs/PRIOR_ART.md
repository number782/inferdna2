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

1. **Magnitude — Vulkan-capable GGUF MoE engine with the three things we defer
   (verified round 117).** One Rust/TS monorepo `magnitudedev/magnitude`
   (Apache-2.0; latest tag 0.3.51, not 0.3.44); **Seismic** is the kernel
   language/compiler/runtime, backends are CPU/Metal/CUDA/**Vulkan**; tiers
   VRAM → host RAM → file (`O_DIRECT`/`F_NOCACHE`). Prefetch is a measured
   **interest ledger**, not a single confidence gate: front-ring ahead/verify
   rows, token/bigram/span routing history (16 MiB host tables), and cross-layer
   co-activation `P(e_{L+1}|e_L)` (top-16, `seen≥2`), issued while a step waits
   on storage with idle PCIe. Gate is **economic**: `saving = p·s_demand − w_net`,
   admit iff `p ≥ w_net/s_demand` (`None` rejects even p=1.0; a measured
   drive-bound test admits p≈0.511, resident-bound p=0.15). Waste is tracked
   (issued/fell/cancelled/used/unused by source/depth); carryover charges
   `(1−p_eff)`; kernel gate-ahead hints are legacy/unwired. Auto-tune: on-device
   per-kernel-entry search in a separate process before load (60 s budget, no
   search on load), workload-matched (prefill/decode at 4k/64k), keyed by
   device+driver+toolchain+shapes. KV flex: KV slabs + expert bank share one
   granule pool; retained prefixes yield to claims; context fallback = largest
   fitting pow2 (floor 32K). Prefix cache: multi-entry path-keyed tree with
   shared physical rows, 2048-token checkpoints, worth
   `saved_tokens·(hits+1)/(lookups+2)`, least-worth eviction. Vulkan is real
   (1.3, 32 KiB LDS, `VK_EXT_memory_budget`, integer dot, RDNA1+ native 32-wide)
   but **not tested on gfx1032**; installer caveat stands (build from source).
   *Follow-up:* offline replay on Qwen3-30B/Qwen4 route traces → precision/
   recall + economic gate (2–4 d), then wire next-layer prefetch (1–2 wk); read
   the auto-fit formula; no RX 6600M execution yet.
2. **Citron → Citri — the only Vulkan Qwen4-35B-A3B engine in the list (verified
   round 117).** Now `kazuho/citri-qwen4-rx7900xtx` (MIT, release 0.1.4,
   2026-12-23; Citron became the Citri runtime with per-hardware engines):
   Ruby + C/C++ + Vulkan, RDNA 3 `gfx1100`, 256K, GSQ-RCO-IQ3_XXS; the macOS
   branch is a separate Metal/hybrid/`--mtp` engine. Speculation is **DFlash2
   default-on with an 0.8 GB drafter** (gufo-org/RadixArk; 5 layers, block 8,
   2048 ring, selector rank 256/top-16, taps at blocks 20/24/28/32/36, width 8
   default 2/4/8, verify 1..8 rows incl. anchor). "Deferred-commit drafting" is
   **not a draftless scheme**: `commit(count, defer:true)` stores the
   accepted-prefix restore and folds it into the *next* target submission (one
   `vkQueueSubmit`/host wait per round; `qwen4_verifier.rb`, commit `c4465db`);
   no draftless scheme exists in full history. `--looped` = three-pass quality
   adapter; `--langfix` = token table. QSA uses power-of-two chunk/tails and a
   radix top-k cutoff; dense/indexer/attention WMMA paths are non-transferable,
   but the non-matrix `attention_tile`/`qwen4_sparse_tiles` geometry and Q8 head
   layout (68 words vs our 72) are relevant. *Follow-up:* deferred-restore
   scheduling is a small verifier trick (1–3 d); DFlash2-for-Qwen4 is real but
   needs a resident ~272 MiB Q8 drafter + 242.5 MiB selector tables → 8 GB fit
   is the deciding risk (see 4); compare Vulkan shader/scheduling layout with
   `Qwen4Gpu`.
3. **Qwen4 QSA prefill / attention — verified, and headless prefill is done.**
   PolyStrata (MIT): tiled FP32 QSA scorer (32 rows × 64 pools) + 4-pass radix
   top-k is bit-for-bit; on RDNA1 RX 5700 XT 8 GB (HIP) indexer+top-k
   104.3→30.4 s and prompt 462.6→589.5 tok/s (+27.4 %) at 157,755 tokens;
   gfx103x FP32 tiling 32/128/16/8 measured +15 % at 128K on RX 6900 XT
   (RDNA2 Qwen4 hardware run pending). Our old `qsa_select` was O(n_pool²) at
   4k–32k; **round 124 replaced it** with our own tiled scorer
   (`qsa_select_score`, one thread/pool over a WG grid) + 4-pass 8-bit radix
   top-k (`qsa_select_topk`, top 512 pools, ties by index): CPU-validated sets
   at 513/525/1024/2048/4096/8192 pools; per-call bench 0.64→0.33 ms/layer at
   1024 pools, 1.58→0.62 at 2048, 4.89→0.79 at 4096, 15.28→3.32 at 8192
   (host-visible bench pool; production pool device-local); default for sparse
   `n_pool >= 512`; **round-125 e2e:** 4096-token prompt prefill 113.68→
   110.36 s (−2.9 %), decode 34.8→31.3 ms, output identical; 2058
   52.77→52.56 s, identical. **Round 126:** 8000-token prompt ctx 8192 =
   299.2 s prefill / 32.9 ms decode / `" The capital"` under external load; own
   row-oriented 8-heads/KV kernel `qsa_attend_rows` validated (≤5.2e-7) and
   bench 1.28–1.30× split4 attention dispatch at 2040/2050 cells. **Round 128:**
   quiet rows off→on e2e: 2058 −2.4 %, 4096 109.2→104.8 s (−4.0 %), 8000
   224.1→213.3 s (−4.8 %), outputs identical; **default on** (`=0` off); long
   prompts rows+radix on: 8000 213.3 s/32.2 ms, 16000 451.8 s/34.5 ms (`" The
   capital"`), 32000 1026.5 s/41.2 ms (`" is Paris"`); batched-prefill + MTP/DFlash2 assessment
   written ([qwen4_batch_mtp_assessment.md](../tools/ref/qwen4_batch_mtp_assessment.md):
   batch B=16 target 12–20 s; r129 dense `batch_project` primitive; r130 e2e
   GDN-batch path 2058 46.6 s / 4096 96.6 s (−7.8/−7.1 %, identical), remaining
   mHC/QSA/router/shared + grouped MoE; MTP blk.40 30 tensors/464 MiB;
   DFlash2 memory fits, MTP first). Strix "QSA
   FP32 strip budgets" = key-chunk byte budget (16 query rows × 64-key strips;
   BF16 pool runs `clamp(strips/64,1,4)`, FP32 pool half the strips; 35 KiB
   LDS/241 VGPR on RDNA3.5, so concept only for 32 KiB LDS). "Looped Qwen4" is
   a three-pass quality adapter (~1.8× prefill compute), not a prefill win;
   Talus "Prompt-Split" is a Loop4-HC looped prompt/generation depth split
   (prompt still runs every pass; slower than stock), not prefill batching;
   Strix "Wave32 DPP zero-spill prefill attention" is DPP reductions +
   zero-spill VGPR/occupancy policy + four-row union-tiled QSA attend
   (compile-covered only, not device-run). **Done round 117:** non-final
   prompt tokens skip the 248,320-logit head + readback + wait (deferred queue
   drained before next host upload): 512-token A/B 14.79→13.54 s; 2058-token
   62.36→57.20 s (−8.3 %, 5.2 s), greedy ids identical; decode unchanged.
   *Done round 122 (own kernel, not from prior code):* split-K QSA attention
   (4 splits/head, 64 WGs, partials + merge, q8, `n_sel>=64`) — per-layer
   bench 2.40→0.89 ms at 2040 cells; 2058 prefill 56.9→52.6 s, decode
   36.7→32.7 ms; outputs identical. *Also round 123:* `response_format:
   json_object` constrained decoding (own byte FSM + per-state allowed-token
   mask; root object only; streaming; syntax-only; no schema/tools; Qwen3-0.6B
   live). *Also round 124:* tiled-scoring + 4-pass radix top-k
   `qsa_select` (sparse `n_pool >= 512`; bench 0.64→0.33 ms/layer at 1024,
   4.89→0.79 at 4096, 15.28→3.32 at 8192; sets CPU-validated; r125 4096 e2e
   prefill 113.7→110.4 s, decode 34.8→31.3 ms, same output). *Also round
   126:* 8k prompt e2e 299.2 s; `qsa_attend_rows` bench; batched/MTP/DFlash2
   assessment; prefetch replay verdict TUNE; femto PTQ1_0+FWHT slice; tools +
   FSM fuzz. *Round 128:* rows default on + quiet 4k/8k/16k/32k e2e. *Round 129:*
   `batch_project` dense primitive; `json_schema` subset + Qwen4 live tools/
   prose; prefetch held-out kills r127 positive (xlayer_all −0.245 ms/tok,
   LOPO 0; token/bigram +0.19/+0.14, eviction negative) → TUNE. *Round 130:*
   Qwen4 batch e2e GDN path (`INF_QWEN4_BATCH=1`, 2058 −7.8 %, 4096 −7.1 %,
   batched mHC slower/reverted); Qwen3 cache tuning (`--expert-cache-mib
   6144`/auto-fit, 69–70 slots, −3–4 %, identical ids; policy tweaks no gain);
   `n` choices; femto full GPU forward prototype (5× CPU, not wired). *Round
   131:* Qwen4 QSA/mHC batch attempts negative (+2.2–2.7 s vs r130 batch) →
   reverted; incremental tool-call streaming + token-id history; femto GPU
   engine + cache (143–145 ms/tok, Hello 16/16, `--femto-gpu`); Muse opt-in GPU
   verify/prefill (p2 verify −27 %, 16-gen −17 %). *Round 132:* Qwen4 batch
   default ON ≥24 tokens + device-local scratch (2058 46.3 s; scratch
   neutral-to-small); femto speed round (121–124 ms/tok Hello16, merged
   phase2+phase1 submit, pool 3072); Muse prefill m≤16 gate (LDS GEMM variant
   reverted, parity-clean but not a win); Qwen3 cache default 6144 validated on
   Q4_K_M (41 slots); JSON Schema const/length/exact numeric bounds/property
   counts; streaming logprobs; token-history non-canonical Qwen4 demo (+23
   cached). *Next:* Qwen4 QSA wq+wo with device-local prep/BF16 batch GEMM,
   multi-row mHC-down, grouped MoE; femto head/readback + upload overlap; Muse
   aligned/8-token-tile GEMM + near-tie sweep; tool_choice / n>1 streaming /
   echo / general schema; MTP verify. *Round 133:* Qwen4 QSA fast path
   landed (2058 45.0→41.5 s −7.8 %, 4096 96.9→86.9 s −10.3 %, snapshots
   PASS); femto upload overlap + default GPU (Hello16 144.8→120.9 ms/tok
   −16.3 %, replay fix); Muse packed Q4_K DFlash draft (draft −22 %, 16-gen
   −8.2 %, 2.5 GiB RAM); serving n>1 streaming, tool_choice enforcement,
   echo, tool-call history; JSON Schema pattern/format/multipleOf/
   uniqueItems/scalar unions + whitespace cap (live 53/53); Qwen3 128-gen
   6144 validation (ids identical, misses −18 %); Qwen35 MTP rollback fix +
   batched verify negative/reverted. *Round 134:* Muse GPU verify default-on with auto gate + near-tie rollback
   fallback (19/19 exact; p2 DFlash n16 gen −10.8 %/verify −14.7 %); completions
   `echo`+`logprobs` prompt-position logprobs (token-by-token replay; first
   prompt null; drift ≤0.036/≤0.002, greedy/top-1 equal); Qwen3/Qwen3-MoE
   think-turn raw full-turn history (ON cached 168 vs OFF 22; Qwen4/Qwen3.5
   excluded by template evidence); JSON Schema object/array anyOf/oneOf/allOf
   + `\p{...}`/`\b` (live 54/54 + 16/16); donor snapshot sharing measured not
   worth it (restore 14.8 ms/4.4 % wall); femto 64-gen/pool validation (4096
   unsafe; 3584 0 evictions no gain; keep 3072); Qwen35-MoE batched-MTP retry
   negative (+7.6 % aggregate; k-adaptation/resident/catch-up patch saved;
   default sequential). *Closed/parked:* Qwen4 MTP/DFlash2
   (blk.40 + batched verify + no oracle), grouped MoE/mHC-down/u64 cache
   offsets, Muse verify default-on (near-tie) / draft-on-GPU (VRAM), donor
   snapshot sharing, prompt-position logprobs.
4. **Qwen4 speculation alternatives are moving outside `blk.40` MTP.** DFlash2
   for Qwen4 is real: RadixArk `Qwen4-35B-A3B-Dflash2` 0.8 GB (Apache-2.0, pin
   `162f0a55…`, config/LICENSE verified), gufo-org GGUF conversion
   (BF16/Q4_K_M); Talus runs DFlash2 default (104.3/129.5/172.3 vs MTP
   102.4/110.9/153.7 tok/s on gfx1151); Radiance finds MTP depth 2 best on
   R9700 (138→215 tok/s). **8 GB is the deciding risk, not acceptance:** Q8
   drafter ~272 MiB device weights + 242.5 MiB host-visible selector tables
   (Talus +542 MiB Q8 / +414 MiB Q4_0); streaming 272 MiB/round at 6.5 GB/s
   ≈42 ms is not viable, so it must be resident and competes with dense weights
   + 90 expert slots + QSA state. Our `blk.40` MTP lives in the host expert
   arena and streams only ~15 MB/draft (VRAM≈0); r94 estimate 1.2–1.35× once
   verify is batched. DFlash2 external yields are stronger (Citron 2.9–3.8
   emitted tokens/round; Talus 2.0–2.5) but `blk.40` acceptance on our
   GSQ-RCO file is unmeasured (llama.cpp MTP produced wrong tokens on this
   conversion, r94). *Decision:* build batched verify first; MTP first unless
   ≥0.3 GiB VRAM is free at ctx 4096; DFlash2 second; deferred-commit restore
   scheduling is a 1–3 d verifier add-on either way.
5. **llama.cpp: the list's additions are already in our pinned tree.** Pinned
   `70138320` vs master `8fc6620` (2026-12-23): delta only 20 commits, 0
   behind; no femto/prism/HRX/prefix/MoE-cache changes after the pin.
   `--moe-cache-fit`: dry-run model-level fitter (64 MiB guard band, ubatch/
   batch ladder; in-graph ops CUDA-only; Vulkan lookup/fill/book PRs #34984 and
   CPU-share #34968 open → Vulkan host fallback). Shared-prefix slots: PR
   #32358 merged 2026-12-17 — busy-donor prefix sharing (`copy_prefix_to`,
   shared KV cells, checkpoint reuse, wait only if ≥256 tokens saved) + global
   `server_prompt_cache` (`--cache-ram` 8192 MiB, `--cache-disk`,
   `--cache-idle-slots`, `find_better` by LCP/f_keep/f_sim); cell freeing can
   change another slot's logits. HRX/Loom: `GGML_HRX` default **OFF**,
   experimental TinyStories/F32–BF16 scope (#32700/#34843 merged, #35134 open).
   `am17an/llama.cpp` branches are stale; live previews are PRs #34984/#34968/
   #33327. Upstream femto/prism unchanged: no `weight_block_sizes`/`attn_rel`/
   inkling whitelist; `PTQ1_0` CPU+SYCL only; has `QWEN4EXP`, `INKLING2`,
   `INKLING2_LOOP`, `DFLASH`/`DFLASH2`, `DSPARK`, `PTQ1_0` type 143.
   *Follow-up:* multi-track prefix using donor-slot sharing + worth eviction
   (3–5 d), compare `--moe-cache-fit` with our `VK_EXT_memory_budget` auto-fit.
6. **Wave32/LDS/attention tuning signals (adjacent, mostly not RDNA2).** Arcan
   (RDNA 3 HIP) contributes fused tails and a 2-stage LM head; Radiance
   `libr2d` covers **gfx1032** (wave32 VALU, no matrix cores, no bf16 at all,
   64 KiB LDS, no async global→LDS copy) but its QSA kernels are
   libr4d/libhalo, and there is no RDNA2 Qwen4 run. Radiance `docs/QSA.md` is
   the best independent QSA spec: exactness bound 2051; 8-row union tiling
   (neighbours share 53–73 % of pages; R9700 2.81→1.59 ms at 10K) but only
   exact-to-rounding and "no faster within 0.5 %" served; selector chunks find
   local top-k then merge, exact. Strix/Talus/Nathanw1014/Libosmos are
   gfx1151/RDNA3.5/Linux-RADV or compile-only and do not automatically transfer
   to gfx1032/Windows/Adrenalin.
7. **femto-mini phase-2 pre-study — verified round 117.** `PrismML-Eng/llama.cpp`
   (`prism`, MIT, pin `d9963a7`): **real Vulkan PTQ1_0 shaders**
   (`mul_mat_vec_ptq1_0.comp` f32/f16 dequant; `mul_mat_vecq_ptq1_0.comp`
   q8_1 integer-dot gated on `VK_KHR_shader_integer_dot_product`; on AMD
   k<2048 stays f32 → `ffn_gate_up` 2304 eligible, `ffn_down` 1152 f32; `CG=3`
   "measured best on RDNA2" claim, no RDNA2 numbers); backends CPU/CUDA/HIP
   (generic)/Vulkan/SYCL/Metal; PTQ1_0 = type 143, same 28-B block/element map
   as our oracle; `PQ2_0`=142. It has **no Inkling arch**, no
   `weight_block_sizes`, no 32-wide FWHT (64..8192 only), sign widths fail
   `1152 % block_size` → **cannot load femto**; upstream PTQ1_0 remains
   CPU+SYCL only. Arcan (MIT, RDNA3 HIP Inkling-2-Mini, v0.36): same
   architecture/semantics (clip 22.6274/8, tau 8192/0.1, conv4, 48 visits,
   4 loop streams rank 64, 40 sliding + 8 global visits) but dense Q8_0/BF16
   and experts {Q8_0,Q5_K,IQ4_NL,NVFP4}, no PTQ1_0/prism → un-folded GGUFs
   only; 2-stage Q2→Q8 LM head is bit-exact (0.633→0.207 ms) and per-visit
   fusion transfers. Project Maya `maya-ik2` (MIT, CUDA+HIP, no Vulkan;
   no PTQ1_0/Q3_K/prism) independently agrees on Inkling-2-Mini semantics.
   BitNet TL1/TL2 are CPU LUTs for 2-bit I2_S, not PTQ1_0 (low relevance).
   *Next (phase 2):* port our own Vulkan PTQ1_0 GEMV pair (f32/f16 exact +
   q8_1 integer dot) first — PTQ1_0 is 86.6 % of tensor bytes and a token reads
   ~669 MB at 48 visits; add **32-wide FWHT** (`ffn_down` block 32; fork's
   Vulkan FWHT starts at 64); verify golden blocks vs `femto_cpu`; Arcan
   2-stage head + 40/8 KV layout + per-visit fusion; estimate ~1.8 GB/token
   uncached traffic (loop re-reads core 3×). No GPU execution yet.
8. **Serving small wins.** UnbiasedHalo (llama.cpp-compatible `/slots`, `/metrics`),
   SGLang (grammar/JSON-constrained decoding, RadixAttention), colibri (`coli mcp`),
   LMCache (KV persistence across RAM/NVMe), vLLM/SGLang paged/radix prefix caches.
   **Done round 119:** `/slots` (snapshot pool + counters, JSON) and `/metrics`
   (Prometheus text) on our server. Round 118 added the multi-track prefix pool.
   Still open: grammar/JSON-constrained decoding (~1–2 wk), token-id history
   for assistant-boundary reuse; optional snapshot persistence landed round 120
   (`INF_SNAP_DIR`, our own format; no KV-cell sharing).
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

**Round-117 verification (deep reads; three reports):**
[scan_qwen4_prefill_spec.md](../tools/ref/scan_qwen4_prefill_spec.md),
[scan_magnitude_llama.md](../tools/ref/scan_magnitude_llama.md),
[scan_femto_prior.md](../tools/ref/scan_femto_prior.md). Fetched repos are pinned
by commit in those reports; clones live under `tools/ref/scan_work/` (ignored);
no source copied (short quotes/concepts only, MIT/Apache; no BUSL project used).
They reframe four list claims: Citron "deferred-commit drafting" (→ DFlash2
default-on + deferred prefix-restore in the verifier), Talus "Prompt-Split"
(→ Loop4-HC looped depth split, not prefill batching), PolyStrata "Looped Qwen4"
(→ three-pass quality adapter), Strix "wave32 DPP zero-spill prefill attention"
(→ DPP reductions + VGPR policy + 4-row union tile, compile-covered only), and
resolve PrismML backends (Vulkan existing; **no Inkling support**). Qwen4
`blk.40` MTP deferred is not contradicted; DFlash2-for-Qwen4 is real but costs
~272+242.5 MiB resident on 8 GB; GQA-shared slower has no RDNA2 counter-
measurement (Radiance's 8-row union test was R9700, exact-to-rounding, not
served-faster); "no upstream GPU PTQ1_0 kernel" holds for upstream llama.cpp
(the PrismML fork has Vulkan/CUDA/Metal/SYCL/HIP-generic/CPU, still no Inkling);
no Rust+Vulkan+RDNA2-8 GB engine appears in the list, so §3.4 stands.

**Attribution if any of these concepts are adopted:** add Magnitude (Apache-2.0),
Citron (MIT), Arcan (MIT), Strix (Apache-2.0), Radiance (Apache-2.0), Talus (MIT),
colibri (Apache-2.0), PrismML fork (MIT), AMD Loom (Apache-2.0/MIT), Hadrian Aether
(MIT) to the §4 borrow map; **do not copy** from Project Maya `src/qwen4moe/`
(`LicenseRef-Maya-Attribution-1.0`), Seppia (BUSL-1.1), Rabbit/Flash-MoE/Hypura (no
licence), or Halogen/LM Studio (proprietary). Concepts only; no code fetched.

**Round-117 implementation:** the headless-prefill change (skip final mHC/
lm_head + logits readback for non-final prompt tokens, drain deferred queue
before next host upload) is our own code in `qwen4_cpu.rs`/`qwen4_gpu.rs`; the
idea came from the scan's observation that `prefill` called `step` per token.
No external code was copied. Result: 512-token A/B 14.79→13.54 s, 2058-token
62.36→57.20 s, outputs identical.
