# Prior-art survey

Scope: open-source LLM inference engines relevant to a single-GPU, 8 GiB, Vulkan,
RDNA2 (`gfx1032`) target running MoE GGUFs. CUDA-specific implementation details are
ignored; where an engine is CUDA-only we extract concepts and say so. All licence
statements below come from the repositories' own READMEs / API metadata as fetched on
2026-12-17.

## 1. Summary table

| Project | Stack | Licence | Why it matters to us |
|---|---|---|---|
| **llama.cpp / ggml** | C/C++, CPU+CUDA+Vulkan+Metal | MIT | GGUF v3 format, K-quant layouts, tokenizer/chat-template metadata, Vulkan shader inventory (`flash_attn_prefill`, `flash_attn_decode_phase_1/2`, `flash_attn_mmq_funcs`, `flash_attn_dequant`, split-K reduce), modern MoE cache flags. Primary format + numerics reference. |
| **ik_llama.cpp** | C/C++ fork of llama.cpp | MIT | SOTA low-bit GGUF quants (IQK family, trellis-style), improved CPU/GPU MoE and prompt-processing ideas. Reference for extra quant formats later. |
| **ExLlamaV3** | Python + CUDA | MIT | EXL3 trellis quantization (2–4 bpw), paged KV, graph-captured decode. Concepts only (CUDA). |
| **Strata** (Niko1221) | C++/CUDA | MIT (per Basalt credits) | Original MoE-on-consumer-GPU engine; expert placement, host-RAM streaming. PolyStrata and Basalt both build on it. |
| **PolyStrata** | C++/Python + CUDA (+ second engine) | MIT | Three-tier expert handling (VRAM hot set, RAM cache, SSD), RAM-expert budget, expert placement, prompt cache, benchmark methodology. The 13 models run on the "PolyStrata engine"; Qwen3.8-Flash-Next runs on Strata's engine. |
| **RustingStrata** | **pure Rust**, Vulkan + CUDA + HIP | RustingStrata License 1.0 (source-available, no resale, share-alike) | **Closest architectural cousin**: pure-Rust GGUF engine, MoE experts beyond VRAM, Vulkan backend, calibration, OpenAI server. Its AMD docs give hard-won Vulkan-on-AMD facts. Read for design; do not copy code (licence). |
| **BigMoeOnEdge** | C++ on top of llama.cpp | Apache-2.0 | Planner that measures hardware/storage and decides weight placement; three tiers (VRAM, RAM, flash); auto-tuning. Concepts + methodology. |
| **Basalt** (jesdga95, aesoteric fork) | C++/CUDA | MIT | MoE engine with "permanent VRAM homes" for some experts, RAM-streamed rest, unified KV pool, STQ-Trellis mixed-bitrate quants, multi-tenant KV. Concepts; CUDA code irrelevant. |
| **seppia** | C++20 + CUDA | BUSL-1.1 (→ Apache-2.0 after 4 years) | **SealKV/`seal2` KV formats** (`k8v4`, `tq3/4`, `seal3/4/2`), per-expert GPU LRU slot cache on 12–16 GB cards, zero-VRAM host-mapped embedding tables. Concepts only (CUDA, BUSL). |
| **caldera** | C++/HIP (fork of Basalt) | MIT | Port of a MoE engine to AMD RDNA2/3/4 via HIP — evidence that the Basalt design maps onto RDNA2, though we stay Vulkan. |
| **plinth** | Rust/Tauri launcher | Apache-2.0 | Not an engine; launcher that chooses between llama.cpp/Strata/PolyStrata/Basalt. Useful ecosystem context only. |
| **Strata-HotRod / UnbiasedStrata / strata-manager** | C++/TS | MIT | Derivatives/utilities of Strata; no new technique needed for our target. |
| **Gufo** ([gufo-org/gufo](https://github.com/gufo-org/gufo)) | C++/HIP + Rust components, AMD Strix Halo (`gfx1151`, ROCm/HIP, 128 GiB unified) | MIT | Closest *peer engine* (fast-moving, Dec 2026): one model per use case with per-model kernels; **host-planned grouped MoE prefill** (routed GEMM tiles from per-layer expert counts); **prompt-prefix checkpoint cache** in RAM/disk for coding agents; **DFlash2 / built-in MTP speculative decoding** and n-gram prompt lookup; SSD expert streaming; quality-first rule ("an optimization that changes the output isn't one") and prefill/depth benchmark methodology. Concepts only: different GPU class, ROCm/HIP, unified memory; no code copied. |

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
IQ types when we add them (MIT, attribute).

### 2.3 ExLlamaV3 (MIT)
CUDA-only (Python + custom CUDA kernels). Relevant ideas: EXL3 trellis quantization
(2–4 bpw, learned/codebook-style), paged KV, CUDA-graph-captured decode. CUDA code is
out of scope; the trellis-quantization concept overlaps with SealKV and STQ. No code
borrowed.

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
- MoE engine for NVIDIA Ampere/Hopper/Blackwell: "unified KV pooling and RAM-streamed
  experts". Fork adds **permanent VRAM homes** for 100 % on-device experts, skips
  unused fetch scratch, and supports mixed-bitrate per-expert trellis packs
  (STQ-Trellis 1.5–4.0 bpw), multi-tenant KV isolation and TTL, read-only packs, and
  load-time full-rank overrides.
- caldera (MIT) ports Basalt to AMD RDNA2/3/4 via HIP — evidence the design generalizes
  to RDNA2, though via a different API than our Vulkan target.
- **Borrow:** "permanent VRAM homes + streamed remainder" slot model, read-only model
  packs (never write to the GGUF), explicit KV budgeting, multi-bitrate per-expert idea
  (useful if we later offer a mixed-quant expert arena).

### 2.8 seppia (BUSL-1.1; concepts only, no code)
- C++20/CUDA engine; relevant because it **names and measures the KV formats we care
  about** and demonstrates a low-VRAM expert cache in a CUDA graph.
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
