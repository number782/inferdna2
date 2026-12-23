# List of LLM Inference Engines (NON-EXHAUSTIVE, AI GENERATED, EYEGOR UNFRIENDLY)

> **Last Veracity Audit:** 2026-12-23, MAY CONTAIN ERRORS
>
> **Verification Legend:**
> - `[VERIFIED]` — Checked against live repository metadata, `README.md`, `LICENSE`, or release state (including entries grounded via `git ls-remote` in `patch-mining.md`).
> - `[UNVERIFIED]` — Carried from general catalog knowledge; requires a live repo/HEAD/license check before relying on status or feature claims.
> - `[CLEAN-ROOM ONLY]` — Non-permissive (`BUSL-1.1`) or proprietary/closed-source license; benchmark or concept reference only (**zero code ports or mirrors**).
> - `[QUIET]` — Public repo with no recent commits (static reference).
> - `[MAINTENANCE]` / `[ARCHIVED]` — Officially in maintenance mode, deprecated, or archived read-only (grouped in Section 8).
>
> **Editorial & Engineering Ethics:**
> 1. **Plain, falsifiable descriptions only:** No marketing superlatives ("unmatched", "ultra-fast", "peak", "near-ideal"). State architecture, target hardware, and scope factually.
> 2. **Source-first & supply-chain hygiene:** When deploying any engine locally, build from audited, pinned source commits rather than opaque prebuilt binaries, one-click installers (`curl | sh`), or auto-updating launchers. Audit build scripts, server wrappers, and default network binds (`0.0.0.0`) before staging.
> 3. **License & attribution clarity:** Non-permissive, dual-licensed, or attribution-encumbered engines are explicitly tagged.

---

## 1. High-Throughput Production & Datacenter Serving Engines

### Continuous-Batching & Paged-KV Runtimes

- **vLLM (`vllm-project/vllm`)** `[VERIFIED]` *(Apache-2.0)* — Python/C++ serving engine built around PagedAttention, continuous batching, speculative decoding, and multi-vendor GPU/accelerator support (including `vllm-project/vllm-ascend` and ROCm builds).
- **SGLang (`sgl-project/sglang`)** `[VERIFIED]` *(Apache-2.0)* — Serving runtime featuring RadixAttention prefix caching, low-overhead CPU scheduling, and structured JSON/grammar-constrained decoding.
- **TensorRT-LLM (`NVIDIA/TensorRT-LLM`)** `[VERIFIED]` *(Apache-2.0)* — NVIDIA's compiler and C++ inference runtime targeting FP8/FP4/INT4 execution, in-flight batching, and multi-GPU tensor parallelism on NVIDIA GPUs.
- **NVIDIA Dynamo (`ai-dynamo/dynamo`)** `[VERIFIED]` *(Apache-2.0)* — NVIDIA's disaggregated prefill/decode datacenter serving framework (distinct from **Triton Inference Server**, `triton-inference-server/server`, which is a general multi-framework model server often paired with Dynamo).
- **LMDeploy (`InternLM/lmdeploy`)** `[UNVERIFIED]` *(Apache-2.0)* — OpenMMLab's inference toolkit powered by TurboMind, supporting persistent batching, W4A16/KV8 quantization, and multimodal serving.
- **LightLLM (`ModelTC/lightllm`)** `[UNVERIFIED]` *(Apache-2.0)* — Python inference framework using token-wise KV cache management (`TokenAttention`) and asynchronous high-concurrency scheduling.
- **Sonar (`dphnAI/sonar`)** `[VERIFIED]` — Continuation/rebrand of the archived `PygmalionAI/aphrodite-engine` vLLM derivative.
- **TokenSpeed (`lightseekorg/tokenspeed`)** `[VERIFIED]` *(MIT)* — Production inference engine by the LightSeek Foundation targeting long-context agentic workloads across NVIDIA (CUDA 13), AMD (ROCm / Instinct), and Ascend NPUs; pairs a C++ finite-state-machine scheduler, Python execution plane, pluggable kernel registry (including MLA), and Rust `SMG`/Dynamo msgpack entrypoint.
- **MAX (`modular/max`)** `[UNVERIFIED]` — Modular's kernel-level serving framework targeting CPUs and GPUs with OpenAI-compatible `max serve` endpoints and support for custom architectures and diffusion models.

### Disaggregated & Distributed KV-Cache Layers

- **Mooncake (`kvcache-ai/Mooncake`)** `[UNVERIFIED]` *(Apache-2.0)* — Disaggregated prefill/decode serving architecture pooling distributed CPU/DRAM/SSD resources into a cluster-wide KV cache (`Transfer Engine`).
- **LMCache (`LMCache/LMCache`)** `[UNVERIFIED]` *(Apache-2.0)* — KV-cache persistence and sharing layer extending vLLM/SGLang across GPU, CPU RAM, local NVMe, and Redis/NIXL storage.
- **NIXL (`ai-dynamo/nixl`)** `[UNVERIFIED]` *(Apache-2.0)* — NVIDIA Inference Xfer Library for point-to-point KV-cache block transfer between disaggregated prefill and decode nodes.

---

## 2. Universal Local C/C++ Runtimes & `llama.cpp` Ecosystem

### Core Upstream & Packaged Distributions

- **`ggml-org/llama.cpp`** `[VERIFIED]` *(MIT, `v1.2.0`+)* — C/C++ inference engine defining the GGUF format, supporting CPU, CUDA, ROCm, Vulkan, Metal, SYCL, and OpenAI-compatible serving; includes `--moe-cache-fit`, shared-prefix slots, and static `ggml-hrx` / Loom linking.
- **`mozilla-ai/llamafile`** `[VERIFIED]` *(Apache-2.0 / MIT patches, `v0.10.7`)* — Cosmopolitan Libc packaging of `llama.cpp` compiling engine code and multi-architecture CPU/GPU backends into a single portable executable.
- **Ollama (`ollama/ollama`)** `[VERIFIED]` *(MIT)* — Local model manager and background daemon wrapping `llama.cpp` (plus custom Go/GGML runners) with a model registry and REST API. *(Note: ships a turnkey installer/daemon; audit before unattended use.)*
- **KoboldCpp (`LostRuins/koboldcpp`)** `[UNVERIFIED]` *(AGPL-3.0)* — Self-contained `llama.cpp` distribution bundling a web UI, context-shifting memory management, image/audio pipelines, and multi-API endpoints.
- **Jan (`janhq/jan`)** `[VERIFIED]` *(AGPL-3.0)* — Local-first desktop runtime integrating `llama.cpp` and MLX directly behind an OpenAI-compatible API *(replaces the archived `cortex.cpp` backend)*.
- **LM Studio (`lms` / `llmster`)** `[VERIFIED]` `[CLEAN-ROOM ONLY]` *(Proprietary)* — Closed-source desktop and headless CLI runtime orchestrating `llama.cpp` and MLX backends.
- **GPT4All (`nomic-ai/gpt4all`)** `[UNVERIFIED]` *(MIT)* — Cross-platform local inference app and C++ backend library (`llmodel`) targeting consumer CPUs and GPUs offline.
- **LocalAI (`mudler/LocalAI`)** `[UNVERIFIED]` *(MIT)* — Self-hosted OpenAI-compatible API server wrapping `llama.cpp`, vLLM, transformers, and audio/image backends.
- **`am17an/llama.cpp`** `[UNVERIFIED]` — Active dev fork from a core CUDA/CPU contributor; watched as an early preview of upstream-bound CUDA MoE caching and hybrid offload PRs prior to landing in `ggml-org/llama.cpp`[cite: 4].
- **llama-swap (`mostlygeek/llama-swap`)** `[UNVERIFIED]` — OpenAI-compatible proxy/router for `llama-server` and multi-head setups providing automatic model switching and capacity-aware selection on single-node deployments *(orchestrator rather than standalone inference engine)*[cite: 3, 5].
- **NobodyWho** `[UNVERIFIED]` — Cross-platform Rust local GGUF inference engine shipping bindings for Kotlin, Python, Swift, React Native, Flutter, and Godot.

### High-Signal `llama.cpp` Forks (Quantization, KV Compression & Hardware Tuning)

- **`ikawrakow/ik_llama.cpp`** `[VERIFIED]` *(MIT)* — Diverged `llama.cpp` fork (since Aug 2024) adding hybrid CPU+GPU MoE paths, `IQ1_KT`–`IQ4_KT` / Gyro Trellis quants, `NVFP4_KS`, and `--moe-cache-cpu-share`.
- **`spiritbuun/buun-llama-cpp`** `[VERIFIED]` *(MIT)* — Experimental `llama.cpp` fork featuring default-on VBR KV (`-ct vbr`, `--vbr-vram`, `--vbr-floor`), auto CUDA MoE VRAM reserves, and low-RAM `mmap` prefetch suppression.
- **`JakeATX/llamAmpere`** `[VERIFIED]` *(MIT, `v0.9.1.2`+)* — `llama.cpp` fork tuned for NVIDIA Ampere (`sm_86`) 8–24 GB GPUs featuring `--moe-cache`, bounded RAM + direct SSD streaming (`--moe-ram-mib`), 4-bit `SJ-KVaRN` KV, and Dynamic Tiered KV (`--kv-tier`, `--kv-gpu-tokens`).
- **`TheTom/llama-cpp-turboquant`** `[VERIFIED]` *(MIT)* — TurboQuant KV cache (`turbo2`–`turbo6`) and weight (`TQ3_4S`/`TQ4_1S`) quantization fork; lags mainline `qwen4` support.
- **`AtomicBot-ai/atomic-llama-cpp-turboquant`** `[VERIFIED]` `[QUIET]` *(MIT, `engine-development`)* — SSD-based expert streaming fork of `llama.cpp` with `--engine-budget-mib`; quiet since Dec 2026 as active Qwen4 work moved to `AtomicBot-ai/atomic-engine`.
- **`halo-box/strix-llama.cpp`** `[VERIFIED]` *(MIT)* — Community `llama.cpp` fork for AMD Strix Halo (`gfx1151`, RDNA 3.5) with Vulkan RADV mat-vec batch chunking, ROCm/HIP path, MTP, and AMD Loom (HRX) integration.
- **`Nathanw1014/strix-halo-llamacpp`** `[VERIFIED]` `[QUIET]` *(MIT)* — Strix Halo (`gfx1151`) Vulkan RADV FlashAttention and MoE-prefill tuning fork (wave32 retile, LDS pad tuning, quantized KV depth scaling).
- **`PrismML-Eng/llama.cpp`** `[VERIFIED]` *(MIT, `prism`)* — Specialized `llama.cpp` fork for PrismML's 1-bit/ternary Bonsai models (`PQ2_0`, `PTQ1_0`, `dspark`).

---

## 3. Consumer GPU Quantization Engines & Kernel Libraries

### Inference Engines & Wrappers

- **ExLlamaV3 (`turboderp-org/exllamav3`)** `[VERIFIED]` *(MIT, `v1.7.5`)* — Consumer GPU quantization and inference library supporting CUDA (`sm_75+`) and ROCm 10 RDNA (`gfx10+`) with custom EXL3 trellis quantization and 2–8 bit KV caches.
- **`vcruz305/exllamav3-amd`** `[VERIFIED]` `[QUIET]` *(MIT)* — Earlier Strix Halo (`gfx1151` / RDNA 3.5) port of ExLlamaV3 (WMMA GEMV, grouped MoE, LDS fix, `int8` mixers, MTP); largely superseded by upstream `exllamav3` ROCm 10 support.
- **TabbyAPI (`theroyallab/tabbyAPI`)** `[VERIFIED]` *(MIT)* — FastAPI OpenAI-compatible server wrapper for ExLlamaV3 supporting tensor parallelism, speculative drafting, and dynamic LoRA loading *(EXL2 deprecated)*.
- **GPTQModel (`ModelCloud/GPTQModel`)** `[VERIFIED]` *(Apache-2.0)* — Post-training quantization and inference toolkit superseding `AutoGPTQ`, supporting Marlin, ExLlama, and Triton kernels for low-bit models.

### Kernels & Quantization Research Libraries (Not Standalone Serving Engines)

- **Marlin (`IST-DASLab/marlin`)** `[VERIFIED]` *(Apache-2.0)* — FP16xINT4 mixed-precision CUDA GEMM kernel suite integrated into vLLM, SGLang, and GPTQModel.
- **AQLM (`Vahe1994/AQLM`) / QuIP# (`Cornell-RelaxML/quip-sharp`)** `[UNVERIFIED]` *(MIT)* — 2-bit vector-quantization and lattice-codebook research libraries and kernels rather than full serving engines.

---

## 4. Hybrid CPU+GPU, Tiered MoE & Disk-Streaming Engines

- **KTransformers (`kvcache-ai/ktransformers`)** `[VERIFIED]` *(Apache-2.0, `v0.7.0`+)* — Hybrid inference and MoE LoRA/SFT framework supporting AVX2/AVX-512 CPUs (Intel & AMD), CUDA, ROCm, Intel Arc, and Ascend NPUs for large MoE models.
- **PowerInfer (`Tiiny-AI/PowerInfer`)** `[VERIFIED]` *(Apache-2.0)* — Locality-aware hybrid CPU+GPU engine exploiting neuron activation sparsity to place hot neurons on GPU and cold neurons on CPU. *(Note: PowerInfer-2 is a smartphone flash-streaming research architecture rather than a standalone open-source runtime.)*
- **Basalt (`jesdga95/basalt`)** `[VERIFIED]` *(MIT)* — C++/CUDA tiered MoE engine (Strata lineage) targeting NVIDIA Blackwell (`sm_120`) with OpenAI/Anthropic APIs, VRAM+RAM expert overflow, and `.basalt` v2/v3 packs.
- **Hadrian Aether (`hadrian-labs/aether`)** `[VERIFIED]` *(MIT, `v1.0.0`+)* — C++/CUDA fork of `jesdga95/basalt` by Hadrian Labs targeting NVIDIA Blackwell (`sm_120` / `sm_121`) with self-contained `.aether` (`AETHERMF v2`) packs (`qwen4exp`, `deepseek41`, `inkling2`), calibrated `--expert-profile` tiering, dynamic ViT staging (`--vision dynamic`), DFlash2 drafting, and OpenAI/Anthropic APIs.
- **`KurrynDev13/Basalt-Ada`** `[VERIFIED]` *(MIT, `v0.10.0-ada.1`)* — Active NVIDIA Ada Lovelace (`sm_89`) fork of `jesdga95/basalt` adding native `sm_89` FP4/INT8/W4A16 kernels, `hc_fused` `cp.async`, `--ple-io direct`, `k8v4` paged KV, and mixed expert quants.
- **`Ex3c4Def/basalt_ada` (`fork_4090`)** `[VERIFIED]` *(MIT)* — Ada (`sm_89`) fork of `jesdga95/basalt` synced to `0.10.0+75` with custom `sm_89` Qwen4 persistent decode kernels *(note: `main` is frozen at `0.3.0`; track `fork_4090`)*.
- **`tyoung515-svg/BrackWhale`** `[VERIFIED]` *(MIT)* — Blackwell (`sm_120`) NVFP4/FP8 + Lite DFlash 2 speculative decoding fork of Basalt adding `bailing_hybrid` (`Ling-3.0-tiny`) + Rank-256 selector.
- **`nixcat-dev/adamant`** `[VERIFIED]` `[QUIET]` *(MIT)* — Earlier Ada (`sm_89`) / Ampere (`sm_86`) fork of `jesdga95/basalt` using integer MMQ paths; quiet since Nov 2026.
- **`Niko1221/Strata`** `[VERIFIED]` *(MIT)* — C++/HIP/CUDA/SYCL tiered MoE engine streaming weights across VRAM, RAM, and NVMe. *(Note: ships a one-click desktop installer; audit or build from source.)*
- **`simplexai-labs/PolyStrata`** `[VERIFIED]` *(MIT)* — Multi-backend Strata fork (CUDA/HIP/Metal/SYCL) adding `strata-poly`, BasinKV, Looped Qwen4, and QSA prefill optimizations.
- **`robertkarl/UnbiasedStrata`** `[VERIFIED]` *(MIT)* — Pure-source (`git clone && make`) C++ frontend (`llama.cpp` server) over PolyStrata engines without installers or wrappers.
- **`AtomicBot-ai/atomic-engine`** `[VERIFIED]` *(MIT)* — `strata-poly`-based local MoE engine targeting 8–12 GB GPUs with 16 GB RAM, featuring BasinKV, CUDA VMM adaptive VRAM borrowing, and `--spec-auto` (Auto 3).
- **`sangharshadhyeta/Strata-HotRod`** `[VERIFIED]` *(MIT)* — Strata fork tuned for 12 GB VRAM + 30 GB RAM SSD-streaming workstation setups.
- **Magnitude (`magnitudedev/magnitude`)** `[VERIFIED]` *(Apache-2.0, `v0.3.44`)* — Cross-platform GGUF inference engine (`magnitude-engine` / `magnitude-inference`, Seismic execution backend across CPU, Metal, CUDA, and Vulkan) spreading MoE models across VRAM, RAM, and direct-I/O NVMe SSD with predictive per-token expert prefetching, per-chip kernel auto-tuning, and flexing KV memory. *(Note: ships `curl | sh` / desktop installers; build and audit from source.)*
- **`JustVugg/colibri`** `[VERIFIED]` *(Apache-2.0, `v2.4.0`)* — Pure-C 3-tier MoE engine (GPU -> RAM -> NVMe) with strict zero-approximation parity and built-in MCP tooling (`coli mcp`).
- **`Edge0-AI/Edge0`** `[VERIFIED]` *(Apache-2.0, `v0.3.2`)* — Co-designed runtime and latent-MoE model family using predictive prerouters for SSD streaming; locked to custom Edge0 model packs.
- **AirLLM (`lyogavin/airllm`)** `[UNVERIFIED]` *(Apache-2.0)* — Layer-wise memory-swapping Python inference wrapper allowing large models to run slowly inside 4–8 GB VRAM.
- **FlexGen (`FMInference/FlexGen`)** `[UNVERIFIED]` *(Apache-2.0)* — Offline batch-throughput offloading engine optimizing tensor placement across GPU, CPU RAM, and disk via linear programming.
- **DwarfStar (`antirez/ds4` → `DwarfStar`)** `[UNVERIFIED]` — Community beta engine started by antirez (~40 contributors) serving DeepSeek V4 Flash/Pro and GLM-5.2 from GGUF across Metal, CUDA, and ROCm; keeps non-routed weights resident while loading routed experts from GGUF on cache miss in SSD mode.
- **Rabbit** `[UNVERIFIED]` `[CLEAN-ROOM ONLY]` *(No `LICENSE` file / all-rights-reserved)* — Rust-native disk-streaming MoE engine targeting Kimi K3 and GLM-5.2 (using Colibri's `int4` checkpoint format) with PyTorch reference validation. **Reference-only until an open-source license is added.**
- **Hypura** `[UNVERIFIED]` `[QUIET]` *(No `LICENSE` file)* — Storage-tier-aware scheduler for Apple Silicon placing tensors across GPU, RAM, and NVMe by access pattern (last active ~Apr 2026). **Reference-only.**
- **Flash-MoE** `[UNVERIFIED]` `[CLEAN-ROOM ONLY]` *(No `LICENSE` file)* — Early 2-bit/4-bit SSD-streaming MoE experiment; kept strictly as a cautionary benchmark reference (headline ~5.74 tok/s was measured at 2-bit with broken JSON tool-call formatting; 4-bit runs ~4.36 tok/s).

---

## 5. Rust-Native & Systems-Language Inference Engines

- **`mistral.rs` (`EricLBuehler/mistral.rs`)** `[UNVERIFIED]` *(MIT)* — Rust LLM inference platform supporting GGUF, ISQ (in-situ quantization), PagedAttention, multimodal models, and OpenAI-compatible APIs.
- **Candle (`huggingface/candle`)** `[UNVERIFIED]` *(Apache-2.0 / MIT)* — Minimalist Rust ML framework supporting static-binary inference across CPU, CUDA, Metal, and WebAssembly.
- **Burn (`tracel-ai/burn`)** `[UNVERIFIED]` *(Apache-2.0 / MIT)* — Pure-Rust deep learning and inference framework supporting WGPU, Vulkan, Metal, CUDA, and `ndarray` backends.
- **Kinetic (`Veloresearch/kinetic`)** `[VERIFIED]` *(Apache-2.0)* — Rust-native GGUF and `.ktc` inference runtime / `llama-server` drop-in targeting CPU, CUDA, Vulkan, and Apple GPU. *(Note: verify exactness per backend; community reports note Vulkan/`sm_89` parity edge cases.)*
- **Kalosm (`floneum/floneum`)** `[UNVERIFIED]` *(MIT / Apache-2.0)* — Rust local-AI application framework built on Candle for structured generation, local RAG, and audio/text inference.
- **`ratchet` (`huggingface/ratchet`)** `[UNVERIFIED]` `[QUIET]` *(Apache-2.0)* — Cross-platform Rust ML runtime targeting browser WebGPU and native edge deployment.
- **`tyoung515-svg/InsanelyBiasedRusty_Strata`** `[VERIFIED]` `[QUIET]` *(MIT)* — CUDA + Rust workspace for hybrid GPU/CPU Qwen4 & Ling-3.0-tiny inference on 16 GB Windows GPUs *(sibling C++ Windows fork of `UnbiasedStrata` is `tyoung515-svg/InsanelyBiasedStrata`, also quiet since Dec 2026)*.

---

## 6. Bespoke Single-Hardware & DIY Kernel Engines

- **UnbiasedHalo (`chrismarentette/UnbiasedHalo`)** `[VERIFIED]` *(MIT)* — Pure-source (`git clone && make`) Linux AMD ROCm/HIP engine for Strix Halo (`gfx1151`) and RDNA 3/4 pairing `strata` + `strata-q4` + `strata-ik2` + `strata-poly` with `llama.cpp`-compatible `/slots`, `/metrics`, and hardened tool-call parsing.
- **Radiance (`StillDeadcode/radiance`)** `[VERIFIED]` *(Codeberg, Apache-2.0)* — Modular C++20/HIP AMD server with a dedicated Strix Halo (`gfx1151`) WMMA library (`libhalo`), `.rad` containers, QSA/GDN/DFlash2 kernels, and OpenAI/Anthropic APIs.
- **Strix (`hyukudan/strix-halo-engine-lab`)** `[VERIFIED]` *(Apache-2.0)* — C++ HIP/CUDA engine targeting AMD Strix Halo (`gfx1151`, single node + USB4 pair) and RTX PRO 6000 with Wave32 DPP zero-spill prefill attention, QSA FP32 strip budgets, and RotLUT/EXL3 kernels.
- **Gufo (`gufo-org/gufo`)** `[VERIFIED]` *(MIT)* — Single-binary engine for AMD Ryzen AI (Strix Halo, Gorgon Halo, Strix Point, 32–192 GiB) supporting text, embeddings, speech, image/video, OpenAI APIs, and coding-agent prefix caching.
- **Talus (`nsbradley88/talus-public` + `aiordanescu/talus-public:strix`)** `[VERIFIED]` *(MIT)* — Rust+HIP Strix Halo (`gfx1151`) engine (Strata lineage) with Qwen4, DFlash2, and vision; the `aiordanescu` `strix` fork carries 51 additional `gfx1151` depth-attention and Prompt-Split commits.
- **Libosmos (`mrsirg97-rgb/libosmos`)** `[VERIFIED]` *(MIT)* — Deterministic C/HIP unified-memory engine for Strix Halo 128 GB (no Python at runtime; 1.7B–768B, 256K–1M ctx, unified paged KV, wave-0 softmax WMMA, 0-spill DeltaNet).
- **Arcan (`Azcar15/Arcan`)** `[VERIFIED]` `[QUIET]` *(MIT, `v0.35`)* — From-scratch RDNA3 (`gfx1100`) HIP C++ engine for Inkling-2-Mini (no `llama.cpp`, `ggml`, or rocBLAS) featuring Wave32 WMMA, fused tails, 2-stage LM head, and DFlash2+UBTree speculation.
- **Citron (`kazuho/citron`)** `[VERIFIED]` *(MIT)* — Minimalist Ruby + C/C++ + Vulkan engine for `Qwen4-35B-A3B` on RDNA 3 (`gfx1100`, plus `macOS` branch) with deferred-commit drafting, `--looped`, and `--langfix`.
- **Project Maya (`mw00/project-maya`)** `[VERIFIED]` *(MIT root / **`LicenseRef-Maya-Attribution-1.0`** on `src/qwen4moe/`)* — Native CUDA/HIP/SYCL runtime (`maya-ik2`, `maya-qwen4moe`) for GLM-5.3, DeepSeek-V4.1, NemoChonk, and Qwen4. *(Comply with attribution terms if referencing `src/qwen4moe/`.)*
- **Seppia (`sfumato-ai/seppia`)** `[VERIFIED]` `[CLEAN-ROOM ONLY]` *(**BUSL-1.1**, `v0.8.3`)* — Bare-metal C++20/CUDA inference engine (`sm_86`/`sm_89`/`sm_120`/`sm_121`) for Qwen4-35B-A3B, Qwen3.6-35B-A3B, NemoChonk-Nano-95B-A7B, and Inkling-2-Mini (zero Python; SealKV, 12/16 GiB expert LRU cache, multi-tier prefix cache). **Never mirror or port code.**
- **Halogen Flash Server (`peonist-ai/halogen-flash-server`)** `[VERIFIED]` `[CLEAN-ROOM ONLY]` *(**Proprietary EULA**)* — Closed-source Strix Halo inference server for Qwen3.8-Flash-Next and small NPU models. **Benchmark/ceiling reference only.**
- **DGPP (`HawkBearPig/dgpp`)** `[VERIFIED]` *(Apache-2.0)* — C++20/CUDA inference engine built for single-node, 2-node, and 4-node NVIDIA DGX Spark (`GB10`, 128 GB unified memory, 200 Gb RoCE) clusters with no Python at serving time. Features tensor parallelism with RDMA collectives inside the decode graph, native kernels for published FP8, NVFP4, MXFP4/8, int4/int8, GPTQ, AutoRound, and EXL3 checkpoints (plus lossless 12-bit BF16), deterministic greedy execution, MTP/DSpark/DFlash2 speculation, NVMe cold-tier prefix caching, KV pools up to 2M tokens, and an OpenAI-compatible API.

---

## 7. Vendor Accelerators, Compilers & Cross-Platform Runtimes

### Apple Silicon, AMD, Intel & NPU Runtimes

- **MLX / `mlx-lm` (`ml-explore/mlx`, `ml-explore/mlx-lm`)** `[VERIFIED]` *(MIT)* — Apple's array framework and LLM runtime using unified memory and Metal shaders on Apple Silicon.
- **oMLX** `[UNVERIFIED]` — Apple Silicon server layering continuous batching, SSD/RAM KV caching, and OpenAI/Anthropic endpoints onto MLX.
- **AMD Loom (`ROCm/hrx-system` + `ROCm/hrx-loom-library`)** `[VERIFIED]` *(Apache-2.0 / MIT, `Loom v0.3.0`)* — AMD's microsecond-JIT compiler/runtime (`HRX`) and kernel corpus for Strix Halo and Radeon AI PRO R9700.
- **ROCmFPX (`charlie12345/ROCmFPX` / `ciru-ai/ROCmFPX`)** `[VERIFIED]` `[QUIET]` *(MIT)* — **Community** experimental 2/3/4/6/8-bit GGUF quantization forks of `llama.cpp` for AMD hardware (`ROCmFP2`/`ROCmFP4`, opt-in `gfx1151` `ROCmI4 W4A4`) — *not an official AMD runtime*.
- **OpenVINO GenAI (`openvinotoolkit/openvino.genai`)** `[UNVERIFIED]` *(Apache-2.0)* — Intel's C++/Python runtime targeting x86 CPUs, Arc GPUs, and Core Ultra NPUs via `int4`/`int8` weight compression.
- **ONNX Runtime GenAI (`microsoft/onnxruntime-genai`)** `[UNVERIFIED]` *(MIT)* — Cross-platform C++/DirectML/CUDA/ROCm runtime executing exported ONNX models with beam search and KV caching.
- **Windows AI / DirectML** `[UNVERIFIED]` — Microsoft's hardware-abstracted Windows GPU/NPU inference stack across AMD, Intel, and NVIDIA devices.
- **Qualcomm QNN / Genie** `[UNVERIFIED]` *(Proprietary SDK)* — Snapdragon NPU inference runtime (`GenAI Inference Extensions`) targeting Hexagon Tensor Processors.

### Graph Compilers, Edge, Mobile & Browser Engines

- **MLC-LLM (`mlc-ai/mlc-llm`)** `[UNVERIFIED]` *(Apache-2.0)* — Compiler-based inference engine (built on Apache TVM) deploying native GPU binaries across Vulkan, Metal, CUDA, ROCm, iOS, and Android.
- **WebLLM (`mlc-ai/web-llm`)** `[UNVERIFIED]` *(Apache-2.0)* — In-browser LLM inference engine compiling models via MLC-LLM to WebGPU and WebAssembly.
- **Transformers.js (`huggingface/transformers.js`)** `[UNVERIFIED]` *(Apache-2.0)* — JavaScript runtime executing quantized ONNX models in Node.js and browser WebGPU/WASM environments.
- **ExecuTorch (`pytorch/executorch`)** `[UNVERIFIED]` *(BSD-3-Clause)* — Meta's C++ on-device runtime exporting PyTorch models for mobile CPUs, Apple Neural Engine, Vulkan, and Qualcomm NPUs.
- **LiteRT-LM (`google-ai-edge/LiteRT-LM`)** `[VERIFIED]` *(Apache-2.0, `v0.22.0`)* — Google's active on-device LLM runtime (`.litertlm` packages, Desktop/Mobile/Web) built atop **LiteRT** (formerly TensorFlow Lite), succeeding the older MediaPipe LLM Inference task wrapper.
- **Cactus (`cactus-compute/cactus`)** `[VERIFIED]` *(Apache-2.0, `v4.4.0`)* — Sub-50 MB on-device edge runtime for mobile voice, vision, and agentic inference *(confidence-based cloud handoff lives in sibling repo `cactus-compute/cactus-hybrid`, MIT, quiet since Jul 2026)*.
- **`bitnet.cpp` (`microsoft/BitNet`)** `[UNVERIFIED]` *(MIT)* — Microsoft's CPU inference framework providing 1.58-bit ternary lookup-table kernels (`TL1`/`TL2`).
- **TinyGrad (`tinygrad/tinygrad`)** `[VERIFIED]` *(MIT)* — Minimalist autograd and inference framework ("sub 20000 line" Python) with custom JIT GPU/Metal/AMD kernel generation.
- **Aether Compiler & Runtime (`iamkaleemsajjad-hue/Aether`)** `[VERIFIED]` — Open-source AI model compiler and inference runtime ingesting Hugging Face, GGUF, SafeTensors, and ONNX graphs into portable `.aeg` executables for CPU and GPU execution.
- **IREE (`iree-org/iree`)** `[UNVERIFIED]` *(Apache-2.0)* — MLIR-based compiler and runtime targeting Vulkan, Metal, CUDA, ROCm, and CPUs.

---

## 8. Legacy, Archived & Maintenance-Mode Projects

- **TGI (`huggingface/text-generation-inference`)** `[VERIFIED]` `[MAINTENANCE]` *(Apache-2.0)* — Entered maintenance mode on Dec 11, 2025; Hugging Face recommends `vLLM`, `SGLang`, `llama.cpp`, or `MLX`.
- **ExLlamaV2 (`turboderp-org/exllamav2`)** `[VERIFIED]` `[ARCHIVED]` *(MIT)* — Archived after `v0.3.2`; superseded by `turboderp-org/exllamav3`.
- **AutoAWQ (`casper-hansen/AutoAWQ`)** `[VERIFIED]` `[ARCHIVED]` *(MIT)* — Officially deprecated/unmaintained since May 2025; AWQ workflows moved to `vllm-project/llm-compressor` and `mlx-lm`.
- **AutoGPTQ (`AutoGPTQ/AutoGPTQ`)** `[VERIFIED]` `[ARCHIVED]` *(MIT)* — Development stopped in late 2024; superseded by `ModelCloud/GPTQModel`.
- **Cortex.cpp (`janhq/cortex.cpp`)** `[VERIFIED]` `[ARCHIVED]` *(Apache-2.0)* — Deprecated and archived in July 2025; Jan now integrates `llama.cpp` and MLX directly.
- **IPEX-LLM (`intel/ipex-llm`)** `[VERIFIED]` `[ARCHIVED]` *(Apache-2.0)* — Archived read-only on Jan 28, 2026 with an Intel advisory noting known unpatched security issues.
- **Aphrodite Engine (`PygmalionAI/aphrodite-engine`)** `[VERIFIED]` `[ARCHIVED]` *(AGPL-3.0)* — Archived in March 2026; continued under `dphnAI/sonar`.
- **DeepSpeed-MII / FastGen (`deepspeedai/DeepSpeed-MII`)** `[VERIFIED]` `[QUIET]` *(Apache-2.0, LF AI & Data Foundation)* — Effectively stagnant since mid-2025 (`v0.3.3`).
