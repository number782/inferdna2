# Prior art: Rust/Vulkan single-GPU LLM inference (RX 6600 XT / RDNA2 / gfx1032 / 8 GB)

Research date: 2026-12-23. Only facts actually fetched are reported.

## Method / fetching

- All 9 GitHub API searches in the brief returned HTTP 200 (no rate limiting): `strata+inference`, `polystrata`, `rustingstrata`, `basalt+llm`, `seppia+llm`, `strata+llm`, `vulkan+inference+language:rust`, `llm+inference+language:rust+topic:vulkan`, plus `basalt+inference+engine` (to disambiguate Basalt).
- READMEs/docs fetched from `raw.githubusercontent.com/<owner>/<repo>/HEAD/...` (worked for every repo below). Licenses read from `LICENSE`/`LICENSE.md`.
- One repo surfaced by search, `kiran-plasma-ai/rx6800xt-qwen4-rustingstrata-vulkan-benchmarks`, returned 404 on both raw README and the API later (deleted/renamed); no content reported from it.

## The five named projects

| Name | Repo | Lang | Backend | License | Stars* | Verdict for target |
|---|---|---|---|---|---|---|
| Strata | Niko1221/Strata | C++ | CUDA, HIP (AMD), Apple | MIT | ~65k | Origin engine; AMD is HIP, not Vulkan |
| RustingStrata | RustingStudio/RustingStrata | Rust | CUDA, Vulkan, experimental HIP | custom "RustingStrata License 1.0" | ~1.2k | Closest Rust/Vulkan GGUF engine |
| PolyStrata | simplexai-labs/PolyStrata | C++ | CUDA, HIP (source-portable), Metal beta | MIT | ~2.8k | Second engine + multi-model launcher; no Vulkan |
| Basalt | jesdga95/basalt | C++ | CUDA only (Blackwell sm_120/121) | MIT | ~9.4k | CUDA-only, wrong GPU; ideas only |
| Seppia | sfumato-ai/seppia | C++20 | CUDA only (sm_86/89/120) | BUSL-1.1 (→ Apache-2.0 after 4y) | ~750 | CUDA-only; best KV/tiering ideas |

\*Approximate counts from the API results (RustingStrata read 1,071 then 1,195 across two fetches).

### Strata (Niko1221/Strata)
The original engine, now a desktop app + engine (v0.2.38 app). C++ with CUDA and HIP; AMD RX 6000 (RDNA2, `gfx1030`) is supported through HIP, not Vulkan. Architecture (docs/HOW_IT_WORKS.md): VRAM holds attention/DeltaNet mixers, gated-residual weights, routers, shared experts, output head, MTP draft layer, KV cache, and an adaptive **expert cache**; all experts stay pinned in RAM and the CPU computes non-resident experts **in parallel** with GPU work; an SSD-resident n-gram/PLE lookup table streams a few rows per token. Decode uses the model's own MTP layer to draft up to 3 tokens ("guess, then check") plus prompt lookup. Long prompts are prefilled in chunks up to 8192 tokens. MIT. **Useful:** expert-cache + CPU-co-compute + SSD table design; MTP verification; chunked prefill. Not directly reusable code for Vulkan.

### RustingStrata (RustingStudio/RustingStrata)
The pure-Rust port/rewrite (Rust 2024 edition, v1.8.8), GGUF only, no C++/ggml. CUDA, **Vulkan**, and experimental HIP (`--backend cuda|vulkan|hip`). Vulkan requirements: **Vulkan 1.3, int8/int16/int64, subgroup size 32 or fixed 64**, shaderFloat64 used if present (FP64-free variants for Intel Arc); drivers missing required features are rejected at startup with the list. Models: Qwen3/3.5/3.6/3.8/4, DeepSeek-V4, GLM-5.3, Hy4, Gemma 4, MiniCPM, Inkling 2 Mini, etc.; GGUF K-quants/i-quants/UD. KV types: `f16, q8, q5, q4, q2, turbo4, turbo4-3, turbo4-2, turbo3, turbo2, turbo3-2`; default ctx 4096; `q8` halves KV (345 vs 650 MB at 32K). Memory controls: `--vram-margin` (defaults to reserving 512 MB for expert slots), `--chunk N|dynamic` (prefill buffer shares an arena with expert slots), `--parallel`, `--cache-ram`, `STRATA_KV_HOST=all|N` (KV in host RAM, frees VRAM for experts; GPU reads over PCIe), expert cache, CPU expert worker, `calibrate` to find fastest settings per model/machine, MTP + prompt lookup. Docs/AMD.md is candid: "Vulkan on AMD is known from user reports only: RX 9070 XT ... wave64 path tested on Radeon VII ... Expect problems"; AMD validation is HIP-first. **License is a real constraint:** source-available custom license; free to use/modify/distribute even commercially, but **you may not sell/license/rent RustingStrata itself or a substitute**, and modified distributions must keep the license, credit Vasyl Trefilov, and describe changes. **Useful:** the entire Vulkan feature-query policy, KV type set, host-KV switch, arena/chunk model, calibration workflow, CLI design. **Not reusable:** code, if the new engine is to be sold as an engine.

### PolyStrata (simplexai-labs/PolyStrata)
C++, MIT, 14 models on two engines: Qwen3.8-Flash-Next on Strata's engine, 13 models on a second engine written for PolyStrata. Primary GPU path is CUDA; AMD is **HIP source-portable, hardware run pending**; Metal beta. No Vulkan path in the README. Memory strategy is more granular than Strata's: VRAM expert cache, `--ram-experts-mib` caps RAM held while serving, `--ram-experts-mib -1` keeps all mapped, SSD fallback when experts exceed free RAM, `--lock-experts`, `--vram-reserve-mib`, `--adapt-async` (async expert-cache updates), configurable conversation cache. **Useful:** 3-tier (VRAM/RAM/SSD) expert placement and the RAM-budget knobs; installer UX. No Rust/Vulkan reuse.

### Basalt (jesdga95/basalt)
C++, MIT, ~9.4k stars, v0.9.0. **NVIDIA Blackwell only** (sm_120/sm_121), CUDA 13 + runtime cuBLAS, custom `.basalt` model format and STQ-Trellis mixed-bitrate quantization (1.5–4.0 bpw), experts overflow to system RAM, MTP/DFlash2/DSpark drafters, OpenAI+Anthropic server. Not usable on RDNA2, but the STQ bitrate-allocation idea and token-level expert offload are worth noting. (Search also returns `goodmai/basalt`, an unrelated pure-Swift MLX/Metal Mac app, MIT, ~29 stars.)

### Seppia (sfumato-ai/seppia)
C++20/CUDA, BUSL-1.1 (free <$1M finances, converts to Apache-2.0 after 4 years), ~750 stars. NVIDIA sm_86/89/120 only; **no Vulkan**. Its KV-cache work is the most advanced of the group: `bf16/fp8/int8/k8v4/tq4/tq3/seal4/seal42/seal3/seal2` plus int4/fp4, with elastic CUDA VMM (`--kv-grow`), and **L1 GPU paged KV → L2 pinned host LRU → L3 NVMe** tiering; GPU per-expert LRU cache (`--vram-budget auto`) for 12/16 GB cards; PLE table streamed from host RAM; continuous batching, multi-slot speculative decoding, CUDA graphs. Separate community fork `NemoNobody/seppia-hip` is an experimental RDNA3 (gfx1100) HIP port — still not Vulkan. **Useful (as design, not code):** KV quantization levels and bit-exactness methodology, tiered prefix cache, expert LRU.

## Directly relevant RDNA2 / 8 GB / Vulkan prior art

### AfroPK/rustingstrata-rdna2-patch (MIT) — most actionable
A patch set for RustingStrata v1.8.4 targeting **AMD RDNA2 `gfx1030/1031/1032`, Vulkan 1.3, Windows 11 or Linux Mesa RADV**, explicitly "works on any RX 6000 card (8 GB / 12 GB / 16 GB)", tested on RX 6750 XT 12 GB. Rust + SPIR-V, precompiled `.spv` shaders, no Vulkan SDK/glslc needed. Concrete techniques measured:
- `STRATA_VK_DP4=0`: float GEMM beats int8 DP4a on gfx1031 (+28% decode) — a tuning switch, not a universal truth.
- `STRATA_VK_NO_COOP=1` (RDNA2 lacks cooperative matrix; prefill attention is "tiled"), `STRATA_VK_NO_COND=1`, `STRATA_VK_NO_TQ=1`, `STRATA_VK_PRIORITY=high`.
- **GPU top-k shader** (`topk_rows.spv`): 2-pass reduction in existing scratch, cuts sampled D2H from 4–6 MB/step to 1 KB; exactness guaranteed when `top_k+hits<=32`, fallback otherwise.
- Wave32 AMD `G=4` GQA decode + 8-banked `qsa_select.spv`; caps `g_max` to avoid G=8 VGPR spills on RDNA2 (4.2–5.1× deep-context attention).
- MoE `moe_gemv_q`: `subgroupBallot` dedup (1 barrier instead of 2 atomics), `nsb=2` VGPR preload to avoid 16 KB L0 thrash, `rpw=8192/cols` scaling (2.23× down-projection).
- Kernel fusions (HC write+norm+quant, GEMV+SiLU, HC mix+quant), DeltaNet `l2_norm` batching: −30.4% barriers.
- Windows WDDM: `STRATA_WDDM_SLACK_MB=512` to avoid silent PCIe VRAM spill (WDDM NonLocal 64.5 MiB vs 263 MiB spill).
- MTP: `STRATA_MTP_SHORT_MAX=96000` lossless lm_head shortlist (−36.8%), `STRATA_MTP_ADAPT_THRESH=7,5` graded partial-MoE draft depth.
- **8 GB guidance in the README:** leave `STRATA_KV_HOST` unset on 12 GB+ (all-VRAM 128K q4 KV wins), but "only set `STRATA_KV_HOST=all` ... on 8 GB cards or <16K-only runs".
- On Linux/RADV the patch enables `radv_device_coherent_memory` (needed for CPU-expert path); `amdgpu.lockup_timeout` / `STRATA_VK_ATTN_BUDGET` avoid GPU resets on long prefill.

### Mechres/ocak (Rust, MIT) — closest independent engine
~125 stars. Written from scratch in Rust with **its own Vulkan compute kernels via raw `ash`** (optional HIP), GGUF, OpenAI/Anthropic server, MTP/speculative decoding, long context. Developed/tuned on **Radeon RX 6700 XT 12 GB (RDNA2 `gfx1031`), Linux Mesa RADV**, verified on RDNA3 and Windows 11 Vulkan. Vulkan 1.3 needs `shaderFloat16`, `shaderInt8`, 8-bit storage. KV: paged 8-bit, Hadamard-rotated `hq4`/`hk8v4`/`hk4v2` (up to −56% KV VRAM), radix-tree prefix reuse, context shift, optional KV in RAM. Evaluate with `ocak assess` (VRAM/RAM split, KV, ctx) before loading. MoE experts placed **VRAM → GTT host memory with "Bonus-Clock LRFU" VRAM slots → CPU mmap**; GPU PLE. On 12 GB RX 6700 XT: Qwen4-35B-A3B UD-IQ4_XS ~79 tok/s decode / ~784 tok/s prefill. **This is the best template for a single-GPU AMD Vulkan Rust engine**, and its `assess`/VRAM-budget design maps directly to an 8 GB card.

### Other Rust+Vulkan engines surfaced
- **iTroy0/Keyhole** (Rust, Apache-2.0, ~30 stars): MoE bigger than VRAM; Vulkan kernels + CPU kernels; experts split VRAM/RAM/SSD; 291 tok/s Qwen4-35B-A3B on 16 GB Radeon; runs on RX 7900 GRE, RX 9070 XT, RTX cards. Best for expert-tiering design (RDNA3/4 tested, not RDNA2).
- **Veloresearch/kinetic** (Rust, Apache-2.0, ~322 stars): GGUF engine, CPU/CUDA/Vulkan, experts split GPU/CPU, CUDA-graph-style command-buffer replay on Vulkan; Vulkan coverage partial (MoE mismatch vs CPU on Vulkan noted).
- **maeddesg/vulkanforge** (Rust+Vulkan, GPL-3.0, RDNA4 `gfx1201` only): GGUF + native FP8; not RDNA2.
- **seuros/MDMA** (Rust, BSD-2-Clause): multi-backend (ROCm/Vulkan/CUDA/Metal/Level Zero) inference with exact memory admission; small, active.

## Known Rust/Vulkan efforts requested

- **candle** (huggingface/candle, MIT/Apache-2.0): Rust tensor/ML framework; CUDA + Metal + CPU; llama.cpp quantized types/GGUF; **no first-class Vulkan backend**. Reusable: GGUF/quantized loading, model code, tokenizers.
- **mistral.rs** (EricLBuehler/mistral.rs): Rust engine on candle; CUDA (FlashAttention, paged attention, continuous batching, prefix caching), Metal, CPU; **no Vulkan**. Reusable: Rust API/server shape, GGUF auto-load, ISQ/UQFF, paged-attention design.
- **burn** (tracel-ai/burn, MIT/Apache-2.0): Rust DL framework; **CubeCL backends include Vulkan and WebGPU**. A real Rust→Vulkan compute path with fusion, but a framework, not an LLM engine.
- **llama.cpp Rust bindings** (utilityai/llama-cpp-rs): thin FFI to llama.cpp; GGUF/quantization/Vulkan come from the C++ side. Not a pure-Rust design.
- **vulkano** (vulkano-rs/vulkano): type-safe Rust Vulkan wrapper, `shader!` macro, `vulkano-taskgraph`; no inference engine. RustingStrata/ocak use raw Vulkan/ash + SPIR-V (vulkano not named in their READMEs).

## Technique checklist for the target

1. **Feature policy at startup:** require Vulkan 1.3 + subgroup size 32 (or fixed 64) + int8/int16/int64; query `VK_AMD_device_coherent_memory` if experts spill to CPU, conditional rendering, 8-bit storage, `shaderFloat16`; RDNA2 has no cooperative matrix — keep a tiled prefill-attention fallback.
2. **RDNA2 kernel tuning:** wave32, GQA group cap (`G=4`), `subgroupBallot` MoE dedup, VGPR preload, avoid DP4a if float GEMM measures faster, fuse norm+quant/GEMV+SiLU to cut barriers; expose env switches and a per-machine calibration pass.
3. **GPU sampling:** `topk_rows`-style 2-pass top-k in scratch, 1 KB D2H/step, exact fallback.
4. **8 GB memory plan:** expert cache in leftover VRAM + CPU expert worker in parallel (AVX2), expert layers/tables in pinned RAM, KV default q8 or q4/turbo; move KV to host RAM on 8 GB (`STRATA_KV_HOST=all` per the RDNA2 patch); `--vram-margin`/WDDM slack ~512 MB on Windows; `--chunk dynamic` arena sharing.
5. **Speculative decoding:** MTP/hybrid drafts + prompt lookup; shortlist cap on lm_head; adaptive draft depth for partial-MoE.
6. **Long context:** chunked prefill, attention budget per submit, `amdgpu.lockup_timeout`, KV tiering (L1 VRAM / L2 host / L3 NVMe) from Seppia's design.
7. **Quant formats:** GGUF K-quants/i-quants (Q4_K, IQ2_S, IQ3_XXS) are the common denominator; Q2/IQ3 are what make 8 GB usable.
8. **Licensing:** prefer MIT/Apache-2.0 sources (Strata, PolyStrata, Ocak, Keyhole, Kinetic) for borrowing; RustingStrata's license forbids reselling the engine; Seppia is BUSL-1.1.
