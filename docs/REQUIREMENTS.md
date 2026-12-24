# Agreed requirements

The original scoping answers, kept current. The long-form historical version
(including M5 implementation notes and per-round requirement additions) is in
[HISTORY/REQUIREMENTS_OLD.md](HISTORY/REQUIREMENTS_OLD.md). Current status and
numbers: [STATUS.md](STATUS.md).

## 1. Target and constraints

| Item | Decision |
|---|---|
| Language | Rust (stable, edition 2024), `ash` raw Vulkan bindings |
| Backend | Vulkan compute, single device, Windows + AMD Adrenalin (Vulkan 1.4) |
| Target GPU | AMD Radeon RX 6600 XT — Navi 23, `gfx1032`, RDNA2, 8 GiB GDDR6, 128-bit, 32 MB Infinity Cache, wave32, 32 CUs |
| Dev machine | reports **RX 6600 M** (same Navi 23 / `gfx1032` family, 8 GiB, driver 26.11.2, Vulkan 1.4.315); CU/cache/limits queried at runtime (`inferdna2 info`) |
| Hard exclusions | No CUDA/ROCm/HIP paths, no multi-vendor abstraction, no multi-GPU split; CPU expert compute is an opt-in share, not a separate backend |
| OS | Windows 10/11 first; Linux/RADV untested by design |
| Toolchain | glslang (vendored `tools/glslang`) compiles `shaders/*.comp` to SPIR-V at build time |

## 2. Hardware facts (measured, dev machine)

- GPU heap: 7.98 GiB reported; usable device-local budget for the engine is
  kept around **~6.6 GiB** on a loaded desktop (Qwen4/Muse/Qwen3 flows reserve
  accordingly; `VK_EXT_memory_budget` guides auto-fit).
- PCIe host↔VRAM copy ~**6.9 GB/s** (measured M0) — expert-miss streaming is
  the decode ceiling for MoE models that do not fit VRAM.
- Subgroups: reported 64, range 32–64, subgroup-size control supported
  (`compute_full_subgroups`); shaders force wave32 where required; FP16/Int8
  shader arithmetic supported (Q8_K/packed math).
- 32 KB LDS per workgroup contract; 256-thread workgroups are the standard
  compute shape; 16×32 / 2×2 tiling used for dense/attention GEMMs.
- CPU: Ryzen 7 5700X (8C/16T, AVX2/FMA/F16C, no AVX-512/VNNI); 96 GB RAM.
  Multi-model runs are possible (e.g. Qwen4 34.7 GB + 11.3 GB arena, Muse
  10.4 GB + draft/vision) but contend for VRAM.

## 3. Workload and model scope

- **Primary family:** Qwen3 MoE (`qwen3_moe`), GGUF; reference model
  Qwen3-30B-A3B (48 layers, hidden 2048, 32 q / 4 kv × 128, 128 experts top-8,
  moe-FFN 768, vocab 151936, RMSNorm eps 1e-6, RoPE NeoX theta 1e6, native
  context 40960, SiLU, all layers MoE, no shared expert). Other Qwen3-MoE
  finetunes/coders are in scope; dimensions come from GGUF metadata.
- **GGUF quantization:** required Q4_K/Q5_K/Q6_K/Q8_0/Q4_0; later Q3_K/Q2_K/
  IQ1_S/IQ2_XXS/IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS/IQ4_NL/IQ1_M/IQ2_XS/Q8_K, plus
  PTQ1_0 (type 143) for femto-mini. Expert tensors stream; attention/router/
  embeddings resident.
- **Bring-up models:** small dense Qwen3 GGUFs validate GGUF/tokenizer/
  attention/RoPE/quant kernels cheaply; not product targets.
- **Family extensions delivered since the original v1 scope:** ERNIE-4.5-MoE,
  Qwen35 dense/MoE (Gated DeltaNet + full attention every 4th layer, 256
  experts, MTP), Muse-Glimmer-1.5-30B (Muse arch + vision + DFlash2),
  Qwen4-35B-A3B (mHC/GDN/QSA/PLE/MoE), femto-mini (`inkling2_loop`, phase 1
  CPU reference). Speculative decoding, vision and long-context q4/YaRN moved
  from "later" to implemented; see [STATUS.md](STATUS.md) for exact paths.
- **Out of scope at v1:** LoRA adapters, training/quantisation tools, HTTP
  image fetch for vision, tools/`json_schema`/grammar server API (still open;
  non-streaming logprobs and `json_object` constrained decoding landed in
  rounds 121/123).

## 4. Memory and context policy

- Expert weights live in VRAM (hot set) or system RAM and are copied to VRAM on
  demand over PCIe; the GPU computes every layer in the default paths (CPU
  expert-share is opt-in; CPU reference/backends are explicit fallbacks).
- **Context:** configurable, default **16K**; Qwen3 tested up to 128K via q4
  KV + YaRN (`factor=4`, orig 32768); Qwen4 QSA GPU up to 32768 (beyond → host
  QSA); Qwen35/Qwen35-MoE tested at 4096 (hybrid state limits); Muse default
  4096 (long context above layer-offload fit is CPU-only).
- **KV cache:** default `q8_0`; `f16` and `q4` where supported; Qwen4 uses its
  own QSA history (q8 default, f16 opt-in, 200/340 MiB @16k; 400/680 @32k);
  SealKV/`seal2` remain research (`tools/ref/investigate_kv_compression.md`).
- Context is a startup flag (`--ctx`); KV/state memory auto-sized; expert
  cache auto-fits VRAM with a margin for the desktop.

## 5. Product shape

- **Crates:** `inf-gguf`, `inferdna2-tokenizer`, `inferdna2-model`,
  `inferdna2-vulkan`, `inferdna2-kernels`, `inferdna2-engine`,
  `inferdna2-serve`, `inferdna2-cli` (details: [ARCHITECTURE.md](ARCHITECTURE.md)).
- **CLI:** `info`, `m0`, `gguf`, `q4`, `flow`, `tok`, `run`, `chat`, `bench`
  (`profile`), `calibrate`, `serve`.
- **HTTP server:** OpenAI-compatible `/v1/models`, `/v1/chat/completions`
  (SSE + non-streaming), `/v1/completions`; single-flight worker; `usage` with
  `cached_tokens`; sampling/stop/penalties; non-streaming `logprobs`;
  `response_format: json_object` constrained decoding (syntax-only); vision
  `image_url` for Muse; templates from GGUF. No tools/`json_schema`; no auth.
- **Chat template:** GGUF Jinja (Qwen3 ChatML/thinking, Qwen35, ERNIE, Muse,
  Qwen4) + Inkling template; `enable_thinking` / `--think`.
- **Batching:** single stream; KV/cache layout designed so continuous batching
  can be added later (not done).

## 6. Performance priorities

1. Single-stream decode tok/s on the 8 GB card (bandwidth/expert-cache bound).
2. Prefill throughput at 4K–16K (tiled/grouped GEMMs, overlap).
3. Staying under the VRAM envelope with the desktop loaded (auto-fit, cache
   reserve).
4. Long-context feasibility (128K run; q8/f16/q4 KV, QSA sparse attention).
5. Correctness/parity (greedy ids exact; logits drift documented).

## 7. Acceptance targets (original v1, RX 6600 XT, 16K, Q4_K_M, warm)

| Metric | Minimum | Target | Stretch |
|---|---:|---:|---:|
| Decode tok/s (single stream) | 8 | **10–15** | 20–25+ |
| Prefill tok/s (4K–16K) | 400 | **600–900** | 1200+ |
| Peak VRAM | ≤ 7.4 GiB | ≤ 7.2 GiB | — |
| 128K context run (q4 KV) | runs without OOM | runs + usable decode | — |
| Greedy top-1 agreement vs llama.cpp (20+ prompts) | ≥ 95 % | **≥ 97 %** | 98–99 % |
| Perplexity ratio vs llama.cpp (same GGUF) | 0.99–1.01 | ~0.999 | — |
| Tokenizer | exact on test prompts | exact | — |

**Measured status:** dense/attention/Qwen3-MoE targets are met on the
validation prompts (greedy ids exact; decode/prefill above target for the
streamed IQ3_XXS path — see [STATUS.md](STATUS.md) and
[HISTORY/ROUNDS.md](HISTORY/ROUNDS.md)); 128K q4 run was validated in M4;
perplexity comparison over 20+ prompts has not been run. Newer families
(Muse/Qwen4/Qwen35/femto) have their own measured numbers rather than this v1
table.

## 8. Definition of done (per feature)

- Loader/config/tokenizer support; reference/oracle ids match on validation
  prompts; logits drift measured where applicable; perf measured in a stated
  window; tests added; `STATUS.md` + model page + history round entry +
  handoff updated; limitations listed honestly.
