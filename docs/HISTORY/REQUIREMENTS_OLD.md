> **ARCHIVED (historical record, rounds 1-112).** Active current state: [STATUS.md](../STATUS.md), [INDEX.md](../INDEX.md), [MODELS/](../MODELS/). Old-path mapping: [INDEX.md](../INDEX.md). Original text below is preserved; some links may use pre-restructure paths.

# Agreed requirements

Answers given by the user to the scoping questions, turned into concrete requirements.

## 1. Target and constraints

| Item | Decision |
|---|---|
| Language | Rust (stable, edition 2024), `ash` raw Vulkan bindings |
| Backend | Vulkan compute, single device, Windows + AMD Adrenalin (Vulkan 1.4) |
| Target GPU | AMD Radeon RX 6600 XT — Navi 23, `gfx1032`, RDNA2, 8 GiB GDDR6, 128-bit, 32 MB Infinity Cache, wave32, 32 CUs |
| Dev machine | reports **RX 6600 M** (same Navi 23 / `gfx1032` family, 8 GiB, driver 26.11.2, Vulkan 1.4.315). All CU counts, cache sizes and limits are queried at runtime; tuning targets the XT (32 CU / 32 MB IC / 256 GB/s), and the 6600M is the smoke-test vehicle. |
| Hard exclusions | No CUDA code paths. No ROCm/HIP path. No multi-vendor abstraction layer. No multi-GPU split. No CPU expert-compute path in v1 (hook kept, see ADR-2). |
| OS | Windows 10/11 first. (Vulkan is portable, but Linux/RADV is untested by design.) |

## 2. Workload and model scope

- **Primary family:** Qwen3 MoE (`qwen3_moe`), GGUF format. Reference model
  **Qwen3-30B-A3B** (Instruct / Thinking / Base / finetunes; Qwen3-Coder-30B-A3B shares
  the architecture and is in scope). Model dimensions are read from GGUF metadata, not
  hardcoded.
- **Reference config (Qwen3-30B-A3B):** 48 layers, hidden 2048, 32 query heads,
  4 KV heads, head_dim 128 (q_dim 4096, kv_dim 512), 128 experts, top-8,
  `moe_intermediate_size` 768, `norm_topk_prob` true, vocab 151936, untied
  embed/lm_head, RMSNorm eps 1e-6, RoPE NeoX theta 1e6, native context 40960, no
  sliding window, SiLU, all layers MoE, no shared expert.
- **Quantization:** GGUF-compatible. Required quant types: Q4_K, Q5_K, Q6_K, Q8_0,
  Q4_0 (Q5_0/Q3_K/Q2_K/IQ4_XS as later additions). Expert tensors are the bulk and are
  streamed; attention/router/embeddings stay resident.
- **Bring-up model:** a dense Qwen3 GGUF (e.g. Qwen3-0.6B / 1.7B) is used only to
  validate GGUF/tokenizer/attention/RoPE/quant kernels cheaply; it is not a product
  target.
- **Text only.** No speculative decoding / MTP, no vision, no LoRA, in v1.

## 3. Memory and context policy

- **Pure GPU compute.** Expert weights live in VRAM (hot set) or system RAM and are
  copied to VRAM on demand over PCIe; the GPU computes every layer.
- **Context:** configurable; **default 16K**, supported up to **128K**. Qwen3 native
  limit is 40,960 tokens; beyond that we apply YaRN RoPE scaling (`factor=4`,
  `original_max_position_embeddings=32768`, Qwen3-recommended).
- **Quantized KV cache:** default `q8_0` at 16K; low-bit formats for 128K
  (`q4` KIVI-style first; SealKV trellis formats `seal3`/`seal2` as the R&D target —
  see ARCHITECTURE §7).
- Context length is a startup flag (`--ctx`), with KV memory auto-sized; a
  `--vram-budget`/auto-fit mode leaves a configurable margin for the Windows desktop.

## 4. Product shape

- **Crates:** `inferdna2-gguf`, `inferdna2-tokenizer`, `inferdna2-model`, `inferdna2-vulkan`, `inferdna2-kernels`,
  `inferdna2-engine`, `inferdna2-serve`, `inferdna2-cli` (details in ARCHITECTURE §2).
- **CLI:** `inferdna2 info`, `inferdna2 run`, `inferdna2 chat`, `inferdna2 serve`, `inferdna2 bench`,
  `inferdna2 calibrate`, `inferdna2 profile`.
- **HTTP server:** OpenAI-compatible `/v1/models`, `/v1/chat/completions` (SSE streaming
  + non-streaming), `/v1/completions`; single-flight generation queue in v1; usage
  token counts; `temperature`, `top_p`, `top_k`, `min_p`, `stop`, `max_tokens`, `seed`,
  repetition/presence/frequency penalties. Grammar/JSON-constrained output is a later
  milestone.
- **Chat template:** rendered from GGUF `tokenizer.chat_template` (Qwen3 ChatML with
  thinking toggle); `enable_thinking` / `--think` supported.
- **Batching:** single stream first (one active request; others queue). KV layout and
  cache tables are designed so continuous batching can be added without a rewrite.

M5 implementation status: all §4 CLI commands exist (`inferdna2 profile` is an alias of
`inferdna2 bench`; `inferdna2 serve` is implemented with `std::net` threads + a single-flight
engine worker rather than axum/tokio, same endpoints/SSE/usage/queue). See
[M5_RESULTS.md](milestones/M5_RESULTS.md) for tested behaviour and limitations.

## 5. Performance priorities

1. **Decode tok/s** (warm, 16K context, Q4_K_M) — primary.
2. **VRAM footprint / model quality fit** — never exceed the 8 GiB budget; prefer a
   larger resident expert cache over other niceties.
3. **Prefill tok/s** — "good enough": chunked + streamed, target below.
4. Time-to-first-token follows from prefill.

## 6. Hardware facts measured on the dev machine

Captured with `vulkaninfo` on the RX 6600M (same `gfx1032` feature set as the XT):

| Property | Value |
|---|---|
| Device | AMD Radeon RX 6600M, `vendorID 0x1002`, `deviceID 0x73ff`, discrete GPU |
| Driver | AMD proprietary 26.11.2, Vulkan API 1.4.315 |
| Queue families | QF0: 8 queues graphics+compute+transfer; QF1: 4 queues compute+transfer; QF2: 2 queues **transfer-only** |
| Subgroups | reported `subgroupSize=64`, `minSubgroupSize=32`, `maxSubgroupSize=64`, `subgroupSizeControl=true`, `computeFullSubgroups=true` |
| Dot products | `shaderIntegerDotProduct=true`; 4×8-bit packed signed/unsigned **accelerated**; 8-bit and 16-bit accelerated; 32-bit not accelerated |
| Other features | `shaderFloat16`, `shaderInt8/16/64`, `bufferDeviceAddress`, `timelineSemaphore`, `synchronization2`, `descriptorIndexing`, `shaderSubgroupRotate`, `shaderSubgroupExtendedTypes`, `shaderSubgroupUniformControlFlow` |
| Extensions of interest | `VK_EXT_external_memory_host`, `VK_AMD_device_coherent_memory`, `VK_EXT_memory_budget`, `VK_EXT_subgroup_size_control`, `VK_KHR_shader_integer_dot_product`, `VK_KHR_cooperative_matrix` (advertised, but RDNA2 has no matrix cores — not relied on), `VK_KHR_pipeline_binary`, `VK_EXT_descriptor_buffer` |
| Compute limits | `maxComputeSharedMemorySize = 32768` (driver-reported; hardware is 64 KB/CU — see risk R5), `maxComputeWorkGroupInvocations = 1024`, 256 B push constants |
| Host | Ryzen 7 5700X (8C/16T), 96 GB RAM (~35 GB free idle), 485 GB free on `S:`; Rust 1.100.1; glslang 16.7.0 vendored in `tools/glslang` (no Vulkan SDK installed) |
| **Measured (M0)** | PCIe copy: **6.93 GB/s** upload, **7.15 GB/s** download, flat from 1 MiB to 256 MiB (link reports Gen4 x16; effective ~7 GB/s); device-local copy 124–132 GB/s aggregate |
| **Measured (M0)** | sync round-trip: fence 75 µs, timeline 76 µs, **device-coherent poll 35 µs** per layer → 1.7 ms/token across 48 layers |
| **Measured (M0)** | ALU: fp32 FMA 4.40 TFLOPS; **int8 dot4 21.5–24.4 TOPS**; fp16x2 FMA 2.6–3.0 TFLOPS (slower than fp32 on this driver) |
| **Verified (M0)** | forced wave32 (`gl_SubgroupSize=32`), 32 KiB LDS at the driver limit, external-memory-host import (min alignment 4096), separate compute/transfer queues with 97 % overlap |
| **M1 dense bring-up** | Qwen3-0.6B Q4_K_M on GPU: top-5 logits & greedy ids match an independent numpy reference (≈1e-5; single- and 9-token prompts); tokenizer 17/17 exact vs HF `tokenizer.json`; naive perf prefill ≈12.5 ms/token (~80 tok/s), decode ≈17.3 ms/token (~57 tok/s), logits readback 0.2 ms (HOST_CACHED) |
| **M2 dense (0.6B)** | Paged 64-token q8/f16 KV + batched chunk prefill + split-K decode; f16 parity vs fp32 ref at 9/64/128/520 tokens (top-5 order matches; ≤5e-3 at 520); split-K ids = no-split ids at 520 & 4096; 4K-context decode 43 ms/token (298 ms without split-K); prefill ~280–290 tok/s at ≤128 tokens, ~115 tok/s at 4K; `--ctx 16384` verified (q8 KV ≈1.0 GiB for 0.6B) |
| **M3 MoE (30B-A3B Q4_K_M)** | Resident 951 MiB + imported host arena 16.35 GiB + per-layer LRU slot cache (29/layer = 4062 MiB, auto-fit to VRAM budget); **exact greedy parity vs llama.cpp b13413** on 16- and 32-token raw prompts (q8 & f16 KV identical), coherent ChatML reply; 13.1 decode tok/s (76 % hit, 253 MB/tok, DMA ≈6.75 GB/s, 5.73 GiB VRAM) / 9.7 prompt tok/s; llama.cpp best on this box 11.8–12.1 decode / 13.9–16.6 prompt (CPU experts `-cmoe`), its GPU-cache modes 3.2–8.4 decode / 2.2–3.6 prompt; arena preload 8.7 s warm / ~42 s cold; measured findings: `maxMemoryAllocationSize`=2 GiB, dynamic WDDM budget, global LRU 0 % hit → per-layer partition |

## 7. VRAM budget envelope (8 GiB card; `VK_EXT_memory_budget` heap reports 7.98 GiB)

Working numbers for Qwen3-30B-A3B, Q4_K_M experts (~2.86 MB/expert; 8 active × 48
layers = 1.10 GB of active expert bytes per token), attention/embed/lm_head at ~Q6_K,
one uniform expert slot layout:

| Item | Size |
|---|---:|
| Safety margin (DWM, driver, allocator) | 0.40 GiB |
| Static non-experts (attention 0.74 + router 0.01 + embed/lm_head 0.51 + norms) | 1.30 GiB |
| Workspace (activations, logits, scratch) | 0.30 GiB |
| Staging / pinned upload ring | 0.06 GiB |
| **KV cache, 16K `q8_0`** (49,152 elems/token × 1.0625 B) | 0.80 GiB |
| **→ Expert cache at 16K `q8_0`** | **~5.1 GiB ⇒ ~1,780 slots ≈ 29 % of 6,144 experts** |
| KV cache, 128K `q4` (KIVI-style) | 3.38 GiB → ~900 slots |
| KV cache, 128K `seal3` / `seal2` | 2.62 / 1.85 GiB → ~1,200 / ~1,430 slots |
| KV cache, 16K `fp16` | 1.50 GiB → ~1,540 slots |

Per-token KV footprint for this model (49,152 elements/token): `fp16` 96 KiB,
`q8_0` 51 KiB, `q4` 27 KiB, `seal3` 20.5 KiB, `seal2` 14.5 KiB.

## 8. Acceptance targets (RX 6600 XT, Windows/Adrenalin, 16K ctx, Q4_K_M, warm)

Revised after M0 (measured PCIe budget ~6.9 GB/s; see [M0_RESULTS.md](milestones/M0_RESULTS.md)):

| Metric | Minimum | Target | Stretch |
|---|---:|---:|---:|
| Decode tok/s (single stream) | 8 | **10–15** | 20–25+ |
| Prefill tok/s (4K–16K prompt) | 400 | **600–900** | 1200+ |
| Peak VRAM | ≤ 7.4 GiB | ≤ 7.2 GiB | — |
| 128K context run (with `q4`/`seal2` KV) | runs without OOM | runs + usable decode | — |
| Greedy top-1 agreement vs llama.cpp (teacher-forced, 20+ prompts) | ≥ 95 % | **≥ 97 %** | 98–99 % |
| Perplexity ratio vs llama.cpp (same GGUF) | 0.99–1.01 | ~0.999 | — |
| Tokenizer | exact match on test prompts | exact | — |

The decode targets are bandwidth-limited: at 6.9 GB/s, expert cache hit rate `h`
directly sets the ceiling (`(1−h)·1.10 GB / 6.9 GB/s` plus ~12 ms fixed). The stretch
requires `h ≥ 0.75–0.80` (calibration + routing skew) or a higher-bandwidth link on the
actual XT. Re-measure `inferdna2 m0` on the XT before treating these as final.

M1 status: dense correctness is already validated on Qwen3-0.6B (exact logit/greedy
parity vs an independent reference; see [M1_RESULTS.md](milestones/M1_RESULTS.md)); the 30B MoE
targets above are what M3/M4 measure. M1's dense timings (~80 tok/s prefill, ~57 tok/s
decode on 0.6B with naive kernels) are not the target numbers.

M3–M5 status on the dev RX 6600M (`gfx1032`, 16K ctx, Qwen3-30B-A3B Q4_K_M):
- **Decode**: 13.1 tok/s (minimum 8 and target 10–15 met; stretch not met); llama.cpp
  b13413 best on this box 11.8–12.1 tok/s. Peak VRAM 5.73 GiB (≤ 7.2 target met).
- **Prefill**: 9.7 tok/s prompt vs target 400/600–900 — **not met** by either engine on
  this dev box (llama.cpp best 13.9–16.6 tok/s with CPU experts). Grouped/chunked MoE
  prefill, int8-dot4/tiled GEMM and tiled attention are deferred to the optimization
  pass per instruction; the 4K–16K prefill target remains the key optimization goal.
- **128K context**: runs with `--kv q4` on 30B (KV 3456 MiB, expert cache auto-fits to
  16/layer, YaRN auto-on; budget 6.52 GiB used); short-context generation coherent.
  Long-position decode timing and long-prompt teacher-forced parity are pending.
- **Parity**: exact greedy token ids vs llama.cpp b13413 on the two validation prompts
  (16/16 and 32/32 tokens, q8 and f16 KV); dense 0.6B vs independent reference; q4 KV
  is coherent but lossy (not parity-grade). The 20+ prompt teacher-forced top-1 harness
  is an optimization-pass item.
- **Tokenizer**: exact parity vs HF `tokenizer.json` (17/17); chat template rendered
  from the GGUF via minijinja; multi-turn chat verified.
- **Calibration**: profile auto-load/hot-set protection implemented; without preload
  hit rate was 75.8 % vs 76.1 % at the default 29 slots/layer (no measurable gain).

**Optimization round 1 (M6, see [M6_RESULTS.md](M6_ROUNDS.md) and
[M6_VALIDATION.txt](M6_VALIDATION.txt)).** Measured while a game shared the GPU
(PCIe upload 5.3–5.8 GB/s vs 7.0 idle; ~1.1 GiB VRAM held), with llama.cpp b13413
measured in the same window:
- **Prefill**: grouped/chunked MoE prefill (`--moe-chunk 256`) + calibrated hot
  preload gives **29.9 / 40.5 / 53.4 tok/s** on 55 / 109 / 217-token prompts vs
  llama.cpp `-cmoe` **11.1 / 19.4 / 35.5 tok/s** (1.5–2.7× faster; old token-by-token
  path 9.4–9.6 tok/s, so 3–6× faster). Identical greedy ids vs token path and vs
  llama.cpp reference. 13-token prompt remains on the token path: 11.0 tok/s vs
  llama.cpp 14.7. **The 400/600–900 tok/s prefill target is still not met** by
  either engine; remaining work: faster quantized GEMM (LDS-dequant/register
  blocking, int8-dot4), DMA/compute overlap, tiled/GQA-shared long-prompt attention.
  An idle re-baseline (without game contention) is still owed.
- **Decode**: 10.1–13.3 tok/s in the contended window vs llama.cpp 7.1–7.9 tok/s
  (1.4–1.9× faster); prompt B 32-token decode 12.1 tok/s (82.8 ms/tok) with preload;
  prompt B DMA per token 221.5 MB vs 253.6 MB (−12.6 %).
- **Calibration**: with **hot-expert preload at load** (one-time 3.5–4 GiB copy,
  logged separately), prompt B hit rate **78.9 %** vs 76.1 % idle baseline and
  uploaded bytes 221.5 vs 253.6 MB/tok. The M5 "no measurable gain" finding applied
  to protection without preload; with preload, calibration gives a measurable
  gain. Preload cost is a one-time load; prefetch/online adaptation remain deferred.
- **128K**: still runs with `q4` KV under contention (8 slots/layer, budget 5.88 GiB,
  budget line; KV 3456 MiB; preload 1046 MiB; coherent output, same ids prefix);
  idle budget allowed 16 slots/layer.

**Optimization round 2 (M6, prompt-prefix KV cache; see [M6_RESULTS.md](M6_ROUNDS.md)
§2.3/§3.3 and [M6_VALIDATION.txt](M6_VALIDATION.txt) §10).** `Session` tracks the
exact KV token sequence and resumes each prompt from its longest common prefix with
it, leaving at least the last prompt token to prefill; chat/server keep the cache
across turns/requests, `run`/`bench`/`calibrate` stay cold. With the canonical Qwen3
template, chat continuation reuses everything up to the last assistant header
(previous answer + new turn re-prefilled canonically). `cached_tokens` is reported
in `GenResult`, CLI logs, bench JSON and server usage
(`prompt_tokens_details.cached_tokens`). Measured (contended window):
- 30B chat: turn 1 prompt 18 tok (0 cached) 2453 ms; turn 2 prompt 53 tok (14 cached,
  39 new) 1613 ms, correct answer "My name is Bob."; 30B **server** repeat: 48 tok,
  **47 cached / 1 new, 139 ms** prompt (vs 2054 ms cold / 1390 ms with 13 cached).
- Dense server: 45-token prompt 120 ms cold → **22 ms** repeat (44 cached), content
  identical to the cold canonical run; an unrelated conversation first yields 3
  cached and byte-identical output (canonical equivalence).
- Prompt B `run` ids unchanged (32/32) and bench `--runs 2` shows both runs cold
  (`cached_tokens: 0`, 1843/1750 ms).
- Remaining prefill/decode targets unchanged; next: faster quantized GEMM, DMA/
  compute overlap, speculative n-gram lookup (rollback is already `set_pos` +
  truncate), `inferdna2 bench` prompt-length/depth matrix, idle re-baseline.

**Optimization round 3 (M6, dense/attention GEMM rewrite + stage profiler; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.4/§2.5 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§11).** Root cause found by stage profiling: the dense attention-projection GEMMs
(q/k/v/o) were 1.53 s of the 217-token prefill because the X LDS tile was
token-major (16-way bank conflict on every X read). Rewrote `gemm_q4_k`/`gemm_q6_k`
with a transposed X LDS tile (`xs[e*16+t]`) and 2 tokens/thread (128 threads, same
16×16 tile). Measured (same contended window vs llama.cpp):
- 30B prefill: **41–43 / 61 / 84 tok/s** on 55 / 109 / 217-token prompts vs llama.cpp
  **11.8 / 20.7 / 37.7** (3.5× / 3.0× / 2.2× faster; old token path 9.4–9.6 tok/s →
  4.4–8.2×); prompts < 24 tokens stay on the token path (prompt B 12.2 tok/s vs
  llama 14.7 in its window).
- Dense 0.6B prefill **1008–1183 tok/s** (was 275; 3.7–4.3×); dense outputs/ids
  unchanged.
- p8 stage split: attention+router **1654 → 400 ms** (4.1×; q/k/v/o ~3.3×); FFN+copies
  2137 ms of which DMA ≈ 1038 ms and FFN compute ≈ 1099 ms.
- Decode 11.3–12.8 tok/s vs llama.cpp 8.0–8.9 (1.3–1.5×); prompt-prefix cache from
  round 2 unchanged.
- Grouped FFN LDS-dequant 8×32 kernel A/B: only 1–2 % over the broadcast kernel (LDS
  read ratio 1.0→1.5/FMA offsets dequant savings; 20 KB/WG); kept. Next FFN step:
  2-token broadcast (1.0 LDS/FMA, 0.25 W loads/FMA, 8 KB LDS) or 2×2 register
  blocking, plus transfer-queue DMA/compute overlap (DMA now 35–45 % of prefill).
- Profiler diagnostics: `INF_MOE_PROF=1`, `INF_MOE_PROF_ATTN=1`.
- Consistency: 1-token grouped logits same values (19.070591 etc.), p2/p4/p8/prompt B
  greedy ids unchanged, 128K q4 sanity output/ids unchanged; idle re-baseline still
  owed.

**Optimization round 4 (M6, grouped FFN 2-token broadcast GEMM; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.6/§4 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§12).** The grouped FFN now uses an 8×32, 128-thread, 2-tokens/thread **broadcast**
kernel (weights in global/L1, 4-lane broadcast, X transposed in 8 KB LDS,
1.0 LDS/FMA + 0.25 W loads/FMA). Measured (same window vs llama.cpp):
- 30B prefill **46–48 / 70 / 99 tok/s** on 55 / 109 / 217-token prompts vs llama.cpp
  **11.4 / 20.1 / 36.8** (**4.0–4.2× / 3.5× / 2.7×** faster; old token path
  9.4–9.6 tok/s → 4.9–10.5×). FFN compute p8 ~1099 → ~720 ms (1.55×).
- Decode 11.1–12.7 tok/s vs llama.cpp 7.0–7.9 (1.4–1.8×).
- Stage split (ms, 48 layers; DMA ≈ 6.7 GB/s): p2 attn 113 / FFN+copies 1075 (DMA
  ≈ 766, compute ≈ 309); p4 194 / 1390 (943 / 447); p8 403 / 1757 (1037 / 720).
  **DMA is now 47–63 % of prefill** — the next lever is transfer-queue
  DMA/compute overlap (then attention-projection/FFN 2×2, 4-row tail for small
  groups, speculative n-gram, decode deep-dive, idle re-baseline).
- Parity: 1-token grouped logits within 1e-4 of token path; p2/p4/p8/prompt B greedy
  ids identical; dense 0.6B ids unchanged; dense prefill 1008–1183 tok/s unchanged.

**Optimization round 5 (M6, transfer-queue DMA/compute overlap + decode profiling;
see [M6_RESULTS.md](M6_ROUNDS.md) §2.7/§2.8 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§13).** Grouped prefill now pipelines expert uploads on the transfer queue with the
grouped FFN compute on the compute queue: slots split into two balanced halves,
hit groups compute in E0/E1, miss batches alternate halves and ping-pong with
timeline semaphores (T transfer done / C compute done; T_bk waits E_k, compute batch
j waits T_bj); the last compute event carries the fence + next-layer
attention/router. `INF_MOE_OVERLAP=0` falls back to the sequential path (also used
by the stage profilers); decode profiling via `INF_MOE_PROF_DECODE=1` (+
`INF_MOE_PROF_ATTN=1`). Cached-first ordering (hits before misses) was added too.
Measured (same window, 6.93 GB/s upload, vs llama.cpp):
- 30B prefill **54–58 / 86 / 118 tok/s** on 55 / 109 / 217-token prompts vs llama.cpp
  **11.7 / 20.4 / 37.0** (**4.6–5.0× / 4.2× / 3.2×** faster; old token path 9.4–9.6
  → 5.6–12.6×); sequential→overlap A/B: p8 2213 → 1835 ms, p4 1550 → 1262 ms,
  p2 1208 → 946–1018 ms; ids identical, 1-token logits within 5e-5.
- Decode 10.7–14.4 tok/s vs llama.cpp 7.5–8.7 (1.4–1.9×).
- Prefill is now upload-bandwidth-bound: p8 1.84 s = attention+router 0.40 s (not
  overlapped) + FFN/DMA pipeline ~1.43 s (DMA floor ≈ 1.04 s; FFN compute 720 ms
  hidden); p4 1.26 s = 0.19 + ~1.06 (DMA 0.94); p2 0.95–1.02 s = 0.11 + ~0.85
  (DMA 0.77). Remaining prefill levers: reduce cold-expert bytes / warm-cache
  composition (larger slot budget at 16K q8; keep hot experts across chunks/decode),
  attention projections (~0.30 s, un-overlapped), FFN 2×2/4-row tail. DMA is no
  longer the bottleneck it was — the 400/600–900 tok/s target is still far, but
  the gap is now cold-host-to-VRAM bandwidth (~6.9 GB/s) for 5–7 GB/chunk.
- Decode breakdown (~70–90 ms/tok): ~30 ms DMA + ~22 ms FFN compute + ~22 ms
  attention+router (qkv 8.5, o 7.1, ffn_norm+router+copy 1.4, rope/kv 0.2,
  attn_decode 0.3, attn_norm 0.5, sync 3.3), serialized; next: decode overlap +
  qkv/o GEMV + coherent poll, speculative n-gram.
- 128K q4 tight slots (16/layer) runs the overlap path (55-token prompt 1161 ms,
  47.4 tok/s, 12.3 tok/s decode). Warm repeated-run overlap trades decode for
  prefill (net-neutral 1845 vs 1851 ms); cold prompts strictly faster. Idle
  re-baseline still owed (GW2 running, upload 6.93 GB/s).

**Optimization round 6 (M6, dense GEMM 2×2, decode overlap, cache 4608/cap removal,
chunk 512; see [M6_RESULTS.md](M6_ROUNDS.md) §2.9 and
[M6_VALIDATION.txt](M6_VALIDATION.txt) §14).**
- Dense/attention q/k/v/o GEMMs now 16 tokens × 32 outputs (2 tokens × 2
  outputs/thread): halves X-LDS loads per FMA with unchanged accumulation order
  (bitwise same accumulation); p8 1835 → 1759 ms, p16 2793 → 2699 ms, dense p2
  1010 → 1063 tok/s; all ids unchanged.
- Decode overlap: 8 experts split into two 4-expert halves; copies on the transfer
  queue, FFN halves compute, timeline semaphores, one fence/layer; `INF_MOE_DECODE_OV=0`
  disables. Prompt B 32-gen decode 78.1 → 74.9 ms/tok (12.8 → 13.3 t/s; best run
  73.3 ms / 13.6 t/s), p8 82.7 → 79.3 ms/tok; ids identical.
- Expert cache: removed the ~4 GiB total slot-offset cap (layer-group buffers
  ≤1.75 GiB already); default `--expert-cache-mib` 4096 → 4608, giving 31–32
  slots/layer (was 29). p8: hit 46.7–47.7 % vs 45.1 %, bytes 8300–8411 vs 8630 MB
  (−2.5 to −3.8 %). 128K q4 still auto-fits (14 slots/layer in the round-6 window).
- Default `--moe-chunk` 256 → 512: 433-token p16 in one chunk: 3308 → 2699 ms
  (160.5 tok/s; total bytes 7852 MB = 18.0 MB/tok). At this length grouped FFN
  compute (~1.4–1.5 s) and quadratic attention (~0.9 s) exceed DMA (~1.1 s).
- Measured (same window, 6.92 GB/s upload, upload latency ~; llama.cpp b13413):
  prefill **56–63 / 92 / 123 tok/s** on 55 / 109 / 217-token prompts and **160.5**
  on 433, vs llama.cpp **11.71 / 20.43 / 37.27** (**4.8–5.3× / 4.5× / 3.3×**; old
  token path 9.4–9.6 → 5.9–13.1×); decode **12.4–13.6 tok/s** (73–88 ms/tok) vs
  llama.cpp 7.7–8.7 (1.4–1.6×); dense 0.6B p2 1063 tok/s. All greedy ids unchanged
  (1-token logits 19.070646 vs 19.070700).
- Remaining: cold bytes / warm-run cache composition (run-1 decode gives back),
  grouped FFN 2×2 + 4-row tail (now visible at long chunks), attention-kernel
  tiling / GQA-shared reads + chunk-size tuning, decode qkv/o GEMV + sync/poll,
  speculative n-gram, `inferdna2 bench` matrix + clean idle re-baseline
  (GW2 still running; upload 6.92 GB/s).

**Optimization round 7 (M6, decode weight-streaming kernel optimization; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.10 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§15).** Decode reads ~1.9 GB of resident weights per token on 30B (attention
~510 MB, lm_head ~255 MB, 8 experts/layer ~1.1 GB) plus missed-expert DMA; its
effective VRAM bandwidth was only ~28–35 GB/s because the decode kernels reloaded
each qs word 4× through byte loads and read x/h with 64 scalar loads per lane.
Changes (FMA order kept; greedy ids unchanged):
- `gemv_q4_k` / `gemv_add_q4k`: 8 `uint` word loads for 32 qs bytes (was 32 byte
  loads) + 16 `vec4` x loads (was 64 scalar) → attention q/k/o GEMVs;
- `gemv_q6_k`: `vec4` x loads (same per-l expression) — neutral/slight;
- `moe_gate_up_silu_q4k`: gate+up qs as word loads, x `vec4` shared by both;
- `moe_down_accum_q6k`: h as `vec4` (4 streams), same per-l expression.
Negative experiments (reverted): grouped FFN 2×2 (p8 1923 vs 1759 ms, p16 3159 vs
2699, p4 1367 vs 1185 — 9–17 % slower, likely VGPR/occupancy; ids identical);
coalesced-lane gate_up (1800 vs 1790 ms prompt B — neutral; changed reduction
order, reverted).
Measured (same window, upload 6.91 GB/s, llama.cpp b13413):
- decode: prompt B 32-gen **17.5–17.9 tok/s (56–57 ms/tok)** vs 13.6 (73.3) round 6
  = **+29–31 %**; p8 **15.5 tok/s (64.3 ms)** vs 12.7 (79.0) = +23 %; p2 14.86
  (67.3) vs 12.36 (80.9) = +20 %; p4 13.27 (75.3) vs 11.29 (88.6) = +17.5 %; p16
  14.1 (71.0) vs 12.2 (81.6); dense 0.6B 8-gen **42.9 ms (186 t/s, 5.4 ms/tok)**
  vs 74.4 ms (107 t/s) = +73 %.
- vs llama.cpp decode 8.63 / 8.49 / 7.69 t/s: ours **1.7× / 1.6× / 2.0×**; prompt B
  17.5 vs 8.63 = 2.0×.
- prefill unchanged: p2 56.4–62.6 / p4 92.0 / p8 123.7 / p16 158.8 tok/s vs
  llama.cpp 11.68 / 20.34 / 37.32 (4.8–5.4× / 4.5× / 3.3×); dense prefill 20.3 ms
  (246 t/s).
- ids identical on p2/p4/p8/p16/prompt B/dense; token-path "Hello" logits
  19.070675 vs grouped 19.070646 (3e-5; token ref before round 7 19.070700).
- decode now: attention+router ≈6–8 ms real (qkv 2.5, o 1.9); FFN+copies 33–51 ms
  serialized in prof mode; missed-expert DMA 128–236 MB/tok (18–34 ms) largest
  serial component; lm_head 255 MB Q6_K + q6_k down 495 MB still on byte-load qs
  path.
- Remaining: q6_k word-load reuse (lm_head/v/down; block stride 210 ⇒ qs offset
  mod 4 ∈ {0,2}), warm-run/post-prefill cache composition + cold-expert bytes,
  long-chunk compute (lower-register FFN variant / 4-row tail / int8-dot4,
  attention-kernel tiling/GQA reads, chunk sweep), decode sync/coherent poll,
  speculative n-gram, `inferdna2 bench` matrix + clean idle re-baseline (GW2 running;
  upload 6.91 GB/s).

**Optimization round 8 (M6, q6_k word-load reuse for lm_head/v/down; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.11 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§16).** The remaining byte-load qs paths after round 7 were the Q6_K kernels:
`gemv_q6_k` (lm_head ≈255 MB/token + attention v) and `moe_down_accum_q6k`
(≈495 MB/token), 48 byte loads per lane per block (3 per l, 4× redundant words).
Q6_K block stride is 210 B; tensor/arena starts are 4-aligned and
`row_bytes = nblocks*210` is even, so the qs byte offset mod 4 is always 0 or 2.
Each 16-byte stream (ql, ql+32, qh) is read as a **5-word window** and each
4-byte group packed with `pack4(a,b,sh)` (sh = (ql&3)*8 ∈ {0,16}): 15 word loads
vs 48 byte loads per block. A `q6_dot4` helper processes 4 l values over 4 `vec4`
x/h streams with the same per-l expression/order; 5th word verified in-bounds
within the 210-byte block. (`moe_gate_up_silu_q6k`, only for Q6_K gate/up models,
left on byte loads.) Structure of both kernels reworked accordingly; backups in
`tools/ref/r7_gemv_q6_k.comp`, `r7_down_q6k.comp`.

Measured (same window, upload 6.93 GB/s, llama.cpp b13413):
- prompt B 32-gen **18.8 tok/s (53.2 ms/tok)** vs 17.5 (57.1) round 7 = +7.4 %;
  prompt prefill 741 ms (17.5 t/s).
- p8 **16.0 tok/s (62.4 ms/tok)** vs 15.5 (64.3) = +3.2 %; p2 15.40 (64.9) vs
  14.86 (67.3); p4 13.76 (72.7) vs 13.27 (75.3); p16 14.7 (68.0) vs 14.1 (71.0).
- dense 0.6B: prompt 20.0 ms (250 t/s); 8 gen **35.7 ms (224 t/s, 4.5 ms/tok)**
  vs 42.9 ms (186 t/s) = +20 %; ids unchanged.
- vs llama.cpp decode 8.45 / 8.76 / 7.63 t/s → ours **1.8× / 1.6× / 2.1×**; prompt
  B 18.8 vs 8.45 = 2.2×. Prefill unchanged: p2 56.4–62.5 / p4 91.9–92.5 / p8 123.6
  / p16 159.3 tok/s vs llama.cpp 11.63 / 20.44 / 37.12 (4.8–5.4× / 4.5× / 3.3×).
- cumulative decode round 6 → 8: prompt B 73.3 → 53.2 ms (+38 % t/s; 13.6 → 18.8),
  p8 79.0 → 62.4 (+27 %; 12.7 → 16.0), dense 9.4 → 4.5 ms (107 → 224 t/s).
- ids identical on p2/p4/p8/p16/prompt B/dense; token-path "Hello" logits
  19.070692 vs grouped 19.070646 (4.6e-5; ids unchanged).
- Decode is now 53–73 ms/tok: missed-expert DMA (128–236 MB/tok ≈ 18–34 ms,
  ~80–88 % decode hit) is the largest remaining serial component; then FFN+copies
  and the ~3 ms fence/sync chain.
- Remaining: missed-DMA/warm-cache composition + cold bytes, long-chunk compute
  (lower-register FFN variant / 4-row tail / int8-dot4; attention tiling/GQA/chunk
  sweep), sync/coherent poll, q6_k word loads in Q6_K gate/up, speculative n-gram,
  `inferdna2 bench` matrix + clean idle re-baseline (GW2 running; upload 6.93 GB/s).

**Optimization round 9 (M6, value-based final resident set in overlap prefill;
see [M6_RESULTS.md](M6_ROUNDS.md) §2.12 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§17).** Decode profiling of `bench --runs 2` showed the overlap prefill planner
was the real decode bottleneck: it gave every distinct prompt miss its own slot,
so the final cache kept the coldest misses / last batches and evicted the
hot/preloaded hit experts that decode tokens need (p2: 30 misses + ~2 hits kept;
p8 hit 47.7 %, 8301 MB). Per-token decode DMA confirmed it (p2 run0 first token
694 MB, run1 888 MB; run1 decode slower than run0 despite warm slots).

Fix in `prefill_grouped_chunk_overlap`: score candidates by
`count*4 + (hit?4:0) + (hot_rank<per?1:0)`; non-routed resident profile-hot
experts are candidates (score 5); keep the top-`per` wanted set, never overwrite
kept slots; misses run through a reusable pool split into ping-pong halves
(`need_pool = min(per,8)`); cold misses cycle first, wanted (hot) misses fill each
half's pool last; same batch-half/timeline protocol; kept experts touched after
misses so LRU protects them. Miss compute order becomes cold-asc then
wanted-asc (ties may differ; greedy ids verified identical). Sequential path and
profilers keep the old planner.

Measured (same window, upload 6.93 GB/s, llama.cpp b13413):
- p8: prefill 1736.8 ms (124.9 t/s); 8 gen **44.0 ms/tok (22.7 t/s)** vs 62.4
  (16.0) round 8 = +42 %; bytes 8300.6 → 7338.6 MB (−11.6 %), hit 48.2 %; ids
  identical. p16: prefill 2675.3 ms (161.9); 4 gen **45.6 ms (21.9 t/s)** vs
  68.0 (14.7) = +49 %; bytes 7239.7 MB (16.6 MB/tok).
- p2 bench runs=2: prefill 957/882 ms (57.5/62.3 t/s); gen **19.82 / 19.97 t/s
  (50.4/50.1 ms/tok)** vs 15.40/11.43 — warm-run regression fixed; bytes 751/669
  MB/tok (was 843/917). p4: prefill 1219/1231 ms (+2.6 % trade); gen **22.73 /
  22.21 t/s (44.0/45.0 ms)** vs 13.76/11.00; bytes 753/767 (was 947/1072).
- prompt B: prefill 738.4 ms (17.6); 32 gen **19.0 t/s (52.7 ms)**; ids identical.
  Dense 0.6B: prompt 20.0 ms (250 t/s); 8 gen **35.2 ms (227.6 t/s, 4.4 ms/tok)**.
- 128K q4 tight slots: 16 slots/layer; prompt 1128 ms (48.8 t/s); decode 47.5 ms
  (21.1 t/s); output " The quick".
- vs llama.cpp same window (p2 11.69 / p4 20.50 / p8 37.44 prefill; decode 8.75 /
  8.82 / 7.94): prefill **4.9–5.3× / 4.4× / 3.3×**; decode **2.3× / 2.6× / 2.9×**;
  prompt B 19.0 vs 8.75 ≈ 2.2×; p16 prefill 161.9.
- cumulative decode round 6 → 9: prompt B 73.3 → 52.7 ms (+39 % t/s), p8 79.0 →
  44.0 (+80 %), p2 80.9 → 50.4 (+61 %), p4 88.6 → 44.0 (+101 %), p16 81.6 → 45.6
  (+79 %), dense 9.4 → 4.4 ms (107 → 228 t/s).
- remaining: decode sync/coherent poll, residual missed DMA/prefetch, long-chunk
  compute (lower-register FFN/4-row tail/int8-dot4; attention tiling/GQA/chunk
  sweep), Q6_K gate/up word loads, speculative n-gram, `inferdna2 bench` matrix + clean
  idle re-baseline; **future feature round: IQ3_XXS support** (fewer bytes for
  big models, but lookup-table dequant ALU cost — measure prefill vs decode).

**Optimization round 10 (M6, device-coherent router polling + llama.cpp baseline
correction; see [M6_RESULTS.md](M6_ROUNDS.md) §2.13 and
[M6_VALIDATION.txt](M6_VALIDATION.txt) §18).** M0 idle remeasure: fence readback
104.7 µs vs device-coherent poll 71.8 µs per layer (5.03 vs 3.45 ms/token at 48
layers). Implementation: device-coherent marker (4B) + router-logits buffer
(`HOST_VISIBLE|HOST_COHERENT|HOST_CACHED|DEVICE_COHERENT_AMD`, fallbacks to
uncached DCM then fence); `write_value` kernel writes a monotonic seq after the
router copy (barriers transfer→compute, then compute→host); `wait_marker` /
`submit_poll_wait` in inferdna2-vulkan spin on the marker then wait/reset the fence;
used in `decode_token_inner` layer 0, overlap E1 next-router, and non-overlap
branch; profilers keep fence; `INF_MOE_POLL=0` disables; stderr reports the mode.
Measured: p8 ids identical on/off; decode **42.8 ms/tok (23.4 t/s)** vs 43.4
(23.0) off (+1.4 %), prefill 1735.5 ms (125.0); prompt B prefill 718 ms (18.1),
32-gen **51.2 ms/tok (19.5 t/s)** vs 52.2 (19.1) off (+2.0 %), ids identical;
p2 run 49.4–49.6 ms on vs 50.2 off. Bench p2/p4 runs=2: gen 20.26/20.47 and
23.38/22.83 t/s; p16 44.6 ms (22.4 t/s); dense 4.4 ms (228 t/s); prefill
unchanged (p2 957/881, p4 1219/1231, p8 1736, p16 2653 ms).

**Baseline correction (round 10).** Earlier "vs llama.cpp" prefill ratios
(4.9–5.3× etc.) used `llama-completion` default **mmap** load; its prompt-eval
timer includes ~4.8–5.0 s of lazy first-touch weight page-in. Eager `-lm none`
(tandem-style default, weights loaded before the prompt timer like our preload)
gives llama.cpp idle-window prefill **31.90 / 54.49 / 95.34 / 166.93 tok/s** at
55/109/217/433 tokens and decode **9.25 / 9.08 / 7.89 / 7.99 tok/s** (t8/t16).
Fair round-10 comparison: prefill ours **57.5–62.4 / 89.4 / 125.0 / 163.2** =
**1.8–2.0× / 1.64× / 1.31× / 0.98×** (parity at 433 tokens — long-chunk compute
is the next prefill target); decode ours **20.3 / 23.4 / 23.4 / 22.4** =
**2.2× / 2.6× / 3.0× / 2.8×** (prompt B 19.5 vs llama p2 eval 9.25 ≈ 2.1×).
Default-mmap one-shot CLI prompt-eval ratios remain 4.9–5.3× / 4.4× / 3.3× /
2.5× but are not steady-state kernel speed. Remaining: long-chunk prefill
compute (attention tiling/GQA, grouped FFN lower-register/4-row-tail/int8-dot4,
chunk sweep), post-marker fence wait (double-buffer E1) + GQA decode reads,
residual missed DMA/prefetch, `inferdna2 bench` matrix, IQ3_XXS feature round.

**Optimization round 11 (M6, 16-token grouped FFN tiles; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.14 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§19).** Stage profiling p16 (2653 ms): attention+router ≈0.8 s (norm+qkv 296,
attn_prefill 242, o+add 224, rope 7 ms) + grouped FFN/DMA pipeline ≈1.75 s.
Grouped FFN was compute-bound and the 8-token 2-token-per-thread kernel
dequantized W once per 2 tokens. New 16-token kernels
(`moe_group_gemm_q4k_16t.comp`, `moe_group_gemm_q6k_16t.comp`): 16 tokens × 32
outputs/WG, 128 threads, **4 tokens/thread**, X transposed in 16 KB LDS; per qb
byte 8 FMA, 1 W byte (0.125/FMA, was 0.25), 2 dequant (0.25/FMA, was 0.5);
same per-token accumulation order → bitwise equal. Used for groups with count
≥12 (`INF_MOE_GROUP16_MIN`, default 12; `INF_MOE_GROUP16_Q6K` default on;
`INF_MOE_GROUP16_Q6_MIN` defaults to 12); grid y must match the kernel selected
per projection (`gy_gu`/`gy_dn`) — an early mismatch (8t Q6_K down dispatched
with the 16t grid = half the rows) was caught by warm-cache stat divergence and
fixed. Bitwise parity verified: bench p2/p4 runs=2 with 16t reproduces 16t-off
stats exactly (hit 77.0 %, 23524.9 MB, p2 751/669, p4 753/767 MB/tok).

Measured (idle GPU, upload 6.93 GB/s):
- p16 prefill **2507.1–2508.6 ms (172.6–172.7 t/s)** vs 2653 (163.2) = −5.5 %
  (+5.8 % t/s); 4-gen 44.7–44.9 ms/tok (22.3–22.4 t/s), ids `[576, 3974, 13876,
  38835]`.
- p8 prefill **1688.5–1691.4 ms (128.3–128.5 t/s)** vs 1736 (125.0) = −2.7 %;
  8-gen 42.8 ms/tok (23.4 t/s); ids identical (`[576, 3974, 13876, 38835, 34208,
  916, 279, 15678]`).
- bench p2/p4: p2 prefill 955.5/879.0 ms (57.6/62.6 t/s), gen 20.23/20.46 t/s;
  p4 prefill 1202.4/1213.8 ms (90.7/89.8), gen 23.30/22.74 t/s; overall gen
  21.60 t/s; warm stats identical to round 10.
- prompt B 719.1 ms prefill (18.1 t/s), 32-gen 1636.9 ms (19.5 t/s, 51.2 ms/tok),
  ids identical; dense unchanged.
- eager `-lm none` llama same window: prefill 31.51 / 55.10 / 95.50 / 166.99
  tok/s → ours **1.8–2.0× / 1.65× / 1.34× / 1.03×** (now ahead at all four);
  decode 9.09 / 8.73 / 7.89 / 8.01 → ours **2.2× / 2.6× / 3.0× / 2.8×**.
- Remaining: attention prefill ≈0.8 s of p16 (tiling + GQA-shared KV reads,
  norm+qkv/o+add further), further grouped FFN variants (8 tokens/thread, 4-row
  tail, int8-dot4), post-marker fence wait + decode GQA reads, residual DMA/
  prefetch, `inferdna2 bench` matrix + clean idle baseline, IQ3_XXS feature round.

**Optimization round 12 (M6, GQA-shared q8 prefill attention; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.15 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§20).** Geometry: 32 q-heads / 4 kv-heads / head_dim 128; old `attn_prefill_q8`
(one WG per head+token) re-read the same K/V row 8× (~39 GB at p16 ≈ 150 GB/s ≈
242 ms), re-read q from global every pos, and dynamically indexed `acc[8]`.
New `attn_prefill_gqa_q8.comp`: one WG per (token, kv head, 4 q-heads); grid
`[n_kv_heads·ceil(ratio/4), m]` = 8×m (was 32×m); K/V loaded, int8→float and
f16-scale unpacked once per pos and shared across the 4 heads; q hoisted to
registers; explicit `acc[4][4]`; same online-softmax order; tail heads masked.
q8 KV + head_dim 128 only (f16/q4/dense keep old kernels); `INF_MOE_ATTN_GQA=0`
disables. Not bitwise identical (FMA contraction): ids identical on
p2/p4/p8/p16/prompt B/dense, warm cache stats shift 0.2 % (hit 76.9 % vs 77.0 %,
23617.5 vs 23524.9 MB) — documented FP reassociation.

Measured (idle GPU, upload 6.93 GB/s):
- p16: gqa off 2506.2 ms (172.8 t/s) → on **2336.9–2342.8 ms (184.8–185.3 t/s)**
  = **−6.6 %**; attn_prefill 242 → ~97 ms; 4-gen 45.1–45.2 ms/tok (22.1–22.2
  t/s); ids `[576, 3974, 13876, 38835]`.
- p8: off 1691.3 ms (128.3) → on **1641.3–1684.0 ms (128.9–132.2 t/s)** (−1.4 to
  −2.6 %); 8-gen 42.7–43.6 ms/tok; ids identical.
- bench p2/p4 runs=2: p2 prefill 951.1/869.4 ms (57.8/63.3), gen 20.16/19.19
  t/s; p4 prefill 1193.9/1211.3 ms (91.3/90.0), gen 23.23/22.68; overall gen
  21.18 t/s; hit 76.9 %, 23617.5 MB.
- prompt B 719 ms / 19.5 t/s; dense unchanged.
- eager `-lm none` llama same window: prefill 31.62 / 54.57 / 95.13 / 166.29
  tok/s → ours **1.83–2.0× / 1.65–1.67× / 1.36–1.39× / 1.11–1.12×**; decode
  8.40 / 8.97 / 7.90 / 7.87 → ours **2.3× / 2.5–2.6× / 2.9–3.0× / 2.8×**.
- Remaining: projection GEMMs (qkv 296 + o+add 224 ms at p16; fusion/wider tiles),
  further FFN variants (8 tokens/thread, 4-row tail, int8-dot4), GQA-8/2-token
  attention, q4/f16 GQA versions, post-marker fence wait, residual DMA/prefetch,
  `inferdna2 bench` matrix, IQ3_XXS feature round.

**Optimization round 13 (M6, 16×64 Q4_K projection GEMM tile; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.16 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§21).** After round 12 projections dominated the attention side at p16 (norm+qkv
296 ms, o+add 224 ms, ~1.5 TFLOPS). New `gemm_q4_k_n64.comp`: 16 tokens × 64
outputs/WG, 128 threads, 4 tokens × 2 rows/thread, same 16 KB X LDS staging;
per qb byte 16 FMA, 2 W bytes (0.125/FMA vs 0.25), 4 dequant (0.25/FMA vs 0.5),
8 X LDS (0.5/FMA). Accumulation order per (token,row) identical → bitwise
identical (bench warm stats exactly 76.9 %, 23 617.5 MB; ids unchanged).
`dispatch_gemm` picks it for Q4_K (MoE q/k/o + dense) when `INF_GEMM64` is on
(default; `=0` restores 16×32); q6_k stays 16×32.

Measured (idle GPU, upload 6.93 GB/s):
- p16 prefill **2229.0–2230.7 ms (194.1–194.3 t/s)** vs round-12 2337–2343
  (184.8–185.3) = **−4.7 %**; 4-gen 44.8–45.1 ms/tok (22.2–22.3 t/s); ids
  `[576, 3974, 13876, 38835]`.
- p8 prefill **1593.1–1595.2 ms (136.0–136.2 t/s)** vs 1641–1684 = **−3.5 %**;
  8-gen 42.8–43.1 ms/tok; ids identical.
- bench p2/p4 runs=2: p2 940.3/859.1 ms (58.5/64.0 t/s), gen 20.19/20.47;
  p4 1169.0/1179.1 ms (93.2/92.4 t/s), gen 22.91/22.51; overall gen 21.45 t/s;
  hit 76.9 %, 23 617.5 MB.
- prompt B 721.6 ms prefill / 1645.9 ms 32-gen (19.4 t/s, 51.4 ms/tok), ids
  same; dense ids same (prompt 20.2–22.1 ms, decode 4.4–5.0 ms).
- eager `-lm none` llama same window: prefill 31.86 / 54.23 / 94.89 / 166.04
  tok/s → ours **1.84–2.0× / 1.70–1.72× / 1.43× / 1.17×**; decode 8.90 / 8.68 /
  7.88 / 7.43 → ours **2.3× / 2.6× / 2.9–3.0× / 3.0×**.
- Remaining: 16×64 Q6_K projection tile (v/dense), further FFN variants, GQA-8/
  2-token attention, q4/f16 GQA, post-marker fence wait, residual DMA/prefetch,
  `inferdna2 bench` matrix, IQ3_XXS feature round.

**Optimization round 14 (M6, 16×64 Q4_K grouped FFN tile; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.17 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§22).** Round-11's 16-token grouped FFN kernel (16 tokens × 32 outputs, 4 tokens
× 1 row/thread) did 1.0 X-LDS/FMA. New `moe_group_gemm_q4k_n64.comp`: 16 tokens
× 64 outputs/WG, 128 threads, 4 tokens × 2 rows/thread; per qb byte 16 FMA, 2 W
bytes (0.125/FMA), 4 dequant (0.25/FMA), 8 X LDS (0.5/FMA); same 16 KB X LDS and
same accumulation order → bitwise identical (bench warm stats 76.9 % /
23 617.5 MB exact; ids unchanged). Q4_K gate/up for big groups use it (Q6_K down
keeps 16t: 4 streams × 4 tokens × 2 rows = 32 accumulators would be too many);
grid x `ff/64`; `INF_MOE_GROUP_N64=0` restores 16t.

Measured (idle GPU, upload 6.93 GB/s):
- p16 prefill **2178.2 ms (198.8 t/s)** vs round-13 2226.8–2231 (194.1–194.4) =
  **−2.2 %**; 4-gen 44.5 ms/tok (22.5 t/s), ids `[576, 3974, 13876, 38835]`.
- p8 prefill **1577.0 ms (137.6 t/s)** vs 1592.4–1595.2 (136.0–136.2) = **−1.0 %**;
  8-gen 42.9 ms/tok; ids identical.
- bench p2/p4 runs=2: p2 943.8/862.2 ms (58.3/63.8), p4 1174.4/1184.4 (92.8/92.0);
  unchanged within noise; hit 76.9 %, 23 617.5 MB identical.
- eager `-lm none` llama same window 31.86 / 54.23 / 94.89 / 166.04 tok/s →
  ours **1.83–2.0× / 1.70–1.71× / 1.45× / 1.20×**; decode 8.90 / 8.68 / 7.88 /
  7.43 → ours **2.3× / 2.6× / 2.9–3.0× / 3.0×**.
- Remaining: 16×64 Q6_K grouped down + projection tiles, 8 tokens/thread/4-row
  tail FFN variants, GQA-8/2-token attention, decode double-buffer sync, residual
  DMA/prefetch, `inferdna2 bench` matrix, IQ3_XXS feature round.

**Optimization round 15 (M6, expert-cache default 5632 MiB; see
[M6_RESULTS.md](M6_ROUNDS.md) §2.18 and [M6_VALIDATION.txt](M6_VALIDATION.txt)
§23).** Idle-GPU cache sweep: 36–37 slots/layer fit at 5120–6144 MiB (6144 gives
the same 37); default raised 4608 → **5632** in CLI/server/engine (`--expert-cache-mib`
still overrides; auto-fit walks down — 128K q4 lands at 18 slots/layer).
- p8: prefill 1578 → **1514 ms (143.3 t/s)**, decode 42.8 → **38.1 ms (26.2
  t/s)**, hit 48.1 → 52.8 %, bytes 7335 → 6569 MB; p16: prefill 2178 → **2132 ms
  (202.9–203.2 t/s)**, decode 44.6 → **40.1 ms (25.0 t/s)**, hit 41.4 → 45.6 %,
  bytes 7220 → 6610 MB; p4: prefill 1169 → **1115 ms**, gen 22.9 → **25.9 t/s**,
  bytes 6830 → 6047 MB; p2 bench: gen 20.2 → **22.1–22.9 t/s**, prefill 940/862
  → 899/807 ms, overall bench gen 21.45 → **23.92 t/s**; prompt B 722 → **641 ms**
  prefill, 19.4 → **21.4 t/s** 32-gen; dense ids unchanged.
- Q6 16×64 grouped tile (32 accumulators): **negative** p16 +5.0 %, p8 +3.5 % →
  opt-in `INF_MOE_GROUP_Q6_N64=1` only, default off. Chunk 384 on p16 2614 ms /
  9445 MB vs 512 2178 / 7220 → 512 kept. 128K q4: 18 slots auto-fit, prompt
  1094 ms (50.3 t/s), decode 60.1 ms (16.6 t/s; 47.5 ms / 21.1 t/s in round-9
  window).
- Eager `-lm none` llama same window: prefill 31.71 / 54.93 / 95.49 / 166.78 →
  ours **1.93–2.15× / 1.77–1.78× / 1.50× / 1.22×**; decode 8.91 / 8.98 / 7.97 /
  7.97 → ours **2.5–2.6× / 2.8–2.9× / 3.3× / 3.1×**.
- Remaining: `inferdna2 bench` length/depth matrix + medians, decode double-buffer
  sync, residual DMA/prefetch/cache tuning, FFN variants, q4/f16 GQA, IQ3_XXS.

**Optimization round 16 (final; cold length matrix, decode-sync headroom, IQ3_XXS scoping, stop; see [M6_RESULTS.md](M6_ROUNDS.md) §2.19 and [M6_VALIDATION.txt](M6_VALIDATION.txt) §24).** Fresh-process cold matrix (p2 paragraph ×2/4/8/16 = 108/216/432/864 tokens, `--max-new 8`) vs eager `-lm none` llama same window:
- ours prefill **93.0 / 141.0 / 201.9 / 217.0 t/s** (1161 / 1532 / 2140 / 3981 ms; 864 tokens = 2 chunks 512+352, 9194 MB), decode **24.7 / 26.3 / 26.8 / 25.8 t/s** (40.5 / 38.1 / 37.4 / 38.8 ms/tok), hit 61.7 / 53.6 / 46.7 / 64.9 %;
- llama eager prefill 54.62 / 95.67 / 168.15 / 150.51 t/s, decode 9.33 / 9.54 / 8.94 / 7.25 t/s → ratios **1.70× / 1.47× / 1.20× / 1.44×** prefill, **2.65× / 2.76× / 3.00× / 3.56×** decode; greedy ids identical at all lengths.
- Decode sync headroom p8: default 37.4 ms vs poll off 38.1 / overlap off 38.1 / both off 38.6 (~0.7 ms/tok each; fence double-buffer <1 ms → low return).
- IQ3_XXS scoping: `S:\qwen4` models are `qwen35moe` (753 tensors; 8 types), `ernie4_5-moe` (389; 10 types), split Qwen4 (IQ3_S+IQ2_S) — no drop-in; IQ3_XXS block 98 B/256 confirmed; deferred future feature.
- **Stop:** 16 rounds landed; prefill 1.20–1.70× and decode 2.65–3.56× eager llama across 108–864 tokens; ids identical; remaining headroom (kernels tails, decode sync, q4 quality) is small or requires new architectures. Remaining levers in M6_RESULTS §5.

**Optimization round 17 (pass resumed; decode hot-protect cap + 2-row Q6_K down; see [M6_RESULTS.md](M6_ROUNDS.md) §2.20 and [M6_VALIDATION.txt](M6_VALIDATION.txt) §25).** Diagnostic first: temporary skip-dispatch showed FFN GEMVs total only ~4.5 ms/tok of ~38 ms and host ~0.3 ms/tok; long generations are **expert-miss upload bound over PCIe (~6.9 GB/s)**. Bug: 
esolve_and_stage used protect_n = slots_per_layer (all 37 hot experts protected), so any non-hot miss evicted a protected hot expert and thrashed the hot set. New default protect_n = max(2, slots_per_layer/8) = 4 (env INF_MOE_PROTECT=<n> overrides). Also added moe_down_accum_q6k_2r.comp (2 rows/WG: lanes 0..15 row0, 16..27 row1 → 24/32 active vs 12/32 at K=768, half the WGs; INF_MOE_DOWN2R=0 restores; ~1.5 % at 64-gen, neutral short).
- p8 64-gen: 50.8 → **44.6 ms/tok (22.4 t/s)**, upload 16 312 → **13 664 MB (−16 %)**, hit 58.9 → 59.8 %; protect sweep optimum 4–8 (37: 50.8, 24: 47.8, 16: 46.3, 8: 45.1, 4: 44.8, 2: 45.5, 0: 45.3 ms).
- p2 64-gen: 56.2–57.1 → **46.5 ms/tok (21.5 t/s)**, upload 17 456 → **13 276 MB (−24 %)**, hit 73.5 → 76.9 %.
- bench p2,p4 runs=2: overall gen **23.92 → 24.85 t/s**; p2 22.78/24.81 t/s (43.9/40.3 ms), p4 26.22/25.89 (38.1/38.6), prefill 900.0/810.8 and 1113.8/1125.4 ms; hit 81.9 %, 20 480.6 MB.
- p8 8-gen unchanged 37.6 ms (26.6 t/s), prefill 1515–1517 ms; p16 4-gen 39.5–39.6 ms (25.2–25.3 t/s), prefill 2134–2136 ms; 128K q4 unchanged 73–74 ms/tok (protect 37/4/2/0), prompt 1094 ms; dense ids same.
- prompt B: prefill 650 → 699 ms (tradeoff), 32-gen 1494.7 → **1382.3 ms (23.1 t/s, 43.2 ms)**, upload 7361 → 6946 MB; net 2137 → 2082 ms; ids same.
- llama eager -lm none -n 64 same window: p2 63.32 ms/tok (15.79 t/s), p8 63.58 ms/tok (15.73 t/s) → ours **1.36× / 1.42×**; -n 8 numbers (8.91/8.98/7.97/7.97 t/s, with fixed ~0.4 s eval overhead) → our 8-gen **2.5–3.3×**.
- Remaining: further decode miss-cost reduction (value/rank-aware pool eviction, next-layer miss prefetch, fewer bytes/miss), kernel tails, IQ3_XXS (deferred), q4 quality.
**Optimization rounds 18-20 (pass continued; see [M6_RESULTS.md](M6_ROUNDS.md) §2.21-§2.23 and [M6_VALIDATION.txt](M6_VALIDATION.txt) §26-§28).** R18: preload tick reversal and fewer preloaded experts were negative (p8 64-gen 44.6→46.1 ms; p8 prompt+gen 4484 vs 4632-4855 ms) → reverted; decode breakdown (temporary skip toggles, removed): FFN GEMVs ~4.4 ms, qkv GEMVs ~8.8 ms, head ~3.0 ms of 37.2 ms/tok. R19: gemv_q4_k_r4 / gemv_add_q4k_r4 (4 output rows/wave, shared x loads, 4× fewer waves; bitwise identical; INF_GEMV_R4=0 disables): small ~1 % decode gain (p8 64-gen 44.1→43.7 ms, prompt B 42.7→42.0 ms, p16 39.2→38.8 ms). R20: **word-load qs + 3-word scale/min extraction** in gemm_q4_k_n64, moe_group_gemm_q4k_16t/n64, moe_group_gemm_q6k_16t, moe_gate_up_silu_q4k (bitwise identical; Q4_K j-span 32 byte-loads → 8 words + 3 scale words; Q6_K block ~192 qs + 256 scale byte-loads → 60 packed word loads + 6 scale words): p16 prefill **2122→1841 ms (204→235 t/s, −13.2 %)**, p8 **1510→1375 ms (144→158, −8.9 %)**, p4 **1114→1022 ms (107 t/s)**, p2 **900→850/755 ms (64.7–72.8 t/s)**; p8 8-gen decode 37.0→35.9 ms; prompt B 676.5 ms / 24.0 t/s; 64-gen p2 22.3 / p8 23.4 t/s; cold matrix 108/216/432/864: prefill **98.4 / 154.4 / 232.3 / 256.3 t/s**, decode 25.8/27.6/28.2/27.3 t/s; eager llama same window prefill 31.90/54.73/97.80/171.16 → **2.03–2.28× / 1.95× / 1.61× / 1.37×**, decode 9.42/9.31/9.25/8.89 → **2.5–3.1×** (8-gen). Remaining: small-group 8-token fallback kernels (still byte-load qs), q6 GEMV scale words/lm_head multi-row, decode miss-cost reduction, attention/FFN tails, IQ3_XXS deferred.
**Optimization round 21 (final; 8-token grouped fallbacks; see [M6_RESULTS.md](M6_ROUNDS.md) §2.24 and [M6_VALIDATION.txt](M6_VALIDATION.txt) §29).** moe_group_gemm_q4k.comp / moe_group_gemm_q6k.comp (groups count <12; p2/p4 small groups, p8/p16 tail groups) rewritten with the round-20 word-load + 3-word scale scheme. Ids identical; warm stats shift 0.01–0.05 % (compiler FMA contraction in the reordered loop; documented, FP-equivalent). Measured: p2 prefill **831/718 ms (66.2–76.6 t/s)**, p4 **993/996 ms (109.6–109.8)**, p8 **1364 ms (159.1 t/s)**, p16 **1832 ms (236.4 t/s)**; bench overall prefill 89.9→**92.7 t/s**, gen 26.31 t/s; prompt B 676.5 ms / **24.2 t/s**; dense 17.4 ms / 4.2 ms. Final ratios vs eager -lm none llama same window: prefill **2.08–2.40× / 2.00–2.01× / 1.63× / 1.38×**, decode **2.5–3.1×** (8-gen), ~1.4–1.5× (64-gen); cold matrix 98.4/154.4/232.3/256.3 t/s prefill. Round-21 gains are small → **optimization pass complete**; remaining levers (q6 GEMV scales/lm_head multi-row, decode miss policy/prefetch, GQA-8 / qkv-o fusion, speculative n-gram, IQ3_XXS deferred, q4 quality) are in M6_RESULTS §5.
**Round 22 (feature: IQ3_XXS family support; see [M6_RESULTS.md](M6_ROUNDS.md) §2.26 and [M6_VALIDATION.txt](M6_VALIDATION.txt) §30).** Implemented IQ3_XXS (98 B/256), IQ3_S (110 B), IQ2_S (82 B) grid/sign dequant with tables generated verbatim from llama.cpp ggml-common.h (crates/inferdna2-gguf/src/iq_tables.rs, 2848 words), plus Q5_K and Q8_0 kernels because the IQ3_XXS recipes mix them in. CPU dequant + GPU row-dequant, GEMV, GEMM (16×32; grouped prefill reuses gemm_iq) and MoE fused gate/up/down (moe_gate_up_silu_iq, moe_down_accum_iq for IQ3_XXS/IQ3_S); tables appended to dense weights, MoE resident and every slot buffer (	ab push constant); loaders accept the new types; non-Q4_K MoE ttn_output runs GEMV+add; fixed latent CPU Q5_K qh[l] indexing and GGUF 4-D padded shapes. **Validation:** Qwen3-0.6B IQ3_XXS (266 MB, 3.665 BPW; IQ3_XXS 112/IQ2_S 56/IQ3_S 28/Q5_K 1) 32-gen ids exact vs llama with --kv f16 (5.6× prefill, 1.17× decode); isolated override models for Q5_K, Q8_0, IQ2_S, IQ3_XXS (v, FFN), IQ3_S all exact; Qwen3-30B-A3B IQ3_XXS (bartowski 11.65 GB; IQ3_XXS 120, IQ3_S 25, IQ2_S 48, Q8_0 48, Q4_K 48, Q5_K 49, F32 241) ids exact on "The capital of France is" and p2/p4/p8/p16; same window vs eager llama: prefill 4.56×/3.70×/3.35×/2.82×, 8-gen decode 5.2×/5.7×/5.8×/5.4×, 64-gen 30.3/32.2 t/s vs 8.59/8.61 (llama 12 GB > 8 GB VRAM partly on CPU); vs our Q4_K_M 64-gen 30–32 vs 22–23 t/s. **Limits:** IQ prefill kernels are byte-load (30B IQ prefill ~1.5× slower than Q4_K_M; word/n64 optimization next), no calibrated profile for IQ files, other IQ types not implemented, local S:\qwen4 IQ3_XXS models still require qwen35moe/ernie4_5-moe architectures.

**Optimization round 23 (IQ prefill/profile pass + ERNIE-4.5-MoE; see [M6_RESULTS.md](M6_ROUNDS.md) §2.27 and [M6_VALIDATION.txt](M6_VALIDATION.txt) §31).** Part 1: 16×64 word-load IQ GEMMs (`gemm_iq_n64` + specialized IQ3_XXS/IQ3_S/IQ2_S), `gemm_q5k_n64`, `gemm_q8_0_n64`, `gemm_iq4xs_n64`, `gemm_iq4nl_n64`; n64 default for IQ; sequential grouped IQ path fixed (`ty` + slot table); calibrated IQ3_XXS profile (`inferdna2 calibrate`, 8 prompts, 47,232 selections, 5 s). 30B IQ3_XXS p2/p8/p16 prefill **785/1367/2106 ms (70.1/158.7/205.6 t/s)**, greedy ids unchanged; 64-gen p2/p8 26.7/28.0 t/s (hits 80.7/64.1 %); same-window llama p2 64-gen 4532 ms + 8307 ms -> 5.65×/3.52× (GPU window ~1.3× slower than round 21). Part 2: ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS (8.89 GB, `ernie4_5-moe`): 28 layers (dense layer 0 IQ4_XS, 27 MoE layers 64 experts top-6 + per-layer router bias + shared expert n_ff=3072), tied Q6_K output, NORM RoPE, GQA 20/4, no q/k norm; IQ4_XS/IQ4_NL formats; SentencePiece tokenizer + chat-template startswith/endswith; deterministic greedy prompts match llama token-for-token on token and grouped paths; chat prompt 38 tokens 128-gen 895 ms prefill (42.4 t/s) + 6844 ms (18.7 t/s, 53.5 ms) vs llama 7.21/7.67 t/s (**5.9×/2.44×**, ctx 4096 + profile). Limits: decode expert-miss bandwidth-bound; `qwen35moe`, Qwen4 split shards, Muse-Glimmer and other IQ recipes remain deferred; `cargo test --workspace` passes (incl. SPM test).

**Round 24 (speculative decoding v1 + Stage-0 spikes; see [M6_RESULTS.md](M6_ROUNDS.md) §2.28/§3.5 and [M6_VALIDATION.txt](M6_VALIDATION.txt) round 24).** Implemented opt-in speculative decoding for pure-greedy generation: `verify_drafts` capture path in dense and MoE engines (`[8][vocab]` logits, batched rmsnorm + lm_head GEMM; MoE forces sequential grouped prefill + capture), prompt-lookup n-gram drafter, dense draft model (`--draft`) with tokenizer/vocab validation and lockstep draft KV (prefill reuse/decode/rollback), greedy-exact verification with per-position stop handling and KV rollback, CLI flags `--spec off|prompt|draft|auto`, `--draft`, `--spec-k`, `--spec-ngram`, `GenResult.spec_drafted/spec_accepted`, `INF_SPEC_DEBUG`. Greedy ids identical to `--spec off` on 30B IQ3_XXS (draft k=4 and prompt lookup), dense 0.6B, and ERNIE prompt lookup, plus stop-id/max-new/non-greedy-with-draft checks; unit tests `spec_tests`. **Performance negative with the current verifier** (30B IQ p2 64-gen draft k=4 13.8 vs 30.7 t/s, accepted 90.9 %, verify 249-270 ms per 4 drafts; dense 0.6B 32-gen prompt lookup 92.0 vs 146.2 t/s; ERNIE 24-gen 11.7 vs 25.4 t/s) because small-m batched/grouped verification is ~2x slower per token than decode and draft adds 25-29 ms/block; kept default-off pending a decode-shaped verifier or MTP/DFlash. Stage-0 spikes: dense-draft acceptance 90.9 %; CPU Q4_K GEMV AVX2 one-thread 1.5x slower than 6.9 GB/s upload, but batched 16/8 experts with 4-8 amortized threads 0.36-0.44x upload time (CPU-share viable only with a persistent multi-thread pool; not wired yet); bench matrix/hygiene run (3-run p2/p8 for 30B IQ and ERNIE: cold run 0 expert-cache effect, table MB/tok includes prefill bytes; Q4_K_M bench hit a VRAM auto-fit allocation failure in this window). Limits: spec greedy-only, verifier slow, draft adds VRAM (target cache 54->45 slots on 8 GB), CPU-share deferred, `qwen35moe`/Qwen4 split shards/Muse-Glimmer still open.

**Round 25 (CPU-share of missed MoE experts; see [M6_RESULTS.md](M6_ROUNDS.md) §2.29 and [M6_VALIDATION.txt](M6_VALIDATION.txt) round 25).** Implemented opt-in CPU-share for Q4_K/Q6_K expert layers: `crates/inferdna2-engine/src/cpu_share.rs` (AVX2+FMA/scalar Q4_K/Q6_K dot kernels, persistent per-worker-channel pool, row-split GateUp/Down tasks), host arena CPU pointers for both imported and fallback arenas, ffn-norm `xn` host copy with router readback, `resolve_and_stage_ex` CPU miss assignment (no slot/upload; counted as miss; default min 2 misses in a layer, max 1 expert/layer via `INF_CPU_SHARE_MIN/MAX`), and `decode_token_qwen_cpu_share` (async GPU FFN for hits/uploads + CPU pool for misses + h-float partial upload/add + next pre-attn/head). CLI `--cpu-share <threads>`; auto-disables on models without Q4_K/Q6_K expert layers (IQ3_XXS/ERNIE) and keeps the normal path. **Measured:** Qwen3-30B-A3B-Q4_K_M, p2, ctx4096 kv q8, 24 slots/layer, 64-gen: baseline 5864.5 ms (91.6 ms/tok, 24507 MB uploaded) -> `--cpu-share 4` 4009.6 ms (**62.7 ms/tok, 1.46x**, 18991 MB uploaded, -22.5 %), greedy ids identical (64/64). All-miss CPU-share is slower (80.7 ms/tok at 16-gen; in-engine CPU expert ~0.67 ms vs 0.42 ms upload), so default is capped. Kernel unit tests pass; `cargo test --workspace` passes. **Limits/next:** only Q4_K/Q6_K CPU kernels (IQ3_XXS/IQ3_S/IQ4_XS and ERNIE CPU-share next); per-layer pool dispatch overhead still visible; Q4_K_M needs `--expert-cache-mib 3500` in this window (default 5632 auto-fit failure persists); `qwen35moe`/MTP, Qwen4 split shards, Muse-Glimmer still open.

**Round 26 (IQ CPU-kernel diagnosis, qwen35/qwen4 tokenizer, architecture scoping; see [M6_RESULTS.md](M6_ROUNDS.md) §2.30 and [M6_VALIDATION.txt](M6_VALIDATION.txt) round 26).** Added `QWEN35_PRETOKENIZER` and `pre=qwen35|qwen4` support in inferdna2-tokenizer (ids match `llama-tokenize` on Qwen3.5-4B, Cyber-Tiel qwen35moe and Qwen4 shard1 across 5-6 strings incl. contractions/unicode/code). Added `inferdna2 gguf` byte sizes for IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M so Qwen4 split shards and hybrid models can be inspected; scoped qwen35 dense (33 blocks, hidden 2560, Gated DeltaNet + full attention every 4, MTP), qwen35moe (41 blocks, 256 experts top-8 FFN 512 IQ2_S/IQ3_XXS, shared Q6_K, MTP) and qwen4exp (35 GiB 2-shard; hyper-connections, attention indexer, PLE, IQ1_M/IQ2_XXS/IQ2_XS). Diagnosed ERNIE CPU-share divergence: IQ3_XXS/IQ3_S CPU kernels match baseline; IQ4_XS needed the GPU `moe_down_accum_iq` whole-word `scales_l` formula (differs from `gemv_iq`/ggml per-byte reference — potential GPU decode issue to verify); ERNIE CPU-share remains disabled (scalar IQ ~12 ms/expert vs 0.76 ms upload). Default CPU-share remains Q4_K/Q6_K; `INF_CPU_SHARE_TYPES` is a diagnostic override only. Next: qwen35 hybrid engine bring-up -> qwen35moe; open IQ4_XS formula check.

**Round 27 (IQ4_XS `scales_l` bug fix; see [M6_RESULTS.md](M6_ROUNDS.md) §2.31 and [M6_VALIDATION.txt](M6_VALIDATION.txt) round 27).** Fixed IQ4_XS `scales_l` indexing in `shaders/moe_down_accum_iq.comp` and `shaders/gemm_iq4xs_n64.comp` (per-byte `scales_l[ib/2]`; previously a whole-word shift duplicated byte 0 for all 8 subblocks) and restored the CPU `iq4xs_dot` to the same per-byte form. ERNIE-4.5-MoE p2 raw 16-gen now matches llama.cpp b13413 exactly (`"I need to analyze this text. The user provided a long string of"`, ids `[23,23,93958,...]`); numeric and code prompts match llama `-ngl 99`; token and grouped paths agree. `"The first president..."` is backend-sensitive (`-ngl 99` vs `-ngl 0` differ) and the round-23 exact-match claim was obtained with the buggy formula — superseded. CPU IQ subsets (`iq3_xxs`, `iq3_s+iq3_xxs`, `iq3_s+iq4_xs`) all reproduce the fixed baseline; ERNIE CPU-share stays disabled (scalar ~12 ms/expert). Next: qwen35 hybrid engine bring-up -> qwen35moe.

**Round 28 (qwen35 CPU reference + Q6_K dequant fix; see [M6_RESULTS.md](M6_ROUNDS.md) §2.32 and [M6_VALIDATION.txt](M6_VALIDATION.txt) round 28).** Added `inferdna2-qwen35-ref` (inferdna2-cli bin) implementing Qwen3.5 dense hybrid forward on CPU (Gated DeltaNet layers, full attention every 4th layer with head_dim 256/GQA 16/4/q-k RMSNorm/64-dim partial NEOX RoPE/sigmoid gate, silu FFN, tied head). Exact 8-gen match vs llama.cpp b13413 on Qwen3.5-4B (`"The capital of France is"` → `" Paris.\nA. True\nB"`, ids `[11751,13,198,32,13,2912,198,33]`), top logprobs within 0.02-0.05. Found/fixed `inferdna2-gguf::dequant_q6_k` missing `scales[8..16]` offset for the second 128-half (added regression test); CPU dequant path only, GPU kernels unaffected. Next: port qwen35 hybrid to the Vulkan engine using the reference as oracle, then qwen35moe (IQ2_S MoE + shared expert + MTP).

**Round 29 (rename; see M6_RESULTS §2.33).** Project/binary renamed to **inferdna2** (`inferdna2.exe`); workspace crates `inferdna2-*`; qwen35 reference tool `inferdna2-qwen35-ref`; legacy `INF_*` debug env vars kept; `crates/inf-gguf` directory path retained while package is `inferdna2-gguf`. Smoke tests pass (help/tok/Q4_K_M cpu-share 8-gen ids identical, qwen35-ref " Paris" 11751); build/tests clean. Next: Vulkan qwen35 hybrid engine bring-up then qwen35moe (IQ2_S MoE + MTP).

**Round 30 (qwen35 CPU backend in inferdna2; see M6_RESULTS §2.34).** Moved the round-28 qwen35 hybrid forward into `inferdna2-engine::Qwen35Cpu`; `ModelConfig` accepts arch `qwen35` (main layers exclude MTP), `Runner::Qwen35Cpu` + `Session::open` branch make `run`/`chat`/`bench`/`serve` work on Qwen3.5-4B as a CPU fallback (~2.4 s/token, ~16 GiB f32 weights, f32 state, `--kv` ignored, `--spec` rejected, MTP skipped). `inferdna2 run --raw --max-new 8` still matches llama exactly (`" Paris.\nA. True\nB"`, ids `[11751,13,198,32,13,2912,198,33]`); `inferdna2-qwen35-ref` wraps the same type. Correction: ~0.4 s/token in round 28 was only the lm-head logits; full forward is ~2.4 s/token. Next: Vulkan qwen35 hybrid engine (GDN + head_dim-256/partial-RoPE/gated full attention + MTP), then qwen35moe (IQ2_S MoE + shared expert).

**Round 31 (qwen35 Vulkan hybrid engine; see M6_RESULTS §2.35).** Added `Qwen35Engine` and q35_{qprep,kprep,vstore,attn,conv,delta,gnorm} shaders: Gated DeltaNet (conv1d k=4 + state, L2 q/k, delta rule 32x128x128, gated RMSNorm) + full attention every 4th layer (joint Q+gate, q/k RMSNorm 256, partial NEOX RoPE 64, GQA 16/4x256, f32 KV, sigmoid gate) with existing gemv/rmsnorm/silu/add kernels. Default for arch qwen35 (`INF_QWEN35_CPU=1` keeps CPU fallback); token-by-token (no grouped prefill/MTP); prefix reuse disabled; `--spec` rejected. Measured Qwen3.5-4B: prompt 5 tok 157 ms, 8 gen 240 ms (30.1 ms/tok, ~80x CPU); raw 8-gen ids exact vs llama/CPU; prompt top-5 logits match CPU to 3 decimals; 12-gen and second prompt token-for-token CPU==Vulkan. Next: qwen35moe (IQ2_S MoE + shared expert + MTP/Q3_K/Q8_0) and qwen35 grouped prefill/attention optimization.

**Round 32 (qwen35moe Vulkan engine; see M6_RESULTS §2.36).** Added `Qwen35MoeEngine` + `Runner::Qwen35Moe` for arch `qwen35moe` (Cyber-Tiel 35B-A3B): 40 main layers (30 GDN + 10 full attention reusing q35 shaders with n_kv=2), 256 experts top-8 FFN512 (IQ2_S gate/up via new `ty=1` branch in moe_gate_up_silu_iq.comp; IQ3_XXS on 37 layers / IQ4_XS on 34/38/39 down), shared expert 512 (Q6_K/Q8_0) gated by sigmoid(ffn_gate_inp_shexp·xn) via new q35_shexp_add. Mmap host data + 2036 MiB resident VRAM + per-layer ~9.4 MiB expert slot upload (no cache/overlap/CPU-share), token-by-token, MTP skipped. Exact 16-gen (` Paris.\nThe capital of France is Paris.\nThe capital of France is`) and p2 8-gen vs llama; 110–135 ms/token; load 1.8s. Next: expert LRU cache + overlap/grouped prefill for qwen35moe, MTP blk.40/draft, qwen4exp + split-GGUF.

**Round 33 (qwen35moe LRU expert cache; see M6_RESULTS §2.37).** Per-layer LRU expert cache in Qwen35MoeEngine (`INF_Q35MOE_CACHE_MB`, default 3072 → 65 slots/layer, ~3047 MiB; 0 keeps 8 slots/layer); cache buffer = n_layer×cap×slot_stride + IQ tables at end; only misses copied from mmap via host staging into absolute per-layer slots; cache persists across prompts. 16-gen raw: 2159.7 → 1371.1 ms (7.4 → 11.7 tok/s, 1.57x; 0/1024/2048/3072/4096 MiB = 1909.7/1628.0/1405.0/1371.1/1370.4 ms); ids unchanged exact; ~65% expert hit by token 19. Next: MTP blk.40/draft or qwen4exp + split-GGUF; optional overlap/grouped prefill, spec rejection sampling/draft calibration, ERNIE/IQ CPU-share.

**Round 34 (qwen35moe one-submit pipeline + table-only cache init; see M6_RESULTS §2.38).** 41 submits/token vs 81 (embed+attn0+router0; then FFN l + attn l+1 + router l+1; head on last); cache init copies only IQ tables (no 3GiB zero-fill; whole 16-gen run 5.43s). 16-gen 1328.0 ms / 12.0 tok/s / 83.0 ms/tok (1.63x vs round32 no-cache; ids exact); p2 prompt 4500.6 ms (1.67x), 8-gen 463.9 ms / 17.2 tok/s (1.89x). Remaining: MTP blk.40/draft, qwen4exp+split-GGUF, transfer overlap/grouped prefill, prompt-prefix rollback, optional spec rejection/draft calibration, ERNIE/IQ CPU-share.

**Round 35 (hybrid prompt-prefix reuse via full state snapshots; see M6_RESULTS §2.39).** Added Runner::supports_state_snapshot/snapshot_state/restore_state and engine methods for qwen35/qwen35moe: snapshot = used KV prefix per full-attn slot + conv state + delta state (magic Q35S, host staging buffer, barriers), stored by Session after each generate and restored when the snapshot position equals the next prompt's reused prefix; otherwise hybrid family resets. Serve test: 12 cached tokens → qwen35 prompt 34 ms vs 158 ms (5 new), qwen35moe prompt 68 ms vs 808 ms; outputs identical. Exact-position only, no disk persistence; MTP blk.40, qwen4exp + split-GGUF, Qwen35moe overlap remain.

**Round 36 (qwen35moe cache default 4096 + real chat template; see M6_RESULTS §2.40).** Expert cache default INF_Q35MOE_CACHE_MB=4096 (87 slots/layer = 4078.1 MiB) with allocation-halving fallback (cap/bytes/tab_word recomputed on alloc failure, down to 8 slots; >4 GiB targets halved before alloc). p2 8-gen 426.2 ms / 18.8 tok/s (vs 463.9 ms at 3072), prompt 4418.7 ms; 16-gen 1324.9 ms / 12.1 tok/s; ids exact. Tokenizer rewrite_py_str_methods generically converts ident.startswith/endswith; qwen35moe real 192-token template renders (chat hi → "Hi. What do you need?", prompt 12.1 s cold, gen 404 ms / 17.3 tok/s); dense qwen35 chat unchanged; fallback kept for chained split/rstrip/lstrip. Remaining: MTP blk.40/32, qwen4exp + split-GGUF, copy/compute overlap/grouped prefill, spec rejection/draft calibration, ERNIE/IQ CPU-share.

**Round 37 (spec rejection sampling + adaptive draft length; see M6_RESULTS §2.41).** sampling.rs exposes build_dist/prob_of/residual_dist and Sampler::{sample_dist,next_uniform}; Session supports non-greedy --spec draft with rejection sampling (accept min(1,q/p); residual max(0,q-p) on rejection; target bonus on full acceptance) and adaptive draft length (spec_k_cur: start --spec-k, +1 to 8 on full acceptance, max(1,accepted) on rejection; INF_SPEC_DEBUG k_next); --spec prompt remains greedy-only and non-greedy falls back to baseline exactly. Validation: unit test distribution/residual; 0.6B and 30B+0.6B greedy draft ids exact vs baseline; 30B+0.6B non-greedy run exercises residual path (" Paris. The capital of the United Kingdom"); prompt non-greedy matches baseline ids. Spec still opt-in/slower. Remaining: MTP blk.40/32, qwen4exp + split-GGUF, qwen35moe overlap/grouped prefill, tests/docs.

**Round 38 (hybrid prompt reuse for identical prompts/prefixes; see M6_RESULTS §2.42).** Session dual snapshots: prefill_snapshot (pos=prompt.len(), state+logits) and end_snapshot (pos=KV end, state+logits); reuse tries end then prefill against lcp(kv_tokens,prompt); full match skips prefill and uses stored logits; extended prompts restore end state and prefill suffix only. Serve: dense identical 5 tok 0 ms prompt (158→0), extended 13 tok 12 cached/1 new 34 ms; qwen35moe identical 5 tok 0 ms (829→0), extended 12/1 69 ms, identical gen 31.4 t/s (warm cache); outputs identical. Exact snapshot-position matches only; two snapshots/session in host RAM. Remaining: MTP blk.40/32, qwen4exp + split-GGUF, qwen35moe overlap/grouped prefill, tests/docs.

**Round 39 (multi-turn chat reuse via assistant-header snapshots; see M6_RESULTS §2.43).** assistant_header_ends scans `<|im_start|>assistant\n`; Runner::prefill_with_snapshots captures hybrid state during suffix prefill; Session keeps last <=4 boundary snapshots (no logits), tries end → prefill → boundary. Serve 3-turn chat cached: dense 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe 0/199/222 (turn1 11730 ms; turn2 1503 ms/21 new; turn3 1352 ms/20 new); replies unchanged. Exact-position only; capture cost in prompt time; memory up to 4 boundary + prefill + end snapshots/session. Remaining: MTP blk.40/32, qwen4exp + split-GGUF, qwen35moe overlap/grouped prefill, docs/tests.

**Round 40 (fast hybrid snapshots; see M6_RESULTS §2.44).** snap_buf prefers HOST_CACHED coherent staging (save 434→24 ms dense, ~35 ms moe; restore 15/20 ms); batched region copies (4 submits vs 18/22; in-memory layout K-group then V-group); INF_SNAP_DEBUG=1 prints [snap] timings. Re-measured 3-turn chat prompt: dense 444/946/900 ms (was 735/1239/1228), qwen35moe 11335/1096/938 ms (was 11730/1503/1352); cached 0/9/34 and 0/199/222; replies identical. Remaining: MTP blk.40/32, qwen4exp + split-GGUF, qwen35moe overlap/grouped prefill.

**Round 41 (split-GGUF loader; see M6_RESULTS §2.45).** GgufSet opens all shards from any shard path, verifies split.no/count, merges tensor index across shards, metadata from metadata shard; tensor_bytes borrows owning shard mmap; inferdna2 gguf prints merged model with sN tags. qwen4exp 2-shard: 912 tensors / 35570.5 MiB (shard2 per_layer_token_embd 21.76 GB); shard1 tokenizer works; single-shard unchanged; unit test split_name_parsing. qwen4exp inference (ModelConfig from GgufSet, mHC/PLE/QSA/BF16/IQ kernels) still pending; MTP blk.40/32 pending.

**Round 42 (qwen35moe cache cap resilience; see M6_RESULTS §2.46).** INF_Q35MOE_CACHE_MB over-cap and allocation-failure paths reduce in 256 MiB steps (not halving), warn requested→effective; 4096 MiB is effective max (4 GiB offset cap, 87 slots/layer). 4352/4608/5120 requests settle at 4096; p2 8-gen 18.6–18.7 tok/s vs 15.5–16.2 when halved; ids exact. Remaining: MTP blk.40/32, qwen4exp inference (split loader done), qwen35moe overlap/grouped prefill.

**Round 43 (boundary snapshot retention; see M6_RESULTS §2.47).** Keep old header boundaries with pos<=reuse; merge with new suffix boundaries (dedup, max 4). 3-turn chat + identical turn3 + turn4: dense 0/9/34 → 62/0 (0 ms) → 58/28 (904 ms, was reset 0/86); moe 0/199/222 → 242/0 (0 ms, 76 ms gen) → 244/20 (912 ms); replies unchanged.

**Round 44 (help refresh + final validation matrix; see M6_RESULTS §2.48).** Help updated (arch list, split GGUF, spec rejection/adaptive, qwen35moe cache env, bench spec stats, env section). Fresh matrix: qwen35 dense 8-gen ids exact, gen 239.5 ms/33.4 t/s; qwen35moe 16-gen ids exact, gen 1345.0 ms/11.9 t/s; p2 8-gen ids exact, gen 457.3 ms/17.5 t/s (range 426–457 ms); 30B IQ baseline vs draft-spec greedy ids identical (25.6 vs 8.2 t/s; drafted 8 accepted 3/37.5%); bench `--spec prompt` drafted 6 accepted 4 (66.7%); `cargo test --workspace` passes. Not implemented: MTP blk.40/32, qwen4exp inference, qwen35moe overlap/grouped prefill.

**Round 45 (periodic prefix snapshots + best <= LCP reuse; see M6_RESULTS §2.49).** `INF_SNAP_STRIDE` default 16 (0=off), `INF_SNAP_KEEP` default 8 (headers prioritized, periodic spread); restore greatest snapshot pos<=lcp then prefill remainder. Dense A 54 tok 1862 ms → C(shares48) 48 cached/6 new 193 ms → B(shares40) 32 cached/14 new 438 ms; qwen35moe A 4916 ms → C 48/6 275 ms → B 32/14 524 ms; chat regression unchanged (0/9/34, identical 62/0, turn4 58/28); unit test + 3 serve tests pass.

**Round 46 (batched dense qwen35 prefill; see M6_RESULTS §2.50).** q35 GDN/attention shaders count-loop; `Batch` + `forward_batch` (<=16 tokens) batched GEMM/RMSNorm/SiLU/add; `INF_Q35_BATCH` default 16 (0=token path); chunks break at snapshot points. Dense p2 54-tok prompt 1119.8 ms/48.2 t/s vs 1828.7 ms/29.5 t/s token (ids exact); 5-tok ids exact; serve A/C/B 1137/170/249 ms (48/32 cached); qwen35moe count=1 parity exact; workspace tests pass. Enables batched verify + MTP next.

**Round 47 (dense qwen35 native MTP + batched verify; see M6_RESULTS §2.51).** `--spec mtp` (`blk.32`, own KV, post-output-norm pending/chain hidden, catch-up in single/batched forwards, greedy, `--spec-k` up to 15, snapshots disabled); batched all-logits head + verify with GDN/pending backup and accepted-prefix replay; `--spec prompt` enabled on dense qwen35. p2 16-gen: gen 388.8 ms/41.2 t/s vs baseline 525.4 ms/30.5 t/s (1.35x, 16/16 accepted, ids exact); p2 32-gen MTP slower (1406.9 vs 1085.1 ms, r=10 replay ~250 ms); short 8-gen MTP slower (6/16 accepted); prompt spec exact but slower. qwen35moe speculation still rejected; workspace tests pass (serve 4).

**Round 48 (checkpointed verify rollback; see M6_RESULTS §2.52).** `q35_conv_ck`/`q35_delta_ck` record 16 per-token GDN state slots inside the batched verify (delta transposed vec4 groups + `q35_delta_restore`; ~804 MiB lazy VRAM; fallback to backup+replay). `set_pos` restores slot `keep` + pending row with no replay. p2 16-gen MTP k15: gen 373.1 ms/42.9 t/s vs baseline 525.4/30.5 (1.41x); p2 32-gen: gen 970.7 ms/33.0 t/s vs 1085.1/29.5 (1.12x; 1.11x end-to-end), r=10 rollback 356.5 ms; short 8-gen MTP 779.4 ms (baseline 242.2); ids exact; default ctx 4096 works; workspace tests pass. Next: confidence/early-stop MTP drafting; qwen35moe MTP (`blk.40`, Q3_K MoE experts); qwen4exp.

**Round 49 (qwen35moe native MTP; see M6_RESULTS §2.53).** Q3_K MoE kernels + `MtpMoe` (`blk.40`: Q8_0 attn/shared, F32 router, staged Q3_K experts, own KV, pending/chain hidden), target catch-up hooks, sequential exact verify via snapshot+pending rollback + replay; `--spec mtp` enabled for qwen35moe (other spec modes rejected). 16-gen: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 16 drafted/13 accepted=81.2%, ids exact). Default ctx16384 fits thanks expert staging (resident 346 MiB OOM'd). Dense MTP regression exact. Next: batched MoE target verify + qwen35moe prefill to turn high acceptance into speedup; qwen4exp; dense MTP early-stop.

**Round 50 (qwen4exp foundation; see M6_RESULTS §2.54).** ModelConfig qwen4exp from Gguf/GgufSet (`Qwen4Config`: mHC/PLE/QSA/GDN geometry, U64 n-gram multipliers); `inferdna2 q4` plan validates 912/912 required roles on the real 2-shard model (0 missing; quant histogram incl. BF16:78/IQ1_M:2/IQ2_XXS:11/IQ2_XS:9/IQ3_S:66; PLE table [128,160003584] Q8_0 20752 MiB). BF16 dequant+GEMV GPU kernels (unit test vs CPU) and mHC `mhc_mix`/`mhc_combine` reference with tests. Full qwen4exp forward still open (mHC GPU, PLE hash+conv, QSA indexer/key pool, GDN/MoE + IQ1_M/IQ2_XXS/IQ2_XS decoders, MTP). Dense regressions exact; workspace tests pass (engine 8, model 1).

**Round 51 (qwen4exp IQ dequant; see M6_RESULTS §2.55).** Added ggml IQ grid tables (IQ2XXS/IQ2XS/IQ1S/KMASK) and CPU `dequantize_row` for IQ2_XXS (66 B), IQ2_XS (74 B), IQ1_M (56 B); golden tests vs ggml `dequantize_row_iq*` are bit-exact (256/256, max diff 0.0; gguf tests 7). GPU decode kernels for these types and qwen4exp forward still open. Dense 8-gen ids unchanged.

**Round 52 (qwen4exp extra IQ GPU GEMV; see M6_RESULTS §2.56).** `extra_table_words()` (5666 u32: KSIGNS/KMASK/IQ2XXS/IQ2XS/IQ1S grids) + `gemv_iq_extra` kernel (W,X,O,T; ty 0/1/2) for single-token IQ2_XXS/IQ2_XS/IQ1_M; GPU test vs CPU dequant+dot passes (3 rows × 3 types, 1e-4; engine tests 9). q4 plan unchanged (912/912 roles). Still open: qwen4exp forward (grouped MoE, mHC/PLE/QSA/GDN/MTP); qwen35moe batched MoE verify/prefill; dense 8-gen ids unchanged.

**Round 53 (qwen4exp mHC GPU pipeline; see M6_RESULTS §2.57).** Added `mhc_norm`, `mhc_lo`, `mhc_mixed`, `mhc_combine` kernels + Q8_0 down/up GEMV; GPU test at hc=4/hidden=2048/rank=256 matches CPU reference (max mix diff 3.87e-7, max residual diff 2.38e-7; engine tests 10). q4 plan unchanged (912/912 roles); missing: PLE/QSA/GDN/grouped MoE/MTP. Dense 8-gen ids unchanged.

**Round 54 (qwen4exp PLE CPU reference; see M6_RESULTS §2.58).** `ple_rows` hash, `ple_rows_for_tokens` EOS-cut rules, and `ple_layer` (key/value, grouped RMSNorm, signed-sqrt gate, depthwise dilated conv history, SiLU, residual) with hand tests; engine tests 13. q4 plan unchanged (912/912). Still open: PLE GPU, QSA/GDN/grouped MoE/MTP; qwen35moe batching; dense 8-gen ids unchanged.

**Round 55 (qwen4exp PLE GPU + table gather; see M6_RESULTS §2.59).** Added `ple_gate`, `ple_norm_gated`, `ple_conv_add` + reused `gemv_bf16`/`mhc_norm`; GPU test at real PLE geometry matches CPU `ple_layer` (max hidden diff 2.74e-6, history 6.23e-6). `ple_embedding` gathers real Q8_0 table rows and `q4 --ple-sample` exercises hash→gather (rows in range, 2048 f32). Engine tests 14; q4 plan 912/912 roles; dense 8-gen ids unchanged. Remaining: qwen4exp QSA/GDN/grouped MoE/MTP/engine; qwen35moe grouped prefill/batched MoE verify (p2 baseline measured: prompt 4193.3 ms/12.9 t/s, gen 1718.2 ms/9.3 t/s).

**Round 56 (qwen4exp QSA selection reference; see M6_RESULTS §2.60).** Added `qsa_indexer_scores` (lightning indexer score formula) and `qsa_select_cells` (top-k pool blocks + tail + sentinel/mask) with hand tests; engine tests 16; q4 plan 912/912. Re-measured qwen35moe p2 baseline without debug: prompt 4140.6 ms (13.0 t/s), gen 954.5 ms (16.8 t/s); cache >4096 MiB clamped by 4 GiB offset cap. Remaining: QSA key pool/GPU attention, GDN, grouped MoE, MTP/wiring; qwen35moe grouped prefill/batched verify.

**Round 57 (qwen4exp QSA GPU score kernel; see M6_RESULTS §2.61).** Added `qsa_score` (Q,K,MASK,O; wave32/key; per-head subgroup dot, ReLU sum, scale+mask); GPU test at 4 heads × 128 dims vs CPU reference: max diff 1.49e-7, masked −inf. Engine tests 17; q4 plan 912/912. Remaining: QSA top-k/selection GPU, key-pool state, sparse attention, GDN, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify.

**Round 58 (qwen4exp GDN CPU reference; see M6_RESULTS §2.62).** Added `gdn_step` (GdnWeights/GdnShape/GdnState): fused qkv+z, fused beta/alpha, conv+history, L2 norm q/k, delta state [32][128][128], sigmoid-gated RMSNorm, ssm_out; hand test passes; engine tests 18; q4 plan 912/912. Remaining: QSA key-pool/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify.

**Round 59 (qwen4exp QSA key-pool CPU reference; see M6_RESULTS §2.63).** Added `rope_partial`, `qsa_query_rows`, `QsaKeyPool` (raw keys, kpool=4 mean+RMSNorm+RoPE pooled keys, query rows, pool/tail cell layout) with hand test; engine tests 19; q4 plan 912/912. Remaining: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify.

**Round 60 (qwen35moe per-layer expert cache; see M6_RESULTS §2.64).** Replaced the uniform expert slot stride with per-layer `layer_stride`/`layer_base`; default 4096 MiB now holds 98 slots/layer (was 87; 4055.5 MiB), expert staging addressed by absolute byte offsets (kernels unchanged). p2 54-token: prompt 4076.3 ms (13.2 t/s) vs 4140.6, gen 945.7 ms (16.9 t/s, 59.1 ms/step) vs 954.5; ids exact (baseline and MTP k4); workspace tests pass; dense ids unchanged.

**Round 61 (qwen4exp MoE CPU reference; see M6_RESULTS §2.65).** Added `moe_step` (router top-k softmax, routed experts, shared expert with sigmoid gate) with hand tests; engine tests 20; q4 plan 912/912. All qwen4exp layer types now have CPU references; remaining: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE GPU, MTP, wiring; qwen35moe grouped prefill/batched verify.

**Round 62 (qwen4exp QSA attention CPU reference; see M6_RESULTS §2.66).** Added `qsa_attention_step` (indexer query/pool/selection + gated GQA over selected cells + wo) with hand test; all qwen4exp layer types now have complete CPU step references; engine tests 21; q4 plan 912/912. Remaining: QSA GPU attention/selection, GDN GPU, grouped MoE GPU, MTP, engine wiring; qwen35moe grouped prefill/batched verify.

**Round 63 (qwen35moe verify snapshot trimming; see M6_RESULTS §2.67).** `snapshot_verify_state`/`restore_verify_state` copy only conv+delta of the 30 recurrent layers and skip the append-only KV copy: snapshot 85.9→62.8 MiB at pos54 (-27%; ~130→62.8 at pos1024). MTP k4 ids exact on 5-token 8-gen (10/7 accepted, rollback) and p2 16-gen (14/14); workspace tests pass; q4 plan 912/912; dense ids unchanged.

**Round 64 (qwen4exp GDN GPU pipeline; see M6_RESULTS §2.68).** Added `q4_gnorm` (sigmoid gate) + assembled GDN GPU step from `q35_conv`/`q35_delta`/`gemv_f32`; test at hidden2/groups1/rank1/state128/conv2 matches CPU `gdn_step` to 1.05e-9 (out), 0 (conv), 3.49e-10 (delta). Engine tests 22; q4 plan 912/912. Remaining: QSA GPU attention/selection, GDN real-weight wiring, grouped MoE GPU, MTP, forward engine; qwen35moe grouped prefill/batched verify.

**Round 65 (final verification/status; see M6_RESULTS §2.69 and docs/STRETCH_STATUS.md).** Re-verified current build: dense MTP k15 16-gen gen 382.3 ms (41.9 t/s) vs baseline 516.1 ms (31.0 t/s) = 1.35×, 16/16 accepted; qwen35moe p2 prompt 4132.8 ms, gen 918.4 ms, 98 slots/layer, ids exact; MTP k4 ids exact; q4 912/912 roles + PLE sample. Tests engine 22/gguf 7/model 1/serve 4/tokenizer 1. Open: qwen4exp forward engine (QSA GPU attention/selection, GDN real-weight wiring, grouped MoE GPU, MTP, wiring); qwen35moe batched verify/grouped prefill/64-bit cache offsets.

**Round 66 (qwen35moe batched prefill; see M6_RESULTS §2.70).** Chunked layer-major batched attention/GDN/router + shared expert; per-token routed MoE with per-row sets and double-buffered async staging; batch path in prefill/prefill_with_snapshots. p2 prompt 3995→2887 ms (1.38×, 18.7 t/s); read gap vs llama −66%→−49%, write +187% unchanged; long 162-token 1.38×; ids exact incl. MTP k4; tests engine 22; q4 plan 912/912; dense unchanged. Remaining: grouped routed-MoE IQ kernels, faster staging, MTP-active prefill.

**Round 67 (engine flow/capability registry; see M6_RESULTS §2.71 and `docs/ENGINE_FLOW.md`).** Added `capabilities.rs` (`probe_features`, `module_cards` ~40 capability cards, `resolve(cap, formats, arch)`, `build_flow`, `FlowReport`) and `inferdna2 flow/plan <model.gguf>` (feature → capability → chosen module/reuse/gaps; help updated). No inference change; workspace tests pass (engine 24 = +2 resolver tests, qwen4exp 17, gguf 7, model 1, serve 4, tokenizer 1); flow reports on qwen35moe, qwen4exp, Qwen3-30B-A3B-IQ3_XXS, Qwen3-0.6B-Q4_K_M. Registry exposes the real reuse seams: `moe.rs` already groups Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS via `encode_expert_group`/`gather_rows`/`moe_group_accum` and `gemm_iq2s_n64` decodes IQ2_S (`ty=1`) → qwen35moe needs IQ2_S grouped + port; qwen4exp needs grouped IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S + QSA selection/sparse attention + wiring of existing mHC/PLE/GDN/MoE/head/state primitives. Underlying asks unchanged: grouped IQ MoE + layer-major macro-chunk schedule, runtime extraction, qwen4exp forward recipe, then attention/indexer/staging/MTP.

**Round 68 (qwen35moe host-imported expert arena + direct DMA; see M6_RESULTS §2.72).** Preload all 120 expert tensors (gate/up/down × 40 layers, 10.35 GiB) into VirtualAlloc'd RAM imported via `VK_EXT_external_memory_host` (~5.2 s load); `stage_experts` is now LRU-only and `append_ffn` DMAs gate/up/down directly arena→VRAM slot with three GPU `cmd_copy_buffer` calls per token. Staging path retained (`INF_Q35MOE_ARENA=0`) and auto-fallback if import is unavailable; staging preallocated before the expert cache. Expert cache is capped against `VK_EXT_memory_budget` minus `INF_Q35MOE_HEADROOM_MB` (default 1024) so the desktop/post-cache allocations cannot strand the cache (86 slots on busy desktop vs 98; fixes a real 11 KiB table-upload failure at 98 slots under desktop VRAM use). A/B at 86 slots same window: staging prompt 2923.7 ms / gen 968.0 ms (60.5 ms/step) vs arena **2173.9 ms (24.8 t/s) / 652.7 ms (24.5 t/s, 40.8 ms/step)** — 1.34x/1.48x; repeat 2213.8/663.4. vs round 66: prompt 2887→2214 ms (−23.3%, 1.30x), decode 59.1→41.5 ms/step (−29.8%, 1.42x). vs llama b13413 same window (read 1557.6 ms/34.7 t/s, write 203.65 ms/tok/4.91 t/s): read gap −49%→**−30%**, write **+391%** (5.0x). ids exact p2/short-8/MTP k4 (14/14); tests engine 24, gguf 7, model 1, serve 4, tokenizer 1. Remaining read: attention ~1.03 s + per-token routed FFN ~1.05 s → grouped-by-expert MoE next.

**Round 70 (Muse-Glimmer-1.5-30B text decoder CPU backend; see M6_RESULTS 2.74).** Added `muse-glimmer` support: `MuseConfig` (SWA 2048 3:1 / NoPE, post-norm eps 1e-8, logit_scale 0.196116138, tanh softcap 20), `llama4` pre-tokenizer + GPT-2 `add_bos_token`/`eot_token_id` (200000/200008) + chat tag handling, and `MuseCpu` (`crates/inferdna2-engine/src/muse_cpu.rs`) with Q8_K + IQ3_XXS/Q4_K/Q5_K AVX2 kernels, qk-norm, NORM RoPE on SWA layers, causal GQA SWA attention, sigmoid output gate, SwiGLU, post norms, logit scale/softcap, f32 KV cache. Batched layer-major prompt prefill (chunk 16) with a 4-token IQ3_XXS kernel sharing grid/sign decode; token-by-token decode. Windows 11 EcoQoS is disabled for the process (`SetProcessInformation(ProcessPowerThrottling, StateMask=0)`, `INF_MUSE_ECOQOS=1` restores default); without it windowless throughput collapsed from ~8 to ~2 cores after ~3 s. Wired through `Runner::MuseCpu`, Session (`is_muse`, kv F16 reporting, `--spec` rejected, stop on eos 200001/eot 200008 but not `<|eom|>` 200007), CLI run/chat/bench/serve and `flow` (Muse cards + missing vision/DFlash2). Same-window greedy vs llama b13413 CPU `-ngl 0 -t 8`: short 6-token prompt 1696 ms (3.5 t/s) vs 1838 ms; 8-gen ids exact `[13796,26,589,7963,323,26049,373,30827]` (~445 vs 391.5 ms/decode forward); p2 55-token prompt 9089 ms (165 ms/tok) vs 2872 ms (52.2 ms/tok; llama tiled GEMM 3.16x faster), 16-gen ids exact (~484 vs 397.9 ms/forward). Chat default 142-token template prompt 22.7 s + coherent reasoning; serve `/v1/completions` HTTP 200 same text; bench gen 2.57 t/s. Workspace tests pass (engine 28 = 24+4 Muse unit tests, gguf 7, model 1, serve 4, tokenizer 1); `flow` exit 0. Not implemented: mmproj vision tower, DFlash2/MTP draft (`--spec` rejected), prefix snapshots (re-prefill), Vulkan Muse path; prompt compute remains 3.2x behind llama tiled GEMM. Round 69 qwen35moe grouped-MoE stays opt-in/unverified (`tools/ref/round69_wip_handoff.md`).

**Round 71 (Muse shared-decode prefill + KV snapshots/prefix reuse; see M6_RESULTS 2.75).** Replaced the 4-token prefill kernel with `iq3xxs_dot_q8k_many_avx2`: per 256-weight block the grid/sign/scale decode is done once into stack vectors and reused for up to 16 tokens; per-token q8 sign/maddubs/madd feeds a vector accumulator (`INF_MUSE_M4=1` restores the 4-token kernel). Interleaved A/B on p2 55-token prompt: median **7.82 s** (7.08-7.82, 7.0-7.8 t/s) vs M4 **10.00 s** (1.28x / -22%); short 6-token prompt **1.38 s** (4.3 t/s); greedy ids exact (short 8-gen, p2 16-gen). Added `MuseCpu::snapshot_state/restore_state` (header `MUSE` + pos + max_ctx + used f32 K+V prefix; 106,496 B/token; 15.1 MiB at 142 tok, ~416 MiB at 4096), `prefill_with_snapshots` (batched segments between snapshot points), and Runner/Session wiring (`supports_state_snapshot`, snapshot/restore/prefill arms; Session snapshot path enabled when the runner supports it; `assistant_header_ends` takes arch and matches `<|start|>assistant` for Muse). Serve validation: identical prompt 6 cached/0 ms prompt (first 1584 ms), extended 13-token prompt 9 cached/4 new 873 ms; chat 3 turns: 142 new 20.5 s prompt, turn2 142 cached/21 new 3.7 s, turn3 163 cached/24 new 3.6 s; snapshot save 1.5-3.8 ms/restore 1.4-1.6 ms. No new unit tests; workspace passes (engine 28, gguf 7, model 1, serve 4, tokenizer 1). Flow: all 10 text-decoder steps fast; remaining gaps `multimodal.vision` (mmproj CLIP 1.9B 810 tensors 3.67 GiB, image 896/patch14, projector muse-glimmer-1.5 -> 6656) and `schedule.spec` DFlash2 (requires DFlash2 draft GGUF with dflash conv/selector metadata; local dflash files are Nemotron/Qwen3.5-4B, not Muse). Prompt remains 2.5-2.7x slower than llama CPU tiled GEMM (7.1-7.8 vs 2.87 s); next lever tiled GEMM. No Vulkan Muse path.

**Rounds 72-73 (prompt-kernel experiment, vision/DFlash2 probes, Muse prompt-lookup speculation; M6 2.76-2.77).** Round 72: microbench (19968x6656 IQ3_XXS x 16 tokens, 16 threads) gives many ~0.69-0.76 ms/token (349-387 GFLOPS) vs M4 ~0.97-1.24; a tiled-style signed-weight/biased-q8 row kernel reached only ~0.96-1.21 ms/token and drifted full-model logits 0.05-0.1 -> rejected/removed (many stays default; `INF_MUSE_M4=1` A/B). Vision probe (`tools/ref/round72_vision_probe.md`): b13413 cannot load Muse 1.5 mmproj (`unknown projector type muse-glimmer-1.5`); b13565 CPU works (896x896 -> ViT 47-63 s -> 1024 embeddings -> 6656; correct colour answer; architecture/preprocessing/plan detailed). DFlash2 probe (`tools/ref/round72_spec_probe.md`): local DFlash files are DFlash1 for other targets; Muse DFlash2 drafter published online (unsloth `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` 2.96 GB / Q4_K_M 1.88 GB; target_layer_ids [1,13,25,37,49], block 16, mask 201818, selector rank 256/top-k 16, conv 2/16) but needs a new draft runtime; not downloaded/implemented. Round 73: Muse prompt-lookup speculation. `MuseCpu::verify_drafts` batches drafts as one causal/SWA chunk with Q5_K logits at every position; `Runner::MuseCpu` arm; Session allows Muse `--spec prompt`/`auto` (greedy), rejects draft/MTP/`auto --draft`, clamps k to ctx room, and fixes end-snapshot logits after partial verify/stop (local rolled-back logits); `schedule.spec_prompt` Fast flow step (11 fast + vision/dflash2 gaps); help updated. p2 16-gen (loaded window): baseline 9.18-9.69 s -> k4 5.02-5.27 s (1.8-1.9x) / k8 4.01-4.18 s (2.3-2.6x), accepted 14/14 and 15/15; 24-gen 13.55 -> 7.06/5.93 s; ids exact for max-new 1..24, stop-id 92637 (partial keep 3<k), short no-match (0 drafts), non-greedy fallback; serve repeated p2 13.9 s -> 4.0 s (55 cached/0 ms prompt, gen 4.0 s vs baseline 8.8 s). Tests pass: engine 28 (+1 ignored microbench), gguf 7, model 1, serve 4, tokenizer 1. Remaining: batched Q5_K head (~0.3-0.5 s/verify), real tiled prompt GEMM, vision implementation, DFlash2 asset+runtime, Vulkan Muse path.

**Round 74 (batched Q5_K LM head for Muse verify; M6 2.78).** `q5k_dot_q8k_many_avx2` (m multiple of 4, <=16) decodes each 176-byte Q5_K block (d/dmin/scales/qh/qs) once per row and processes groups of 4 tokens with named int accumulators (min/bsums term per token); `gemm_q5k_batch` splits the 202048 head rows across MusePool and pads to a multiple of 4; `forward_chunk_opts(all_logits)` for m>=2 does RMSNorm+Q8_K per position, one batched head pass, applies logit_scale/tanh softcap; m==1 keeps `head_from_x`. Unit test `q5k_many_matches_single` (4/8 tokens vs per-row single) passes. Loaded-window p2 16-gen: baseline 9.99-10.02 s; k4 4.84-4.92 s (14/14); k8 3.73-3.80 s (15/15, 2.63-2.69x); verify(k8) 1.72 -> 1.54 s; k8 gen ~4.0 -> 3.8 s; ids exact incl. `--spec-k 1/2/3` (single/pad-to-4 paths). Serve p2 completion first 14.48 s (prompt 10.82 + gen 3.58), repeat 3.71 s (55 cached/0 ms prompt, gen 3.65 s), same text. Tests: workspace pass, engine 29 + 1 ignored microbench, gguf 7, model 1, serve 4, tokenizer 1. Remaining: real tiled prompt GEMM (prompt still 2.5-2.7x behind llama), vision, DFlash2 asset+runtime, Vulkan Muse path.

**Round 75 (Muse vision CPU tower + DFlash2 asset; M6 2.79).** Added `muse_vision.rs` (deps `matrixmultiply 0.3`, `png 0.18`, `jpeg-decoder 0.3`): PNG/JPEG RGB decode; smart_resize (28px merged cells, max_tokens 1024, llama larger-token tie); Lanczos3 antialias stretch resize; mean/std 0.5 normalize; patch conv w0+w1 folded from `v.patch_embd.weight(.1)`; border-clamp 32x32 pos table (`h*32+w`); LN pre; 32x32-patch window order; 50 ViT layers (QKV+biases, 2D NORM RoPE dims 0..47 w+1 / 48..95 h+1, non-causal window/full attention 37/13, O+bias residual, GELU-erf FFN 8960); unpermute/LN post; 2x2 pixel shuffle `out[4c+s]`; adapter mm0/1/2 -> raw 6656; f32 `matrixmultiply::sgemm` across MusePool; `MuseCpu` absolute `image_ranges` + `Runner::set_image_embeddings`; weightless RMSNorm applied once in text embed path; CLI run/chat `--mmproj/--image/--image-max-tokens`; `<|patch|>`->`<|image_start|>+N<|patch|>+<|image_end|>`; ChatMessage.images content parts (+ `.get('type','')`/`.get('text','')` rewrite). Validation vs b13565 encode dumps (corner samples): after_posemb/pre_ln <=5e-5, encoder_out <=4.9e-4, projected <=0.011 (sum 25422.15 vs 25426.59); 896x896 -> 1024x6656 in 37-48 s (llama 45.5-45.6 s); 16-gen text on `r72_vision_test.png` exactly matches b13565 reference; prompt 1182 vs 1193 tokens (no Current date line). HF zero-pad pos and smart_resize tie differ from llama; serve image_url/multi-image + non-square/Lanczos exactness open. DFlash2: Muse Q4_K_M draft downloaded (1.755 GiB, sha256 verified; 81 tensors, 5 layers, block 16, selector 256/16, target_layers [2,14,26,38,50]) + `r75_dflash_asset.md`; runtime open. Tests: engine 32 passed + 2 ignored, gguf 7, model 1, serve 4, tokenizer 1. Flow: 11 fast + vision partial + dflash2 missing.

**Round 76 (Muse vision serve + non-square + date; M6 2.80).** Tokenizer `strftime_now` (Windows GetLocalTime local `%Y-%m-%d`, Unix UTC fallback; `%H %M %S %y %%`): Muse template renders `Current date: YYYY-MM-DD`; text chat 142 -> 153 tokens, 896x448 prompt 681 = 169 base + 512 image. Engine `decode_image_bytes` + `expand_image_placeholders` shared with CLI; tests for expansion/errors and llama smart_resize table. Serve: `--mmproj`/`--image-max-tokens`, one shared `Arc<MuseVision>`, OpenAI content parts (`text`/`input_text`, `image_url` data: base64 / file:// / local path; HTTP fetch 400), URL-hash image cache (8 entries; multi-turn via full history), worker `image_ranges`, `--mmproj` required for image input. Validated 896x448: 512 emb in 22.9 s (b13565 21.9 s), 8-gen output exact vs b13565 (` to=self<|message|>We need to answer:`); 64x64 serve first 41.0 s (vision 4.0, prompt 170, 8 gen), repeat 4.8 s (image cache + 170 cached KV), follow-up 11.4 s (197 prompt, 170 cached); HTTP URL/no-mmproj 400. Correction: non-square n_out = (W/28)*(H/28) = 512 (reference `nout` column off 4x). Tests engine 33 + 2 ignored, gguf 7, model 1, serve 6, tokenizer 2; flow 12 fast + dflash2 missing. Vision complete for llama parity; only DFlash2 runtime, tiled prompt GEMM, Vulkan remain.
**Round 77 (Muse DFlash2 runtime + `--spec draft`; M6 2.81).** `muse_dflash.rs` (new): loader/validation for arch `dflash` (5 layers hidden 6656/FFN 19968, 32 Q/8 KV x128, block 16, conv 2/group 16, selector rank 256/top-16, SWA 2048, rope base 500000, eps 1e-5, target_layers [2,14,26,38,50], non-causal, mask 201818); Q4_K/BF16 -> f32 weights (~11 GiB, load 2.6-3.0 s), `matrixmultiply::sgemm` split over output rows across MusePool; `encode_inject` (fc 33280->6656 -> enc RMSNorm -> per-layer wk/wv -> K per-head RMSNorm + NeoX RoPE -> 2048 ring); `draft_block` (raw target token_embd [anchor, MASK x n] -> 5 layers dynamic conv/QK norm/NeoX/non-causal SWA GQA/SwiGLU -> output_norm -> raw Q5_K head -> top-16 candidates -> selector lattice walk). `MuseCpu`: target tap capture at layers 2,14,26,38,50 (chunk + single), `take_taps`, `token_embd_rows_raw`, `raw_head_rows`, `verify_anchor_drafts`; Runner wrappers. Session: loads dflash as `MuseDraft`; `--spec draft|auto --draft <dflash> --spec-k 1..15`, greedy; anchor=argmax(logits), verify [anchor]+drafts <=16, accept prefix, emit anchor+drafts+next, rollback base+1+keep, inject taps, snapshots/prefix reuse disabled, non-greedy fallback. Validation: p2 16-gen ids exact, 14/14 accepted, gen 9.51->3.34 s (2.85x); p2 n20 exact 12.12->5.85 s (2.07x); n8 2.30 s; stop-id 92637/ctx61/image64/non-greedy/auto exact; short exact but slower (2/9 accepted; b13565 DFlash also slower); b13565 reference p2 2056 vs 6503 ms. Tests engine 37 + 3 ignored, gguf 7, model 1, serve 6, tokenizer 2. Flow 13 fast, gaps none. Next: tiled prompt GEMM, Vulkan Muse, DFlash polish (compressed draft weights, adaptive k, Q5_K f32 raw head, snapshots/serve spec), robustness tests.
**Round 78 (Muse tiled IQ3_XXS×Q8_K prompt GEMM + parallel elementwise + post-hoc snapshots; M6 2.82).** `muse_cpu.rs`: `iq3xxs_unpack_block_tile` (AVX2 grid/sign -> signed weight bytes [-62,62], scales 2*ls+1, corr=128*Σ scale*Σw), `gemm_iq3xxs_tiled_avx2` (row tile R=16, 8-token YMM accumulators, prebiased q1b=q8^0x80, block-major sd, row split across pool; `INF_MUSE_TILED=0` old many), dispatch nt>=4; arbitrary-nt fallback/Q5K batch fixes; `par_ranges` parallel RMSNorm/attention+gate/SiLU; `prefill_batch` default 64 clamp 1..128; `prefill_with_snapshots` post-hoc `snapshot_state_at(pos)`; `MusePool` catch_unwind/re-raise + test. Microbench m55 t16: 801-856 vs 517-471 GFLOPS. p2 prompt 4.73-5.18 s loaded vs b13565 llama 4.06-4.20 s (1.20x; was 10-11.5 s loaded); short prompt 1.27 s; DFlash p2 n16 gen 2.41 s (wall 11.5 vs base 12.4); prompt-lookup k8 gen 2.43 s. Tests engine 39 (+4 ignored incl. snapshot smoke), gguf 7, model 1, serve 6, tokenizer 2. Parity: text 4/5 vs b13565 (short anomaly), tiled matches llama on primes while many not; tiled-vs-many logits drift <=0.53 (deterministic; image64 token4 2991->51212 near-tie). Next: ffn/wq+gate fusion, parallel Q8_K quantize, Q4_K tiled K/V, quiet-window measure; robustness/serve tests; Vulkan Muse; DFlash polish.
**Round 79 (Muse prompt parity + serve reuse regression; M6 2.83).** `muse_cpu.rs`: `quantize_q8k_into` + `quantize_q8k_rows` parallel per-token Q8_K quantization (xq_norm/xq_attn/xq_ffn/xq_act) + fast test `quantize_q8k_rows_matches_single`; hadd-tree epilogue in `iq3xxs_tiled_add_block` for 8-token groups. Microbench m55 t16: 897.7 GFLOPS (19968x6656) / 920.1 (6656x19968) vs 517/471 many. p2 55-token prompt 3.91-4.12 s vs same-window b13565 llama 4.06-4.07 s = ~1.00x (round 78 1.20x); profile ffn 2.88-3.03, qkv .66, wo .33-.35, attn .04 s. p2 base 16-gen wall 11.7 s (prompt 4.15, gen 6.39, ids exact); DFlash k14 wall 10.8 s (prompt 4.33, gen 2.49, 14/14); prompt-lookup k8 gen 2.40 s (15/15); short 1.27 s. Serve snapshot/prefix-reuse regression: `/v1/completions` same prompt 4.13 -> 2.95 s (cached 6); `/v1/chat/completions` Hello 153-tok 13.47 -> 3.09 s (cached 153) -> follow-up 178/153 cached 5.07 s; identical outputs. Tests engine 40 (+4 ignored), gguf 7, model 1, serve 6, tokenizer 2; flow 13 fast 0 gaps. Tiled-vs-many logit drift <=0.53 documented; `INF_MUSE_TILED=0` fallback; residual optional: prompt fusion/Q4_K tiling, DFlash polish, Vulkan Muse. Stated Muse objective met.
**Round 80 (quiet parity + Q4_K×Q8_K probe + serve spec/image + long-ring smoke; M6 2.84).** Morning after 7.5 h idle: first p2 prompt cold 24.6 s (weights re-read), warm 6-run median **4108.9 ms** vs same-window b13565 llama 4-run median **4087.0 ms** = **1.005x** (quiet-window parity confirmed). `INF_MUSE_PROF2` fine timers: qproj 555-667, wgemm 309-350, fgu 2003-2431, fdown 923-1187, silu 23-31, quant 10-38, norms 4-6 ms. Q4_K×Q8_K AVX2 K/V kernel (`q4k_dot_q8k_avx2`, `gemm_q4k_q8k_batch`, test) opt-in only (`INF_MUSE_Q4K_Q8K=1`): saves ~50-80 ms but flips `primes` to old-many ids; default f32 K/V retains 4/5 parity. Serve `--spec` verified (DFlash p2 6.43/6.08 s reuse disabled, short 5.39 s; prompt-lookup p2 6.73/**2.40 s** cached 55); help updated. Serve image multi-turn: 64x64 26.72 -> **3.08 s** (cached 170) -> **5.16 s** (197/170), outputs match round 76; plain text 2.56 s. Ignored `dflash_long_ring_smoke` base=2049 (>2048 SWA ring wrap): encode 6.36 s, draft 0.86 s, deterministic. Tests engine **41 + 5 ignored**, gguf 7, model 1, serve 6, tokenizer 2; flow 13 fast 0 gaps. Residual optional: fusion polish, DFlash reuse/adaptive-k/compressed weights, pool Err, semantic long-context, Vulkan Muse.
**Round 81 (Muse 1.19× faster prompt; qwen35moe grouped MoE fixed/default; Qwen4 scout; Reddit; GitHub; M6 2.85).** Muse block-major pre-biased Q8_K layout (`q1b[b][t][256]`, bit-identical, `INF_MUSE_TILE_R` default 16): p2 55-token prompt **3.38-3.43 s** vs same-window b13565 llama 4.09 s = **1.19× faster** (short 1.18 vs 1.69 = 1.44×); DFlash k14 prompt 3.68 + gen 2.03 s (14/14), prompt-lookup gen 2.35 s (15/15); ids exact, parity 4/5. qwen35moe `moe_group_down_iq` IQ3_XXS decode layout fixed; grouped routed prefill default on (`INF_Q35MOE_GROUP=0` opt-out): p2 prompt 1.92-1.97 s vs llama b13413 2.07 s (1.05× faster), gen 0.66 vs 2.63 s (4.0×), total 1.79×; short/p2/MTP k4 ids exact. Qwen3-30B-A3B IQ3_XXS remains 5.6× prompt / 5.2× decode vs llama. Qwen4-35B-A3B still has no forward engine (llama b13413 local 0.45 tok/s; plan `docs/QWEN4_BRINGUP_PLAN.md`); "Qwen4 faster than llama" not yet met. r/LocalLLaMA read via Wayback snapshots (`tools/ref/r81_reddit_scout.md`): Qwen4 GSQ-RCO IQ3_XXS 99.6% / 14.03 GB GPU + 21.76 GB n-gram RAM, llama.cpp #33626, MTP 1.1-1.3×, open-source commitment; no Muse mentions. Repo pushed to `https://github.com/number782/inferdna2` (SHA-256 object format, 588 files 4.2 MB, generic author, no personal identifiers; models/logs/binaries ignored). Tests engine 41 + 5 ignored, gguf 7, model 1, serve 6, tokenizer 2; Muse flow 13 fast/gaps none.

**Round 82 (Qwen4 bring-up foundations; M6 2.86).** `Qwen4Config` parses `rope.dimension_count` 64, `rope.dimension_sections` [11,11,10,0], derives `kpool` 4; `mhc_head_mix` CPU ref added/tested; extra-IQ helpers (`iq_extra_ty_code`, `extra_iq_table_bytes`, `dispatch_gemv_extra`) for IQ2_XXS/IQ2_XS/IQ1_M; llama b13413 server oracle captured in `docs/QWEN4_ORACLE.md` (ids `[11751,13,561,6511,314,9338,369,524]`, load 49.3 s, prompt 1255 ms/tok, decode 140.6 ms/tok). Still no Qwen4 forward engine. Tests engine 43 + 5 ignored, model 1; workspace green.


**Round 83 (Qwen4 CPU forward + CLI; M6 2.87).** New `qwen4_cpu.rs` (`Qwen4Cpu`) implements the full token graph on CPU (dense f32 4,948 MiB; selected experts on-demand; PLE/mHC/GDN/QSA/MoE/head/lm_head); CLI `run` dispatches qwen4exp greedily. Oracle: prompt ids `[760,6511,314,9338,369]` -> 7/8 generated ids exact `[11751,13,561,6511,314,9338,369]`, 8th top-2 near-tie (`11751` vs llama `524`, logprobs within ~0.1-0.2 on steps 1-7); CPU 4.87 s/step vs llama 141 ms/tok (`-t 16`); working, not yet faster. Tests engine 43 + 6 ignored, model 1.


**Round 84 (Qwen4 CPU parallel; M6 2.88).** Row-parallel f32 matvecs (`INF_QWEN4_THREADS`), parallel mHC/head, 8-thread routed experts; bit-identical logits/ids. CLI oracle: prompt 16.45 s (was 28.0), gen 2.97 s/step (was 4.87), wall 43.5 s; stage profile attn 0.68, ffn+head 0.30, MoE 2.41 s (scalar dequant bound). Still ~8x/21x slower than llama `-t 16`; Vulkan Qwen4Engine next. Tests engine 43 + 6 ignored.


**Round 85 (Qwen4 GPU MoE+head offload; M6 2.89).** New `qwen4_gpu.rs` (`INF_QWEN4_GPU=1`): imported 11.28 GiB expert arena, 10.3 MiB scratch, resident Q6_K head + shared experts; routed/shared MoE + lm_head via `gemv_*`/`gemv_iq_extra`; GPU oracle ids unchanged (7/8 exact + 8th near-tie), logits within 5e-6; prompt 5.66 s, gen 0.93 s/step (was 16.45/2.97 CPU); profile attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s. Still ~2.9x/6.6x slower than llama; dense offload next. Tests engine 43 + 7 ignored (GPU oracle 24.1 s).


**Round 86 (Qwen4 faster than llama; M6 2.90).** Dense GPU (1,173 MiB), batched GEMVs (MoE 18 gate/up + 9 down per submit; GDN qkv+beta; QSA 5 projections), 32-slot VRAM expert cache (1,444 MiB), GPU default (`INF_QWEN4_GPU=0` CPU). Default CLI oracle ids unchanged; prompt 169-179 ms/tok vs llama `-t 16` 391.3 (2.2-2.3x), decode 123-125 ms/step vs 141.35 (1.13-1.15x), prompt+gen 1.83-1.89 s vs 2.95 s (1.56-1.61x); ready ~10.3 s. GPU oracle 14.2 s, CPU oracle 46.5 s, workspace green. Remaining: Runner/Session/serve/chat/bench wiring.


**Round 87 (Qwen4 Runner/Session/CLI; M6 2.91).** `Runner::Qwen4` + `Session::open_qwen4`; `run`/`bench`/`serve`/`chat` wired for qwen4exp; spec off only, full prompt replay (stateful GDN/QSA), Qwen4 chat falls back to built-in ChatML. Same-window vs llama b13413 `-t 16`: prompt 458.4 -> 143-172 ms/tok (2.65-3.2x), decode 160.6 -> 121-125 ms/step (1.30-1.33x), prompt+gen 3.42 -> 1.64-1.85 s (1.85-2.08x); oracle ids unchanged. Workspace green; CPU oracle 46.6 s, GPU oracle 14.1 s.


**Round 88 (Qwen4 GDN/mHC GPU pipelines + cache64; M6 2.92).** GDN layer one submit (VRAM state), mHC read one submit, PLE key/value parallel, cache 64 slots (2,887 MiB; 96 fails alloc). Oracle ids 8/8 match llama CPU-only (`-ngl 0`); llama Vulkan `-ngl 99` picks 524 at the near-tie; `--spec-type draft-mtp` wrong on this model. Timing: prompt 97-99 ms/tok, decode 98.8-100.1 ms/step, total 1.28-1.30 s. Best llama CPU-only: prompt 66-70 ms/tok, decode 104-109 ms/step, wall 1.13 s -> decode 1.04-1.07x faster, prompt 1.4x slower, total 1.13x slower. Baseline correction for rounds 86/87 (`-ngl 99`). Tests: workspace green, CPU oracle 46.2 s, GPU oracle 14.4 s.


**Round 89 (Qwen4 GPU router + GPU PLE + load pre-warm; M6 2.93).** Router F32 `gemv_f32` in ffn mHC submit; PLE one-submit GPU pipeline (key/value f32 GEMVs, `ple_conv_add` BF16 conv weights; state on device); `open_impl` pre-warms with `prefill([0])` + reset. GPU-vs-CPU PLE maxdiff 1e-6; ids 8/8 match llama CPU-only; logits 17.591293/16.203794/16.121710/15.904132/15.318511. Same-window llama CPU-only: `-t 8` prompt 68.49, decode 102.94 ms/tok, wall 1.103 s; `-t 16` 66.33 / 108.34, wall 1.134 s. Ours cold: prompt 94.6-95.1 ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm: 62.5-62.6, 55.4-55.5, 0.755-0.757 s. Cold prompt 1.38-1.43x slower; cold decode 1.55-1.64x / total 1.09-1.13x faster; warm 1.06-1.10x / 1.86-1.95x / 1.46-1.50x faster. Goal complete. Tests: engine 43+7 ignored, gguf 7, model 1, serve 6, tokenizer 2; GPU oracle 14.03 s, CPU oracle 45.62 s; serve multi-request verified.


**Round 90 (Qwen4 GPU-vs-GPU baseline + single-submit MoE/fused attention + lazy dequant; M6 2.94).** llama GPU `-ngl 99` and user-style `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"` equivalent: cold wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm wall 1.27 s (64.4-65.8 / 140.1-140.3), ids ending 524. Qwen4: MoE one submit (merged copies + gate/up + silu_mul + down; 72 KiB D2H); attn mHC+GDN/QSA one submit (`mhc_mix_dev`, dedicated GDN buffers; fixed O-slot bug); lazy host dequant (host dense 0 vs 4,948 MiB; load ~9.1 s); cache 80 no gain. Cold prompt 419-512 ms (83.9-102.4 ms/tok), decode 57.3-57.8 ms/step, total 0.88-0.98 s; warm prompt 270.6-273.7 ms (54.1-54.7 ms/tok), decode 47.9-48.5 ms/step, total 0.66-0.70 s; serve 0.936/0.675 s. Faster than llama GPU on all; vs best CPU-only cold prompt 1.22-1.49x slower, cold decode 1.78-1.89x / total 1.13-1.28x faster, warm 1.21-1.27x / 2.14-2.26x / 1.6-1.7x faster. Ids 8/8. Tests green; GPU oracle 11.99 s, CPU oracle 45.39 s. Added `docs/QWEN3.8_FLASH_NEXT.md`; Muse short smoke 1196.5/359.6 ms.


**Round 91 (Qwen4 device residual + GPU combine/norm cache + fused QSA wo/head; M6 2.95).** `mhc_res` device-local + staging; HC+head norms cached GPU; `mhc_combine` fused as leading step of next attn/ffn submit; QSA `wo` in combine+ffn submit (wo_in 4096); `finish_head` combine+head mHC+lm_head one submit; `INF_QWEN4_PROF`. Cold prompt 421-498 ms (84-100 ms/tok), decode 55.3-55.6 ms/step; bench run0 prompt 409.7; warm prompt 259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s), total ~0.629 s; serve 0.917/0.648 s. Profile: attn 26.7/moe 12.8/ffn 9.0/head 2.25/ple 1.1 ms. Tests green; GPU oracle 12.09 s; CPU oracle 45.48 s.


**Round 92 (Qwen4 all-device blocks + GPU MoE reduce + combined gate/up + fused GDN attn/FFN; M6 2.96).** Device blocks (gdn_blk/wo_out/moe_out), combine sets, ffn mixed device, router/MoE read it; silu_mul_multi + moe_reduce_mix (shared gates on GPU); expert gate|up one [2*ff] GEMV; gdn_mix_pipe fuses GDN attn+combine+FFN+router (30 fewer submits); PLE combines; finish_head from moe_out. Warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok), decode 41.7-42.0 ms/step (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms (77-93 ms/tok), decode 51.0-51.5 ms/step (one 61.9 outlier), total 0.79-0.88 s; serve 0.849/0.576 s. Profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 / moe 12.0 / head 2.2 / ple 1.0 ms. Tests green; GPU oracle 11.97 s; CPU oracle 45.38 s.


**Round 93 (Qwen4 GEMV small-in_dim lane utilization; f16 mHC reverted; M6 2.97).** Q8_0 nblocks<=8 -> 4 rows/wave (mHC up in 256); IQ/extra-IQ nblocks<=2 -> 2 rows/wave (MoE down in 512); grids in dispatch_gemv/dispatch_gemv_extra; block-dot helpers. Gain ~1 ms: warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok), decode 40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 457.3/398.7/380.5 ms, decode 51.4/50.5/55.0 ms/step, total 0.87/0.80/0.82 s; serve 0.847/0.561 s. Profile gdn_ffn 25.2 / qsa 3.5 / ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms. f16 mHC experiment regressed (246 ms/43.5 ms, logits drifted) -> reverted. Tests green; GPU oracle 11.91 s; CPU oracle 46.32 s.


**Round 94 (MTP/prompt-batching assessment; probes rejected; M6 2.98).** `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`: blk.40 is a complete MTP QSA+MoE layer (29 tensors, Q4_K attn/MoE/mHC + nextn eh_proj/enorm/hnorm/hc_head_*); draft step ~3.2-3.7 ms, sequential verify 40.8 ms/token -> needs batched k=3-4 verify + GDN/QSA state snapshot/rollback + 41st-layer engine (3-5 rounds, expected 1.2-1.35x greedy; tandem acceptance 2.78-2.81; llama MTP wrong on this IQ3_XXS). Prompt batching needs same batched forward. No decode-path code changes; engine == round 93. Rejected: BF16 PLE key/value (no gain, reverted); Q4_K r4 (41.2 vs 41.1 ms -> not a limiter). Baseline re-confirmed: warm prompt 228-231.5 ms, decode 40.6-41.0 ms/step; cold 380-457 ms / 50.5-55.0 ms/step; serve 0.847/0.561 s. Ids 8/8; tests green (round 93; binary rebuilt from HEAD-identical source).


**Round 95 (Muse-Glimmer layer offload; M6 2.99).** Added `muse_gpu.rs`: first `ngl` decoder layers' projections/FFN (IQ3_XXS/Q4_K) + optional 924 MiB Q5_K head on Vulkan; host attention/qk-norm/RoPE/f32 KV/snapshots; CPU batched prefill and spec verify unchanged. `--ngl` (default 31 auto, 0 = CPU-only; `INF_MUSE_GPU_HEAD=0` -> 36 layers when VRAM free); packed 185.8 MB/layer VRAM buffers; auto fallback (CPU head -> smaller splits); IQ3_XXS GPU tables in LDS (~50-59 -> ~107 GB/s). Muse decode 450-460 -> 247-259 ms/step (run, VRAM free); bench 278-281 vs 535-547 ms/tok; VRAM-busy (27 layers + CPU head) 326-334 ms/tok; llama b13171 -ngl 31 200-216 ms/step; prompt unchanged; greedy ids exact (short, 24-gen, p2 DFlash); prompt-lookup 15/15; DFlash p2 14/14 but verify CPU 2375 vs 2032 ms CPU-only; serve 3271/1994 ms; Qwen4 oracle re-verified; workspace green. `docs/MUSE_LAYER_OFFLOAD.md`, `tools/ref/round95_handoff.md`.


**Round 96 (Muse hybrid tuning; M6 2.100).** 2-row IQ3_XXS GEMV with LDS tables (FFN 0.72->0.48 ms, ~106 GB/s; down 0.86->0.51 ms; wq 0.31->0.14); greedy VRAM fit (one pass, no repeated uploads; session default back to 31 + GPU head when it fits; `--ngl 40` max layers ~37 + CPU head; 0 = CPU-only); AVX2/FMA attention (ctx ~220: CPU attention 57->37 ms, CPU decode 490->440, hybrid 38 layers 300->238; long prompt 14.2-16.6 -> 13.3 s; rmsnorm AVX2 tried/reverted); Q8_K-dequantized GPU activations (`INF_MUSE_Q8K=0` A/B) keep default-split ids exact. Bench (7.3 GiB free): CPU 414-424 vs default 234-237 ms/tok (1.78x), `--ngl 40` 230-239 (1.80x); under ~4 GiB free 19 layers + CPU head 362-405 vs 489-519 (1.32x); long ctx ~220 tokens CPU 438-455 vs hybrid 250-270 ms/step; default 31 ids exact short 16-gen/p2/24-gen, DFlash 14/14, prompt-lookup 15/15, serve Italy/Rome; `--ngl 40` flips near-ties (France vs Italy at token 6; 24-gen token 18); strict parity = `--ngl 0`. Qwen4 re-verified on moved path (`S:\qwen4\qwen4-35b-iq3\`): ids/logits unchanged; workspace green (engine 44 + 8 ignored). `tools/ref/round96_handoff.md`.


**Round 97 (Muse GPU attention + VRAM KV; M6 2.101).** `muse_qkprep.comp` (per q/kv head: RMSNorm + NORM-RoPE on SWA + K/V write to VRAM `[cache_len][n_kv][hd]` with SWA ring `pos % cache_len`, full `pos`; host kout/vout staging) and `muse_attn.comp` (per q head: GQA mapping, online softmax, causal/SWA range, sigmoid gate); `FwdKernels` gains both; `MuseGpu` per-layer VRAM KV (4 MB/SWA at ctx 4096, 8 MB/full), q/k-norm weights, `qkv_attn_wo` one submit (qkv -> qkprep -> attn -> wo; device q/k/v/gate/attn; host proj/kout/vout), host KV written every token, `upload_kv` resync (prefill/threshold/verify/snapshot), `qkv_host`/`wo_host` short path; dual path `INF_MUSE_GPU_ATTN_MIN` default 64 (`INF_MUSE_GPU_ATTN=0` disables); head-first greedy fit for requested `ngl <= 32` (default 31 + GPU head), `--ngl 40` = 36 + CPU head at ctx 4096. Long ctx ~970 tokens: hybrid 237.3 vs CPU 328.4 ms/step (1.38x), ids match; ~220 tokens hybrid 234-260 ms/step; bench short ctx 233-250 vs 417-458 ms/tok (~1.8x); short 16/24-gen/p2 exact, DFlash 14/14 (2403 ms), prompt-lookup 14/14 (3183 ms), serve Italy/Rome; `--ngl 0` strict parity. Qwen4 re-verified; workspace green (engine 44 + 8 ignored). `tools/ref/round97_handoff.md`.


**Round 98 (Muse batched KV sync + parallel host path + metric fix; M6 2.102).** `MuseGpu::upload_kv_all` (one HOST_CACHED staging buffer + one transfer submit, batched `cmd_copy_buffer`, SWA ring slot ranges, full prefix; replaces per-layer `upload_kv`), `sync_gpu_kv` single call; `attention_heads`/`attention_par` head split over pool with `scores_par` scratch (`INF_MUSE_ATTN_PAR=0`; bit-identical, new test), parallel CPU-layer SiLU (`INF_MUSE_SILU_PAR=0`), `decode_steps` metric = N-1 non-spec for run/bench/JSON (round-97 restated: short16 272-280, 24-gen 265, p2 268, DFlash 2563, long 316.4 vs CPU 437.9, ratios unchanged). Quiet-window: short16 238.5 vs CPU 409.1 (1.71x), 24-gen 241.0, p2 238.8; bench 239-242 vs CPU 411.5 (1.72x); 220 tokens 227-250 vs CPU 412-414 (1.72x); 970 tokens prompt 55.02 vs 55.33 s, steps 256-280 vs CPU 423-428 (1.60x), ids match; DFlash 2009 ms ≈ CPU-only 2017; lookup 14/14. Rejected: GPU unpack/sign-table (0.565 vs 0.476 ms), db hoist (0.497), CPU gather (18-23 vs 22-27 GB/s), pair (3.77 vs 3.77 ms). GPU read ceiling ~105-112 GB/s (llm.asm desktop 6600 197-218); research reports `r99_research_llm_asm.md`, `r99_research_aidevgen.md`, `r99_research_prior_art.md`. Qwen4 re-verified; workspace green (engine 45 + 9 ignored). `tools/ref/round98_handoff.md`.


**Round 99 (Muse SWA ring wrap + incremental KV sync; M6 2.103).** ~2160-token p2 x40 prompt at ctx 4096 (ring `cache_len` 2048 wrap): hybrid prompt 136.4 s (15.8 tok/s), steps 332.8/277.7/283.1 ms (first includes full sync ~53 ms) vs CPU-only prompt 155.1 s, steps 464.2/457.5/461.9 = 1.62x steady, ids `[200007,200022,140680,328]` match; ring slots 114..2161 exercised. `upload_kv_all(kc, vc, from, pos)`: SWA start `max(from, pos+1-cache_len)`, staging token order, runs split at ring wrap (<=2), full `[from,pos)`, no-op when `from>=pos`; `sync_gpu_kv` passes `gpu_kv_pos` when valid `<= pos` (spec verify only accepted rows), else 0. Ring prompt-lookup (k4, 12 gen): prompt 135.9 s, decode 4512.9 ms (376.1/token), 5 drafted/1 accepted, greedy ids exact; first decode step 327.9 ms (full 2161-token sync), later 271.8-289.5 ms (delta). 2k+ costs +12 ms GPU attention (qkv 60.6 vs 48.5), +15 ms CPU-layer host attention (34.5 vs 19.8). Swap-ready: RX 6600 XT auto-selected, dynamic VRAM fit, no 6600M constants; XT ~2x GPU read expected automatically. `r99_research_ds4.md` added. Tests green (engine 45 + 9 ignored). `tools/ref/round99_handoff.md`.


**Round 100 (research-derived IQ3_XXS SoA + 256-thread WG; M6 2.104).** `llm.asm`-informed zero-size SoA repack at Muse layer load (`[d: 2*nb][qs: 64*nb][gas: 32*nb]`, same 98 B/block, even nb 26/78/16 4-aligned) + `gemv_iq3_soa.comp` 256-thread WG (8 waves, 2 rows/wave sharing x, 16 rows/WG, LDS tables once/WG, 2 u32 q3 + 1 u32 aux loads per 32 weights, local p0/p1 -> bit-identical; ignored test `muse_iq3_soa_matches_generic`, 0 diff on 6656/19968/4096/1024); generic `gemv_iq.comp` also 256-WG (`dispatch_gemv` grids updated; Qwen4 re-verified exact). Bench N=200 same window: gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s), down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s), wq 0.161 -> 0.146 ms; m0 copy ceiling 125.77 GB/s -> IQ3_XXS read at ceiling. Default 31+GPU head: short16 225.7 ms/step (CPU 410.6 -> 1.82x, ids exact), 24-gen 222.8, p2 231.2; 220 tokens prompt 12.04 s, steps 224.8/231.4/236.6; lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms; short ffn 155-180 (was 170-193). Qwen4: ids/logits exact, 57.1 ms/step vs 60.0. Tests: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. Remaining from research: Q5_K head 4-row/factored, Q4_K 256-WG/factored, split-head `muse_attn`, fused gate+up+SwiGLU, GPU prefill/verify, CPU spin pool, Qwen4 DLD/FR-Spec/MTP. `tools/ref/round100_handoff.md`.


**Round 101 (Q4_K 256-WG + Qwen4 GDN transpose + adaptive cache; M6 2.105).** Q4_K r4 256-thread WG (8 waves x 4 rows = 32 rows/WG, bit-identical): bench 0.678 -> 0.619 ms/gemv, 110.3 -> 121.1 GB/s (+9.8%); wk 0.127 -> 0.094 ms. Q5_K 2/4-row negative (ffn 0.887 -> 1.003/1.280 ms, head 8.45 -> 9.02/12.58 ms; reverted; 1-row 102.5-103.5 ffn / 109.5-111.1 head GB/s). Bench additions: Q8_0 12288x2048 132.5 GB/s; Q6_K 2048x4096 64.7; IQ4_XS 12288x2048 68.9; BF16 2048x2048 30.9. Muse r98b_verify all: short16 221.3 ms/step (CPU 410.3 -> 1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms; ids exact. Qwen4: GDN state transposed coalesced `[layer][hv][i][j]` in q35_delta/q35_delta_ck/q35_delta_restore (bit-identical; qwen4exp test compares transposed) -> GDN 25.0 -> ~13.0 ms, decode 57.1 -> 45.6 ms (8 gen; 48-gen 42.5 ms), prompt 225 -> 169 ms; ids/logits exact. Adaptive expert cache: slots from VK_EXT_memory_budget (free - 512 MiB), cap <4 GiB u32 offset -> 90 slots/8 GiB, INF_QWEN4_CACHE_SLOTS override, upload_bytes_at table-only; 90 vs 64 neutral over 48 gen (42.5 vs 42.6 ms) -> MoE ~20 ms = ~570 small GEMV launches/token -> batched expert GEMV next. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round101_handoff.md`.


**Round 102 (Qwen4 MoE batched expert GEMV + DMA findings; M6 2.106).** `gemv_iq_batch.comp` / `gemv_iq_extra_batch.comp` (grid z = expert; w0..w7 byte offsets, x_base/x_stride vec4 units, o_base/o_stride float units; 68/64 B push; same row math -> bit-identical) + `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch`; Qwen4 prebuilds 4 batch sets and runs 8 routed gate/up in one launch and 8 routed down in one launch (19 -> 7 GEMV launches/layer; shared Q8_0 unchanged; fallback `INF_QWEN4_NO_MOE_BATCH=1`; trace adds gate_disp/down_disp/miss). Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295/16.203796/16.121712 exact; 24-gen ids identical batch/no-batch; 48-gen A/B 42.2/42.0 vs 42.4/42.6 ms (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4. Why: slot sweep 16-gen 90/24/8/1 = 44.9/52.4/71.0/93.6 ms -> expert DMA ~6.5 GB/s PCIe; steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots; MoE non-DMA ~14 ms = small-kernel GPU + per-layer sync (launches ~1-2 us). Bench adds gate/up 1024x2048 0.067-0.071 ms, down 2048x512 0.058 ms, Q8_0 512x2048 0.065 ms. Next: split cache >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, opt-in DLD. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round102_handoff.md`.


**Round 103 (Qwen4 GPU submit polling + opt-in DLD; M6 2.107).** `PollSync` (engine lib): barrier (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`) + 1-thread `WRITE_VALUE` marker kernel writing monotonic seq into 16 B device-coherent host-visible memory; submit; `submit_poll_wait` (~26 us vs ~54 us fence) then `wait_fence` for API safety; fallback fence if unsupported/`INF_GPU_POLL=0`; one timeout disables. All 11 Qwen4 compute submits use it: 48-gen interleaved poll **38.6/39.0/38.9/39.6** vs fence 42.0/41.6/42.4/43.2 ms/step (~3.5 ms/token, ~8%); prompt 157.5 vs ~169-174 ms; ids `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295/16.203796/16.121712 exact. Muse poll neutral (short16 232.4/251.9 vs 229.3/243.4 under load) and reverted. `INF_QWEN4_DLD=k` (1..7, default off): top-k of 8 renormalized, GPU reduce push `n_used=ids.len()`; DLD6 37.2/37.2 vs off 41.2/42.5 ms (~4-5 ms) but greedy diverges at token 5 and loops; DLD7 diverges at token 7 -> lossy experimental only. `INF_QWEN4_MOE_NODMA=1` (timing only) 36.7 vs 42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench` burst (`INF_MUSE_GPU_BENCH_BURST=N`): Q8_0 12288x2048 0.133 ms/201 GB/s, IQ3_XXS ffn 0.385/132, Q4_K ffn 0.495/151; expert gate/up 0.008-0.013 ms, down 0.008-0.009, Q8_0 shared 0.009-0.010. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round103_handoff.md`.


**Round 104 (Qwen4 fused GDN delta+gnorm + fused gate+up+SwiGLU; M6 2.108).** New `shaders/q4_delta_gnorm.comp` (7 bindings, 36 B push; both GDN pipes; `INF_QWEN4_GDN_OLD=1` fallback), `shaders/gemv_iq_gateup.comp` (generated by `tools/ref/gen_gateup.py`; grid x=ceil(ff/8), z=expert; 64 B push; routed IQ) and `shaders/gemv_q8_gateup.comp` (shared Q8_0; 16 B push). Sets `moe_gateup_iq_set`/`shexp_gateup_set`; fused path for 30/40 layers (IQ3_S 18, IQ2_S 9, IQ3_XXS 3), extra-IQ 10 layers old batch+shared+silu; fused loops 5 kernels/2 barriers vs 7/3; `INF_QWEN4_NO_GATEUP_FUSE=1` fallback. Both bit-identical: ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712; 24-gen ids identical. 48-gen A/B: gate/up 38.3/38.2/38.1 vs 38.3/38.3/38.4; GDN 38.7/38.3 vs 38.8/38.8; combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 ms (~0.1-0.3 ms). Negatives: LFU cache misses identical to LRU (reverted); decay-write recompute 1-2 ulp (rejected). `INF_QWEN4_MOE_NODMA` -> expert DMA ~6.0 ms/token; non-DMA MoE small-kernel row work (~50-70 GB/s); GDN near DRAM floor. Burst bench adds Qwen4 shapes. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round104_handoff.md`.


**Round 105 (8-row routed-down batch + fixed shared Q8 fusion + deferred MoE; M6 2.109).** New `shaders/gemv_iq_down8.comp` (gen_down8.py; 8 rows/wave = two 16-lane halves x 4 rows, x slice reused, 17 u32 push, grid ceil(out/64) x n_exp, 16-lane in-order reduction -> bit-identical; 0.0519-0.0547 -> 0.0348-0.0361 ms/layer; ~0.8-1.0 ms/token on 48-gen; `INF_QWEN4_NO_DOWN8=1` fallback; extra-IQ down unchanged). `gemv_q8_gateup` low-register rewrite (0.0361 -> 0.0175-0.0184 ms/layer). Deferred MoE submit: `Qwen4Gpu` second cmd buffer `moe_cmd`/`moe_fence`/`moe_pending`; `moe()` records into moe_cmd and `submit_async`s by default (off under trace or `INF_QWEN4_MOE_DEFER=0`); next pipe's marker/fence wait orders it on the compute queue; next `moe()` waits/resets fence; non-defer uses `poll.finish(moe_cmd, moe_fence)`; `moe_gate_dispatch` takes cmd (fixes shared/extra fallback). 48-gen A/B: defer 35.1/36.5/37.3 vs sync 37.7/37.8/38.7 ms (~1.3-1.6 ms/token); prompt 144.7 vs 157.5 ms. Exact: logits 17.591295/16.203796/16.121712, ids [11751,13,561,6511,314,9338,369,11751], 24-gen ids identical, `INF_GPU_POLL=0` exact. mHC fusion (`mhc_down_lo`, `mhc_up_mixed`) tried and reverted: 0.0164 vs 0.0160 and 0.0164 vs 0.0151 ms/stage. New ignored microbench `qwen4_moe_kernels_bench` (burst): old routed gate/up+silu 0.0884-0.0904 vs fused 0.061-0.064; old shared 0.0143-0.0157 vs fused 0.0175-0.0184; shared down 0.0094-0.0111. Tests: engine 45 + 11 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round105_handoff.md`.


**Round 106 (GPU-decided MoE + deferred GDN/QSA-ffn; M6 2.110).** Router top-8/softmax/expert-cache LRU/cache fill move to the GPU: `moe_select` (256-thread shared-mem top-8, lane-0 softmax/DLD/CPU-LRU-equivalent cache, 64-word meta/layer), `moe_cache_copy` (arena->cache uvec4; 7.0-7.25 GB/s = PCIe ceiling; arena imported STORAGE_BUFFER|TRANSFER_SRC), `gemv_iq_gateup_dev`/`gemv_iq_down8_dev`/`gemv_iq_extra_batch_dev` (gen_dev_moe.py; meta offsets/n_used; grid z=8), `moe_reduce_mix_dev`. `Qwen4Gpu`: `router_dev`/`mhc_router_logits_set`, `moe_meta`, device cache state, 8-slot async ring, `record_moe_gpu`, `gdn_layer_gpu` (whole GDN layer deferred), `qsa_ffn_moe_gpu` (deferred after host QSA attention); syncs/token ~51 -> ~13. 48-gen A/B: GPU 33.7/34.3 vs host r105 35.5/35.9 ms (~1.8-2.5 ms/token); prompt neutral 289-292 ms (copy-bound: 320 cold misses = 432 MB; steady 20-65/token on 90 slots). Greedy ids exact (8/24/48-gen; 24-gen ids identical); **logits drift 2-3e-6** (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) from GPU exp vs CPU expf in the softmax (ws <= 1.49e-8; CPU-model ids/cache exact over 20 near-tie steps); `INF_QWEN4_HOST_MOE=1`/trace keep the bit-exact r105 path. `INF_GPU_POLL=0` ids exact; DLD6 works; `INF_QWEN4_MOE_STATS=1` miss stats. New ignored `qwen4_select_copy_bench`. Tests: engine 45 + 12 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round106_handoff.md`.


**Round 107 (QSA attention on GPU + one wait per token; M6 2.111).** `qsa_prep` (7 bindings, 32 B push: raw-key 4-cell ring/block mean+RMSNorm+RoPE pooling, indexer q rows, K norm+RoPE into history, raw V, q_n + sigmoid gate; host-computed `theta^(-2j/64)` freq buffer), `qsa_select` (3 bindings, 20 B push: dense `sel=0..n-1` for n_cells <= 2051; sparse indexer scores + parallel rank top-512 pools + tail), `qsa_attend` (5 bindings, 16 B push, grid 16: GQA 8, hd 256, scale 0.0625, sigmoid gate -> `qsa_attn`); `wo_qsa_set`; `qsa_layer_gpu` (whole QSA layer in one deferred ring submit); `write_residual_deferred` + `ple_pipe_deferred` -> only `finish_head` waits per token. QSA f32 K/V 40 KB/token -> 660 MiB at ctx 16384; `open_with_ctx` auto-shrinks cache 90 -> 76 slots (ctx 4096 -> 88, 2048 -> 90, 32768 -> 59); `INF_QWEN4_HOST_QSA=1` or ctx>32768 -> r106 host attention. 48-gen: GPU QSA cache76 **32.3/32.4** vs r106 default 34.0/34.2 ms (host cache76 33.6); prompt 284 vs 288 ms (~1.7-1.9 ms/token). Greedy ids exact 8/24/48-gen (`gpu==host` 48), 30-token prompt 16-gen identical; logits 17.591297/16.203794/16.121712 vs 17.591293/16.203793/16.121712 (+4e-6/+1e-6/0; GPU exp/cos/sin + FMA); `INF_QWEN4_HOST_MOE=1` bit-exact 17.591295/16.203796/16.121712. New ignored `qsa_gpu_bench`: dense 6e-8, sparse 2100-cell 2.8e-7, sel sets equal. `--ctx 512` 48-gen ids equal; trace old path 280 lines; explicit cache90 -> QSA alloc fallback host, ids exact. Tests: engine 45 + 13 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round107_handoff.md`.


**Round 108 (QSA K/V f16; M6 2.112).** K/V history packed half2 in `qsa_prep`/`qsa_attend`; indexer pool f32; state 660->340 MiB @16k (cache 76->83), 680 MiB/75 @32k; ids exact 8/24/48-gen + 30-token prompt; f16 logits drift ~1.3e-4; bench dense 1.20e-4/sparse 2.38e-7; 48-gen 32.8-32.9 vs host 34.3 ms. `round108_handoff.md`.

**Round 109 (QSA K/V q8_0; M6 2.113).** Default K/V history q8_0: per-32 block f32 scale + 32 int8; state 200 MiB @16k (cache 87), 400 MiB @32k (cache 82); `INF_QWEN4_QSA_KV=f16` keeps the f16 layout (`qsa_prep_f16`/`qsa_attend_f16`). Greedy ids exact 8/24/48-gen + 30-token prompt; q8 logits 17.572979/16.172733/16.088610 (-0.018/-0.031/-0.033 vs f32 short; up to ~0.4 at 2058-token prefill, ids identical); f16 17.591164/16.203777/16.121567; bench dense 9.68e-4/sparse 6.41e-7; 48-gen 33.0-33.2 vs host 34.2-34.5 ms. `round109_handoff.md`.

**Round 110 (GQA-shared attention + sparse >2051 end-to-end; M6 2.114).** `qsa_attend_gqa` (2 WGs, 8 wave32 subgroups, shared-decoded K/V, online softmax) validated <=3.7e-7 vs 16-WG (dense n=600), 8.4e-7 sparse vs CPU, but slower on RX 6600M (2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms at 2058 tokens) -> default 16-WG, `INF_QWEN4_QSA_GQA=1|auto` opt-in. 2058-token prompt: host f32 QSA 127.3 s/96.5 ms; GPU q8 60.5 s/35.5 ms; f16 62.6 s/37.4 ms; GQA 64.9 s/39.8 ms; greedy ids identical `[561,6511,314,9338,369,11751,13,561]`; raw logits 0.1-0.5 apart (long-prefix sensitivity; q8 vs host 0.38). `round110_handoff.md`.

**Round 111 (Qwen4 prefix reuse; M6 2.115).** `Q4SN` v1 snapshots: GDN conv/delta per recurrent layer (30 x 2 MiB delta), PLE hist, QSA K/V 0..pos + pooled blocks + raw ring, tokens; 16 MiB staged copies; save ~40 ms/restore ~15 ms; ~67 MiB short prefix (~270 MiB @16k); `Runner`/`Session` hooks, Qwen4 `reuse=0` removed. Serve: identical prompt `cached_tokens=17` (315 vs 1199 ms, same content), turn2 13/40 (1264 vs 2057 ms), long-prefix 64/90 (1060 vs 3400 ms, `Rome.` identical). Logits/ids unchanged; host fallback modes keep full replay. `round111_handoff.md`.


**Round 112 (femto-mini-1.0_26B / `inkling2_loop` CPU reference; M6 2.116).** New model family (Inkling-2 looped MoE, 26B, 5.76 GiB): PTQ1_0 (ggml type 143) block layout + dequant in `inf-gguf`; `Inkling2Config` + `PrismConfig` (24 layers, core 6..17 x3 = 48 slots, 24 q/8 kv x 128, 128 experts top-8, SWA 1024 full at 5/11/17/23, rel bias/sink/clip, shortconv k=4, depth mix, loop control MLPs, sigmoid MoE route_scale 8 + SiTU, softcap 30, vocab 200058; prism per-weight blocks 32/256/1024, signs 1152/2304/3072, 193 folded + inverse token_embd); tokenizer `pre=inkling2` + `ignore_merges`, no BOS, reasoning_effort 0.9; `femto_prism.rs` + `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto` full f32 CPU reference with per-slot KV/conv state. Oracle: locally patched llama.cpp master 70138320 (`oracle_patch.diff`) — prompt1 greedy 8/8 ids exact `[152717,13,68014,371,151451,149879,151194,149884]`, "Hello" 16/16 exact, chat start `[200001,200008]` exact; first-step logits r=0.999970, mean|diff| 0.0276, max 0.169, top-20 20/20, argmax 152717 (27.058308 vs 27.064117; residual = oracle q8_0 expert activation quantisation). Tokenizer probes match. Tests: engine 58 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2. CPU only (~4.3 s/token warm 16 threads; cold first prefill ~125 s); no Vulkan/serve/bench/vision/tool parser; `flow` not femto-aware; snapshots <=256 positions; EOS stop not exercised; SWA/>1024 not e2e. `round112_handoff.md`, `round112_femto.md`, `femto_oracle.md`.
