> **ARCHIVED milestone report (M0-M5, historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# M3 results — Qwen3-30B-A3B MoE expert streaming

Status: **functional engine complete, parity exact on greedy output vs llama.cpp, decode
faster than llama.cpp's best config on this machine.** Prompt-eval speed and kernel
throughput are left for the optimization pass (see §Findings).

Raw evidence: [m3_validation.txt](m3_validation.txt).

## What was built

- **Model**: `models/Qwen3-30B-A3B-Q4_K_M.gguf` (Unsloth, Q4_K_M, GGUF v3, 579 tensors,
  17.28 GiB, arch `qwen3moe`): 48 layers, hidden 2048, 32 heads / 4 KV heads, head_dim
  128, 128 experts top-8, `moe_ffn` 768, vocab 151936, untied `output.weight`, θ=1e6,
  eps=1e-6. Quant mix: `attn_q/k/output` Q4_K (all); `attn_v` Q4_K×24 / Q6_K×24;
  `ffn_gate/up_exps` Q4_K (all); `ffn_down_exps` Q4_K×24 / Q6_K×24; `ffn_gate_inp` F32;
  `token_embd` Q4_K; `output.weight` Q6_K; norms F32. No extra quant types were needed
  beyond Q4_K/Q6_K/F32.
- **`crates/inf-engine/src/moe.rs` — `MoeEngine`**:
  - Resident set (~951 MiB, one VRAM buffer): attention q/k/v/o, all norms, F32 router
    (128×2048), embedding + lm_head. Experts are **not** in this buffer.
  - **Host arena**: expert tensors (144: 48 layers × gate/up/down, 16.35 GiB) are
    preloaded once from the mmap into `VirtualAlloc` RAM and imported as Vulkan buffers
    via `VK_EXT_external_memory_host`, so expert copies DMA straight from the imported
    host memory (M0: 6.93 GB/s) with **no per-token CPU copy**.
  - **Expert slot cache**: per-layer partitioned LRU, `slots_per_layer` slots for each of
    the 48 layers; each slot holds `gate|up|down` for one expert (uniform 2.92 MiB slot
    = max gate+up+down across Q4_K/Q6_K layers). Slots are spread over ≤1.75 GiB buffers
    because `maxMemoryAllocationSize` is 2 GiB on this device. Default budget request
    4096 MiB (capped by 32-bit slot offsets to 29 slots/layer = 1392 slots = 4062 MiB
    for the 30B model); the allocator **auto-reduces slots/layer** if the dynamic WDDM
    budget cannot fit the request (minimum = top-k = 8 slots/layer).
  - **Per-layer token pipeline** (`decode_token`): embed → per layer:
    `rmsnorm → q/k/v GEMV → fused per-head q/k RMSNorm+RoPE → fused K+V cache append →
    split-K decode attention (direct output when n_splits==1) → fused o-proj + residual
    (Q4_K `gemv_add`) → ffn rmsnorm → F32 router GEMV → copy 128 logits to host` → host
    top-8 softmax/normalise (`norm_topk_prob`) → per-layer LRU slot resolve → stage miss
    copy list → **one command buffer**: `copies → gate_up+SiLU (all k) → down (all k) →
    reduce+residual` + next layer's attention/router. 48 host round-trips per token.
  - **Kernels added** (`shaders/`, wired in `inf-kernels`): `moe_gate_up_silu_q4k/q6k`
    (fused all-k, grid `(ffn, k)`, 4-way sub-block split), `moe_down_accum_q4k/q6k`
    (fused all-k, rows × k, fused weighted scale), `moe_reduce_residual`,
    `gemv_f32` (router), `gemv_add_q4k` (o-proj + residual), `qk_norm_rope` (per-head
    RMSNorm + NeoX RoPE for q/k), `kv_store_both_f16/q8`, and reworked `gemv_q4_k/q6_k`
    (4-way sub-block split: 4 lanes per 256-element Q4_K super-block, 8 lanes per
    Q6_K block).
  - **CLI**: `inf run` now dispatches to `Runner::Moe` for MoE models; flags
    `--expert-cache-mib` (default 4096) plus the existing `--kv`, `--ctx` (MoE default
    16384), `--raw`, `--think`, `--ids-file`, `--dump-logits`, `--token-ids`.
    `Drop` cleans up all buffers, mappings and the VirtualAlloc arena.
- **Remote oracle**: llama.cpp b13413 prebuilt Vulkan (`llama-completion.exe`,
  `llama-cli.exe`) on the same GGUF; raw greedy completion with `-no-cnv --temp 0`.
  Version string: `1.2.0-dev (build 13413, commit b8d32bd4f)`, Clang 22.1.8.

## Validation — parity vs llama.cpp (same GGUF, greedy)

Prompt A: `The capital of France is` (5 tokens), 16 generated tokens.
Prompt B: `Once upon a time, in a small village by the sea,` (13 tokens), 32 generated
tokens.

| Run | Greedy output / ids | Match |
|---|---|---|
| ours, prompt A, q8 KV | ` Paris. Which of the following is the capital of Germany? A. Berlin B` | exact |
| llama.cpp raw, prompt A | same text | exact |
| ours, prompt B, q8 KV | ` there lived a young girl named Lila. She was known for her curious nature and her love for the ocean. Every day, she would walk along the shore` | exact |
| ours, prompt B, **f16 KV** | identical 32 ids to q8 run | exact |
| llama.cpp raw, prompt B | same text | exact |
| ours, chat mode `What is 2+2?` | `2 + 2 equals **4**.` | coherent |

Token ids (prompt B, ours q8 and f16 identical, llama.cpp text identical):
`[1052, 12163, 264, 3908, 3743, 6941, 444, 10524, 13, 2932, 572, 3881, 369, 1059, 22208,
6993, 323, 1059, 2948, 369, 279, 17951, 13, 7209, 1899, 11, 1340, 1035, 4227, 3156, 279,
30184]`.

This is stronger than the ≥95 % top-1 target on these prompts (32/32 and 16/16 exact
greedy agreement, including q8 KV; f16 KV also exact). Tokenizer parity was already
exact vs the HF tokenizer (M1).

## Performance — this machine (RX 6600M, Ryzen 7 5700X, 96 GB RAM, driver 26.11.2)

All runs: raw greedy completions, same GGUF, 16K ctx (`q8` KV default for ours; f16 KV
for llama.cpp default). "Prompt" = prompt-eval tok/s (ours: token-by-token; llama.cpp:
batched prompt eval). "Gen" = steady-state decode tok/s.

| Engine / config | Prompt tok/s | Gen tok/s | Notes |
|---|---:|---:|---|
| **ours**, 4096 MiB cache, q8 KV, prompt A (5+16 tok) | 6.6 | 11.1 | hit 61 %, 410 MB/tok |
| **ours**, 4096 MiB cache, q8 KV, prompt B (13+32 tok) | 9.7 | **13.1** | hit 76 %, 253 MB/tok, 78.4 ms/tok |
| **ours**, 4096 MiB cache, f16 KV, prompt B | 9.6 | 13.1 | ids = q8 = llama.cpp |
| llama.cpp `-cmoe` (no GPU cache, CPU experts), `-t 8` | 13.9 | **11.8** | 31 tokens: 84.7 ms/tok |
| llama.cpp `-cmoe`, default threads | 14.6 | 12.1 | 82.9 ms/tok |
| llama.cpp `-cmoe`, `-t 16` | **16.6** | 11.1 | 89.8 ms/tok |
| llama.cpp `-cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0.5` | 3.6 | 8.4 | GPU cache + CPU misses |
| llama.cpp `-cmoe --moe-cache-mib 4096` (GPU cache, upload misses) | 2.9–3.6 | 3.2–6.4 | same streaming paradigm as ours |
| llama.cpp `-cmoe --moe-cache-mib 3072` | 2.3 | 4.8 | |
| llama.cpp `-cmoe --moe-cache-mib 5120` | 2.4 | 6.1 | |
| llama.cpp `-cmoe --moe-cache-mib 5120 -ctk q8_0 -ctv q8_0` | 2.2 | 6.3 | |
| llama.cpp `-cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0.75/1.0` | 3.0/2.2 | 7.7/7.3 | |
| llama.cpp `-cmoe --moe-cache-mib 4096`, chat mode (`llama-cli`) | 1.4 | 3.6 | 64-gen warm |

Reading the table:
- **Against llama.cpp's GPU-expert-cache mode (same pure-GPU streaming paradigm)**:
  ours is **2–4× faster** on both prompt and generation (13.1 vs 3.2–6.4 gen; 9.7 vs
  2.9–3.6 prompt), and uses 29 slots/layer vs llama.cpp's 4096 MiB cache.
- **Against llama.cpp's overall best on this machine** (`-cmoe` with experts computed on
  the 8-core CPU, no GPU cache): **our generation is faster** (13.1 vs 11.8–12.1 tok/s,
  +9–11 %), while **llama.cpp's batched CPU prompt eval is faster** (13.9–16.6 vs
  9.6–9.7 tok/s). The project constraint keeps expert compute on the GPU in v1; the
  prompt gap is the target for the optimization pass (see §Findings).
- Both engines' prefill is far below the 400 tok/s requirement target on this 8 GB /
  PCIe-limited box; llama.cpp's best prefill is 16.6 tok/s, ours 9.7 tok/s.

Steady-state token budget (prompt B, 13 + 32 tokens, 85.8 ms/tok average over 44 tok):
- Expert cache hits **76.1 %** (12,860/16,896), 11,116 MB uploaded total = **252.6 MB/tok**
  from host RAM; effective DMA ≈ **6.75 GB/s** (M0 measured 6.93 GB/s).
- Per-token GPU time (instrumented): **DMA ≈ 37 ms**, attention+router kernels ≈ 25 ms,
  MoE FFN kernels ≈ 22 ms, empty 48× submit+fence chain + router copies ≈ 5 ms; host
  steering ≈ 1.5 ms/token. Kernel time is dominated by VRAM weight reads
  (~1.6 GB/token: 1.19 GB attention/embed/lm_head + 0.42 GB active experts).

Startup: expert arena preload 8.7 s warm page cache (144 imports, 0 fallbacks); cold
(uncached 17 GB file on the dev disk) ≈ 42 s. Resident upload ~0.2 s. llama.cpp load:
~6.0 s warm.

VRAM after allocations (prompt B run): device-local budget 6.42 GiB, **used 5.73 GiB**,
free 0.70 GiB — inside the ≤7.4 GiB requirement; with f16 KV used 6.43 GiB (budget
6.43, tight but ran).

## Findings and decisions (for the optimization pass)

1. **Global LRU thrashes**: 175 global slots gave **0.0 %** hit rate (48-layer interleave
   evicts every expert before reuse). Per-layer partitions immediately gave 48 % at
   14 slots/layer, 61 % at 29 slots/layer (5-token run), 76 % at 29 slots/layer (44-token
   run), 69 % at 21 slots/layer (3072 MiB request). Hit rate grows with sequence length
   and cache size; the per-layer cap is the right structure, a calibrated hot set
   (M5 `calibrate`) should raise it further at the same slot count.
2. **Host staging memcpy was the bottleneck, not PCIe**: copying misses into
   write-combined staging measured 349 ms/token (546 MB at ~1.6 GB/s), `HOST_CACHED`
   staging 207–264 ms/token. Preloading the experts into imported `VirtualAlloc` RAM
   (direct DMA, no CPU copy) removed it entirely.
3. **Large host-visible Vulkan buffers shrink the device-local budget**: a 16.35 GiB
   `HOST_VISIBLE` arena shrank `VK_EXT_memory_budget` from 7.21 to 4.68 GiB and caused
   VRAM allocation failures; `VK_EXT_external_memory_host`-imported RAM costs only
   ~0.92 GiB of budget and doesn't count as device usage.
4. **`maxMemoryAllocationSize` = 2 GiB on this device** (not 8 GiB): single slot buffers
   are capped at ≤1.75 GiB and split across 3 buffers for 4096 MiB; the buffer index
   selects the descriptor set, and the 32-bit kernel offsets cap the total slot cache
   at ~4095 MiB (29 slots/layer for 30B).
5. **WDDM budget is dynamic** (7.21 → 5.3–6.1 GiB observed while allocating): a fixed
   slot request failed intermittently at 4096 MiB; the allocator now allocates fixed
   buffers first, then shrinks slots/layer until the buffers fit. 4096 MiB fits on a
   clean desktop; expect auto-reduction when the desktop/browser holds VRAM.
6. **Fusing kernels (FFN 18→3 dispatches; attention 4→1 norm+rope, K+V store, o+add,
   decode direct) preserved exact output but barely moved time** — per-layer kernel
   counts were not the bottleneck; weight-read bandwidth/throughput is. The empty
   48× submit+fence+router chain costs ~5 ms/token.
7. **Compute is weight-bandwidth bound with byte-at-a-time nibble extraction**:
   `gemv_*` / `moe_*` kernels load 4-byte words to use one byte and do scalar
   dequant+FMA. Next optimization: word/vectorized loads (8 nibbles per word, float4
   x), int8 `dot4` for GEMV/GEMM, and GQA KV sharing in decode attention.
8. **Prompt eval is PCIe-bound on cold misses + token-by-token**: prompt B uploads
   ≈ 0.35 GB/token during prompt (lower hit rate) → ~52 ms/tok DMA + ~50 ms kernels;
   llama.cpp's CPU-expert config avoids PCIe for experts entirely. Levers: faster
   kernels (target ≤20 ms/tok), larger effective cache via q4/f16 trade-offs
   (16K `q4` KV frees ~0.38 GiB for slots), batched/grouped prefill with the CPU
   staging arena, and eventually the M6 #5 CPU cold-expert experiment.
9. **CPU-expert hybrid is a real competitor on this box**: llama.cpp `-cmoe` without a
   GPU cache gets 11.8–12.1 gen / 13.9–16.6 prompt tok/s using the Ryzen 7 5700X;
   recorded as the baseline to beat on both metrics. (Requirement constraint: no CPU
   expert compute in v1; revisit in M6 with measurements.)

## Files

- `crates/inf-engine/src/moe.rs` — `MoeEngine`, `MoeOpts`, `MoeStats`.
- `shaders/`: `moe_gate_up_silu_q4k/q6k`, `moe_down_accum_q4k/q6k`,
  `moe_reduce_residual`, `moe_*` (see above), `gemv_f32`, `gemv_add_q4k`,
  `qk_norm_rope`, `kv_store_both_f16/q8`, reworked `gemv_q4_k/q6_k`,
  `attn_decode_split_f16/q8` (direct-output single-split path).
- `crates/inf-kernels` — new kernel handles; `crates/inf-cli/src/main.rs` — `Runner`
  MoE dispatch, `--expert-cache-mib`, MoE defaults (16K ctx), stats line.
- Evidence: `docs/m3_validation.txt`.
