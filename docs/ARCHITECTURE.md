# Architecture

Engine name: `inferdna2`. Target: RX 6600 XT / `gfx1032` only.

> **Current design reference.** This page keeps the stable engine design
> (crates, Vulkan layer, cache/scheduler, KV/attention, kernels, server,
> performance model). Round-by-round engineering detail and measurements are
> in [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md) / [HISTORY/M6_ROUNDS.md](HISTORY/M6_ROUNDS.md);
> decisions are compacted in [DECISIONS.md](DECISIONS.md) (full text:
> [HISTORY/ADR_LOG.md](HISTORY/ADR_LOG.md)); current numbers:
> [STATUS.md](STATUS.md) and [MODELS/](MODELS/). Some narrative passages
> below still cite round numbers for context.

## 1. Design thesis

1. **The model is an expert cache with a compute pipeline attached.** Qwen3-30B-A3B
   Q4_K_M has ~17.6 GB of expert weights and ~1.3 GB of non-expert weights. In 8 GiB of
   VRAM the non-experts and KV cache are fixed costs; the rest is a cache of uniform
   expert slots. Every scheduling decision serves that cache.
2. **One architecture, no abstraction tax.** No `Backend` trait hierarchy, no CUDA/ROCm
   code, no vendor dispatch, no multi-GPU. `gfx1032` properties are queried once and
   baked into pipeline selection; tuning constants are chosen for 32 CUs, wave32,
   256 GB/s GDDR6 with 32 MB Infinity Cache, PCIe 4.0 x8.
3. **Exactness first, then speed.** A per-layer host readback of the top-8 routing makes
   the engine correct and simple; prefetch exists only to hide latency. Every output
   token is computed from the exact selected experts — no approximated routing.
4. **The PCIe link is the scarce resource.** Active experts ≈ 1.10 GB/token at
   Q4_K_M. The throughput model is `T ≈ (1 − hit_rate)·1.10 GB / B_pcie + fixed`. Thus
   the design optimizes (in order): hit rate (hot set + LRU + calibration), bytes per
   token (nothing wasted, coalesced copies), overlap (transfer queue), and everything
   else.
5. **The AMD Windows driver is a known quantity, not a surprise.** Requirements: wave32
   via `VK_EXT_subgroup_size_control`, 4×8-bit integer dot products, 32 KB shared
   memory, separate transfer queue, timeline semaphores, and `VK_AMD_device_coherent_memory`
   for readback. No cooperative matrices (RDNA2 has none).
6. **GGUF in, never mutated.** The GGUF file is read-only. An optional host-side "arena"
   repack (per-expert contiguous blocks) is a RAM cache, derived and disposable.

## 2. Workspace layout

```
inferdna2/
  Cargo.toml                      workspace
  crates/
    inf-gguf/           GGUF v3 reader: mmap, handlers, shards, tensor table, quant block sizes,
                        dequant (incl. IQ/PTQ1_0)
    inferdna2-tokenizer/ BPE/SentencePiece, pre-tokenizers (qwen35/qwen4/inkling2), special
                        tokens, chat templates (minijinja + fallbacks)
    inferdna2-model/    per-arch configs (qwen3, qwen3moe, ernie4_5-moe, qwen35, qwen35moe,
                        muse-glimmer, qwen4exp, inkling2_loop), tensor-role mapping, prism
    inferdna2-vulkan/   ash context, device/queue selection, allocator, command ring,
                        pipelines, timeline semaphores, readback, shader modules
    inferdna2-kernels/  Rust launch wrappers for shaders/*.comp
    inferdna2-engine/   weight store, expert cache + scheduler, KV/QSA state, per-model
                        GPU/CPU engines (qwen35, qwen4_gpu, muse/muse_gpu, femto_cpu/femto_gpu), Runner,
                        snapshots, sampler, calibration/profiles
    inferdna2-serve/    OpenAI-compatible HTTP server (std::net threads + single-flight
                        engine worker; SSE streaming), shared Session/generation layer
    inferdna2-cli/      `inferdna2` binary: info | m0 | gguf | q4 | flow | tok | run | chat |
                        bench | calibrate | serve
  shaders/          *.comp sources; build.rs compiles to SPIR-V with tools/glslang, embeds bytes
  docs/             active docs + MODELS/ + HISTORY/ archive (see docs/INDEX.md)
  tools/ref/        round handoffs, research reports, oracle artefacts (local-only subdirs)
  models/           local small test GGUFs (untracked); larger models live under S:\qwen4 (untracked)
```

## 3. Vulkan layer (`inferdna2-vulkan`)

- **API:** `ash` raw bindings + a small safe-ish context. No `vulkano` (too
  opinionated/heavy); no wgpu (multi-backend abstraction, against constraints).
- **Device requirements** (hard-fail at start with a printed list if missing):
  `VK_KHR_shader_integer_dot_product` (4×8-bit packed accelerated),
  `VK_EXT_subgroup_size_control` (force 32), `VK_KHR_timeline_semaphore` (plus
  `VK_KHR_synchronization2`), `VK_KHR_buffer_device_address`,
  `VK_KHR_shader_subgroup_extended_types`, `VK_KHR_shader_subgroup_rotate`,
  `VK_EXT_memory_budget`. Optional/used when present: `VK_AMD_device_coherent_memory`,
  `VK_EXT_external_memory_host`, `VK_KHR_pipeline_binary`.
- **Queues:** the driver exposes QF0 (8× graphics+compute+transfer), QF1 (4×
  compute+transfer), QF2 (2× transfer-only).
  - **compute queue** from QF1 (or QF0 if a driver revision hides QF1),
  - **upload queue** from QF2 (dedicated DMA),
  - cross-queue ordering with **timeline semaphores** (compute waits on upload values).
  This gives true overlap of `vkCmdCopyBuffer` (PCIe) with compute — the single most
  important hardware feature after the cache itself.
  **M0 verified:** compute = QF1 index 0, transfer = QF2 index 0; concurrent execution
  hides 97.2–97.7 % of the shorter task (9.74 ms concurrent vs 19.2 ms sequential for
  a 9.7 ms kernel + 9.8 ms copy).
- **Shaders:** GLSL 4.50 + `GL_EXT_shader_explicit_arithmetic_types_{float16,int8,uint8}`,
  `GL_EXT_shader_integer_dot_product`, `GL_KHR_shader_subgroup_{arithmetic,ballot,shuffle,rotate}`,
  `GL_EXT_buffer_reference` (BDA). Compiled offline by `glslc` at build time (Vulkan SDK;
  currently not installed on the dev box — M0 installs it or vendors the SPIR-V).
  Specialization constants for tile/workgroup sizes and quant type; wave32 forced via
  the pipeline's required-subgroup-size (assert at creation, never silently wave64).
- **Binding model:** a handful of large storage buffers addressed through
  `VK_KHR_buffer_device_address`; offsets passed in push constants (≤256 B) or small
  per-draw param blocks. This avoids descriptor-set churn in per-layer dynamic dispatch.
- **Pipelines:** one `VkPipeline` per (operation × quant type × tile variant); pipeline
  cache file in `%LOCALAPPDATA%`; optional `VK_KHR_pipeline_binary` store. Compile cost
  is bounded (first load a few seconds) and cached.
- **Memory:** a small custom suballocator over a few large device-local allocations
  (no reliance on a heavyweight allocator): static weights block, expert-cache block
  (fixed slot size), KV blocks, workspace, staging ring. Heap usage monitored via
  `VK_EXT_memory_budget`; budget computed at startup (see §5).

## 4. Weights and the host→VRAM path

- **GGUF read directly** (mmap, read-only). Metadata drives everything; multi-shard
  supported. Tensors are identified by role (not by hardcoded names where avoidable):
  token embedding, output norm/lm_head, per-layer `q/k/v/o`, `attn_norm`, `ffn_norm`,
  router (`ffn_gate_inp`), expert `gate/up/down` 3-D tensors
  (`ffn_{gate,up,down}_exps.weight`, shape `[moe_intermediate, hidden, n_expert]` or
  transposed per GGUF layout), and norms/bias if present.
- **Resident tensors** (attention, router, embeddings, lm_head, norms) are copied to
  VRAM once at load. With Qwen3-30B-A3B Q4_K_M these are ~1.3 GB.
- **Expert source of truth — two modes:**
  1. `mmap` (default, zero setup): expert slices read from the page cache; each expert
     is 3 contiguous tensor slices (gate/up/down) — 3 DMA copies per expert.
  2. `arena` (default when free RAM > model size + 8 GiB, opt-out `--no-arena`): a
     one-time repack into `[layer][expert] = gate|up|down` contiguous, aligned blocks
     in a pinned/regular RAM buffer (pinned via `VirtualLock` up to working set limit,
     or imported straight into Vulkan). One DMA copy per expert, predictable latency,
     page-cache eviction immune; 48×128 slices ~18 GB, ~5–10 s load.
  Both modes feed the same scheduler; the arena is the fast path.
- **Upload path:**
  - **Primary (M0 verified):** import the arena as a Vulkan buffer through
    `VK_EXT_external_memory_host` and `vkCmdCopyBuffer` directly from it — no CPU copy.
    The driver accepts `VirtualAlloc`'d host memory at 4 KiB alignment and measures
    6.93 GB/s, identical to the staging ring. `VirtualLock` failed on the dev box
    (working-set limit), so the arena is touched at load and kept resident by host RAM;
    if import or pinning fails, fall through to the staging ring.
  - **Fallback:** a pinned host-visible **staging ring** (e.g. 2–4 × 8 MB) owned by a
    dedicated upload thread; the thread copies expert slices from the source into the
    ring and records upload commands. M0 measured 6.93 GB/s for this path as well
    (flat from 1 MiB to 256 MiB copies).
- **Slot layout:** every expert slot has an identical byte size if all three tensors
  share a quant type; mixed-quant files (e.g. Q4_K_M upgrades some tensors to Q6_K)
  still give uniform per-expert size because all experts of a tensor share its type.
  Slot = `align(gate)+align(up)+align(down)` with 64 B–4 KB alignment; offsets recorded
  per layer; kernel reads three base offsets from a slot descriptor.
- **No write to GGUF.** Calibration and profiles live in
  `%LOCALAPPDATA%\inferdna2\profiles\<model-hash>.json` (expert frequency per layer, tuned
  knobs, measured PCIe bandwidth).

## 5. VRAM budget and memory layout

At startup, compute the heap budget from `VK_EXT_memory_budget` (minus configurable
`--vram-margin`, default 0.4 GiB) and lay out one contiguous plan:

1. Static non-experts (measured after load) ~1.3 GiB at Q6_K attention+embed.
2. KV cache for `--ctx` and `--kv` format (see [STATUS.md](STATUS.md#memory--capacity-notes) / [MODELS/](MODELS/)).
3. Workspace: decode scratch (<16 MB) + prefill scratch (scaled to `--chunk`, default
   chunk 2048 → ~0.25–0.4 GiB) + logits.
4. Staging ring (0.06 GiB) — host-visible, not part of the device heap.
5. **Expert cache** = remaining bytes, rounded down to whole slots.
   Example (16K, `q8_0`, Q4_K_M): ~5.1 GiB → **1,780 slots of 2.86 MB** (29 % of
   6,144 experts).
6. Runtime fallback: if an allocation exceeds the reported budget, fail before
   creating the heap, print the exact needs (weights, KV, workspace, slots), and
   suggest flags (`--ctx`, `--kv`, `--chunk`, `--vram-margin`). No mid-run OOM.

`--vram-budget N` and `--context auto` may shrink KV/slots; the default is safe.

## 6. Expert cache and scheduler (`inferdna2-engine`)

### 6.1 Cache structure

- **Hot set (pinned):** top-N experts by calibrated frequency per layer (from a
  profile produced by `inferdna2 calibrate`, or learned online from routing counts in the
  first tokens of a session). Stored in permanent slots; never evicted.
- **Dynamic region:** remaining slots, managed LRU with a per-layer cap to avoid one
  layer monopolizing the cache. `(layer, expert) → slot` hash map on the host.
- **Slot states:** `Free`, `Loading(timeline_value)`, `Resident`, `Pinned`,
  `Prefetching`. A slot being read by an in-flight compute command is not evictable
  until that command's timeline value signals.
- **Why per-layer caps:** routing skew is per layer; a global LRU lets a few hot
  layers evict other layers' experts, causing repeated misses. Caps are computed from
  budget and calibrated distribution.
- **The seppia-style alternative** (fixed per-expert LRU slots per layer) is the same
  mechanism with equal caps; our global table with caps is a superset and can emulate
  it (`--expert-slots-per-layer K`).
- **Implemented (M6 round 1):** per-layer fixed partition (`slots_per_layer`), LRU
  with calibrated hot-set protection (top `slots_per_layer` experts by rank are
  evicted only when every candidate is protected). On Session open with a profile,
  the top `slots_per_layer` hot experts are **preloaded into slots once** (logged
  separately from per-token stats); with preload, prompt B hit rate rose 76.1 % →
  78.9 % and uploaded bytes fell 253.6 → 221.5 MB/tok ([M6_ROUNDS.md](HISTORY/M6_ROUNDS.md)).
  Online adaptation and speculative prefetch remain deferred.

### 6.2 Decode scheduling (one token)

Per layer `L`:

```
GPU (compute queue):  attention_stage:
    rmsnorm(x) → qkv_gemv → rope → kv_append(quantize) → flash_attn_decode → o_gemv
    → residual add → rmsnorm_ffn → router_gemv → softmax/top-8 → write {ids[8] u8,
      weights[8] f16/f32, ready flag} to device-coherent readback buffer
HOST (scheduler thread):
    wait "ready" (poll device-coherent memory or timeline semaphore; measured in M0)
    read top-8; for each expert: lookup slot
        hit  → record slot id
        miss → allocate/free a slot, issue DMA copy (arena slice → slot) on upload
               queue, tagged with timeline value V_i
    build slot/weight params; submit ffn_stage (waits on max V_i)
GPU (compute queue):  ffn_stage (fused MoE):
    for e in 8 experts: gate/up gemv + silu*mul + down gemv, accumulate w_e * out
    → residual add
```

- **One host round-trip per layer** is inherent to exact routing + host-driven DMA
  (device-side code cannot issue PCIe copies). **M0 measured** (record + submit +
  observe, 200 iterations, hot cache): fence 75 µs, timeline semaphore 76 µs,
  **device-coherent poll 35 µs** → 3.60 / 3.65 / **1.67 ms/token** across 48 layers.
  Decision: top-8 readback uses a host-visible `DEVICE_COHERENT_AMD` mapped buffer
  polled by the host; fence/timeline wait is the fallback. This is small relative to
  PCIe transfer time for any hit rate below ~95 %.
  **M1 addendum (bulk host reads):** `HOST_VISIBLE|HOST_COHERENT` resolves to memory
  type[1] (write-combined): reading 608 KB of logits from it cost **35 ms/token**.
  Adding `HOST_CACHED` (type[3]) plus a persistent mapping brought the same readback
  to **0.2 ms/token**. Rule: `HOST_CACHED|HOST_COHERENT|HOST_VISIBLE` for anything the
  CPU reads in bulk (logits, top-k, sampled ids, counters); write-combined type[1] stays
  for CPU→GPU staging and DMA sources.
- **Overlap with prefetch (temporal prediction):** at layer `L` of token `t`, the
  routing from token `t−1` is known; the upload queue prefetches predicted experts for
  layer `L` of token `t+1` (and/or untaken predictions) concurrently with the current
  layer's compute and the attention of subsequent layers. A whole token (~30–60 ms) of
  lead time hides transfer latency.
- **Prefetch gating (bandwidth conservation):** a wrong prediction wastes the scarce
  PCIe bandwidth, so prefetch is off by default until the profile proves it. Policy:
  prefetch only experts that were selected in ≥2 consecutive recent tokens at that
  layer (high precision) or are in the calibrated hot set but missing; cap in-flight
  prefetch bytes; never evict pinned/hot slots for a prediction. Telemetry records
  prediction precision/recall and wasted bytes.
- **Telemetry per token:** hit rate (total/per layer), bytes uploaded, bytes
  prefetched/wasted, stall ms waiting on uploads, host round-trip ms, GPU ms. The
  `profile` command prints it; `bench` aggregates it. This is how we tune.

### 6.3 Prefill scheduling (chunked)

> **Implemented (M6 rounds 1–6; see [M6_ROUNDS.md](HISTORY/M6_ROUNDS.md)).** `--moe-chunk C`
> (default **512**; 0 = token-by-token; prompts < 24 tokens use token-by-token). Per
> chunk: embed → batched attention (rmsnorm, GEMM q/k/v, batched `qk_norm_rope`,
> `kv_store_both`, `attn_prefill_*`, GEMM o + residual) → batched FFN norm + `gemm_f32`
> router → host reads `C×128` logits, top-8, groups tokens per expert (hits first,
> misses count-ascending; round-5 cached-first) → per expert: resolve slot (direct
> DMA copies from the imported arena when missing), `gather_rows` from the
> normalized batch input, `moe_group_gemm_q4k/q6k`
> (`8 tokens × 32 outputs` tile, transposed X LDS), `silu_mul`, down grouped GEMM,
> `moe_group_accum` weighted scatter-add → last layer final norm + lm_head. Each
> touched expert is uploaded at most once per layer per chunk. **Round 3:** the
> attention projections (q/k/v/o) and dense prefill moved to a rewritten
> `gemm_q4_k`/`gemm_q6_k` (transposed conflict-free X LDS tile, 128 threads, 2
> tokens/thread), and the grouped FFN GEMMs are now an **8×32 2-token broadcast**
> kernel (`moe_group_gemm_q4k/q6k`: 128 threads, 2 tokens/thread, W in global/L1
> with 4-lane broadcast, X transposed in 8 KB LDS, 1.0 LDS read/FMA + 0.25 W
> loads/FMA; round 3's 20 KB LDS-dequant variant was only ~1–2 % over broadcast).
> **Round 5:** grouped prefill runs a transfer-queue overlap pipeline
> (`prefill_grouped_chunk_overlap`): slots split into two halves (greedy-balanced
> hit compute weight + slot counts, LRU-ordered), E0/E1 compute the hit groups of
> each half, miss batches alternate halves and ping-pong, and two timeline
> semaphores (transfer done / compute done) order slot reuse and cross-queue
> visibility; the last compute event carries the fence + next-layer
> attention/router. `INF_MOE_OVERLAP=0` falls back to the sequential path (also
> used by the stage profilers). **Round 6:** dense q/k/v/o GEMMs are **16 tokens ×
> 32 outputs** with 2 tokens × 2 outputs/thread (`gemm_q4_k/q6_k`; 0.5 X-LDS
> load/FMA, accumulation order unchanged); expert-cache default **5632 MiB** (round 15; 36–37 slots/layer; round 17: only top max(2, slots/8)=4 hot experts protected, rest dynamic pool)
> (32 slots/layer requested; the old ~4 GiB total-offset cap is gone — slot buffers
> are layer-group-split ≤1.75 GiB); chunk default 512. Decode got **transfer-queue
> overlap** (8 experts → two 4-expert halves copied on the transfer queue while FFN
> halves compute; timeline semaphores, one fence/layer; `INF_MOE_DECODE_OV=0`
> falls back) and env-gated stage profiling (`INF_MOE_PROF_DECODE=1`). Current
> measured: **56–63 / 92 / 123 tok/s** on 55 / 109 / 217-token prompts and **159–160
> tok/s** on 433 tokens (llama.cpp 11.7 / 20.3 / 37.3; old token path 9.4–9.6).
> p8: 1.76 s total ≈ attention+router ~0.33 s (not overlapped) + FFN/DMA pipeline
> ~1.43 s (DMA ≈ 1.04–1.2 s; FFN compute ~720 ms hidden). At 433 tokens (one chunk)
> grouped FFN compute (~1.4–1.5 s) and quadratic attention (~0.9 s, kernel ~271 ms)
> exceed DMA (~1.1 s). **Round 7:** decode weight-streaming kernels use word-load
> reuse (`gemv_q4_k`, `gemv_add_q4k`, `moe_gate_up_silu_q4k`: 8 uint word loads for
> 32 qs bytes + vec4 x) and vec4 x/h loads (`gemv_q6_k`, `moe_down_accum_q6k`),
> keeping the per-l FMA order. **Round 8:** q6_k word-load reuse — `gemv_q6_k`
> (lm_head ~255 MB, v) and `moe_down_accum_q6k` (~495 MB) read qs bytes as 5-word
> windows + `pack4` (15 word loads vs 48 byte loads per block; qs offset mod 4 ∈
> {0,2} for block stride 210 and 4-aligned offsets), per-l FMA order kept. Decode
> is **13.8–18.8 tok/s (53–73 ms/tok)** vs llama.cpp 7.6–8.8 (1.6–2.2×), dense
> decode 224 tok/s (was 107). Attention+router is ≈6–8 ms/tok (qkv 2.5, o 1.9,
> norms/router ≈1.5). **Round 9:** the overlap prefill planner now picks the
> final resident set by value — candidates scored `count*4 + hit*4 + hot_rank<per`,
> top-`per` wanted kept in place, cold misses cycle through a reusable pool, hot
> wanted misses fill each half's pool last (≥`min(per,8)` pool slots, same
> ping-pong/timeline protocol). This stopped prefill evicting hot/preloaded hits
> for long-tail misses: p8 decode 62.4 → **44.0 ms/tok (22.7 t/s)**, p2 64.9 →
> **50.4 (19.8)**, p4 72.7 → **44.0 (22.7)**, p16 68.0 → **45.6 (21.9)**, warm
> `bench --runs 2` run 1 now matches run 0 (p2 19.97 vs 19.82 t/s); decode is
> **19.0–22.7 tok/s (44–53 ms/tok)** vs llama.cpp 7.9–8.8 (2.2–2.9×); bytes p8
> 8301 → 7339 MB, p2 843 → 751 (cold) / 669 (warm) MB/tok. **Round 10:**
> device-coherent router polling — marker (`write_value`) written after the
> router copy in `append_pre_attn` into device-coherent host-visible memory
> (`HOST_VISIBLE|HOST_COHERENT|DEVICE_COHERENT_AMD`, cached preferred); host spins
> on the marker (`wait_marker` / `submit_poll_wait`) then waits/reuses the fence;
> applied in decode layer 0, overlap E1 next-router and non-overlap branch;
> `INF_MOE_POLL=0` / unsupported → fence path. Idle M0: fence 104.7 µs vs poll
> 71.8 µs/layer; measured +1–2 % (p8 43.4 → 42.8 ms = 23.4 t/s, prompt B 52.2 →
> 51.2 ms; prefill 1736 ms / 718 ms). **Baseline correction (round 10):**
> pre-round-10 "vs llama.cpp" ratios used default-mmapped `llama-completion`,
> whose prompt eval includes ~4.8–5.0 s lazy first-touch page-in. With eager
> `-lm none` (tandem-style default, weights loaded before prompt timing like our
> preload) llama.cpp idle-window prefill is 31.90 / 54.49 / 95.34 / 166.93 tok/s
> at 55/109/217/433 tokens → ours 57.5–62.4 / 89.4 / 125.0 / 163.2 =
> **1.8–2.0× / 1.64× / 1.31× / 0.98×** (parity at 433); decode eager llama
> 9.25 / 9.08 / 7.89 / 7.99 vs ours 20.3–23.4 = **2.2–3.0×**. Grouped FFN 2×2 was
> tried and reverted (9–17 % slower on occupancy); coalesced-lane gate_up was
> neutral. **Round 11:** 16-token grouped FFN tiles (`moe_group_gemm_q4k_16t` /
> `q6k_16t`: 16 tokens × 32 outputs, 128 threads, 4 tokens/thread, 16 KB X LDS;
> 8 FMA per qb byte with 2 dequant values → halves W/dequant per FMA; per-token
> FMA order identical → bitwise parity confirmed by identical bench cache stats)
> for groups with count ≥12 (`INF_MOE_GROUP16_MIN`, `INF_MOE_GROUP16_Q6K`); grid
> y must follow each projection's tile (`gy_gu`/`gy_dn`). p16 prefill 2653 →
> **2507 ms (172.7 t/s, −5.5 %)**, p8 1736 → **1690 ms (128.4, −2.7 %)**, p4
> ~1219 → 1202–1214, p2 unchanged; decode unchanged. vs eager llama now ahead at
> all four prompts (1.03× at 433 tokens). **Round 12:** GQA-shared q8 prefill
> attention (`attn_prefill_gqa_q8.comp`): one WG per (token, kv head, 4 q-heads),
> K/V loaded+unpacked once per pos and shared across 4 heads, q hoisted to
> registers; grid.x = n_kv_heads·ceil(ratio/4) = 8 (was 32); q8/head_dim 128 only,
> `INF_MOE_ATTN_GQA=0` disables. KV traffic ~39 → ~9.8 GB; attn_prefill 242 →
> ~97 ms at p16; p16 prefill **2337–2343 ms (184.8–185.3 t/s, −6.6 %)**, p8
> 1641–1684 ms (128.9–132.2); decode unchanged; ids identical; 0.2 % warm-cache
> stat shift from FP reassociation (documented). Now **1.11–1.12×** eager llama
> at p16 (1.36–1.39× p8, 1.65–1.67× p4, 1.83–2.0× p2). **Round 13:** 16×64 Q4_K
> projection GEMM (`gemm_q4_k_n64.comp`: 16 tokens × 64 outputs, 4 tokens × 2
> rows/thread; W byte 0.125/FMA + 4 dequant/16 FMA vs 0.25/0.5 in 16×32; same
> accumulation order → bitwise identical; dispatched from `dispatch_gemm` for
> Q4_K, `INF_GEMM64=0` restores 16×32): projections −15–20 % (~296→~250 qkv,
> ~224→~190 o+add), p16 prefill **2229–2231 ms (194 t/s, −4.7 %)**, p8
> **1593–1595 ms (136 t/s, −3.5 %)**; p2 940/859, p4 1169/1179 ms; decode
> unchanged; **1.17×** eager llama at p16 (1.43× p8, 1.70–1.72× p4, 1.84–2.0×
> p2). **Round 14:** 16×64 Q4_K grouped FFN tile (`moe_group_gemm_q4k_n64.comp`:
> 4 tokens × 2 rows/thread; same W/dequant per FMA as 16t, 0.5 X-LDS/FMA vs 1.0;
> bitwise identical) for gate/up of big groups: p16 prefill 2227 → **2178 ms
> (198.8 t/s, −2.2 %)**, p8 1592 → **1577 ms (137.6, −1.0 %)**; p2/p4 unchanged;
> decode unchanged; **1.20×** eager llama at p16 (1.45× p8, 1.70–1.71× p4,
> 1.83–2.0× p2). Remaining: 16×64 Q6_K grouped down + projection tile,
> post-marker fence wait, residual missed DMA/prefetch, further FFN variants /
> chunk tuning, speculative lookup, IQ3_XXS feature round.
> Env-gated profilers: `INF_MOE_PROF=1` (FFN vs attn submit split),
> `INF_MOE_PROF_ATTN=1` (attention sub-stages; prefill + decode),
> `INF_MOE_PROF_DECODE=1` (decode FFN+copies vs attention+router). Not yet
> implemented from the plan below: 4-row tail, q6_k word loads in Q6_K gate/up
> (other quants), attention-projection LDS-dequant/4-token, int8-dot4,
> tiled/GQA-shared prefill attention, chunk promotion heuristics (preload covers
> the hot set instead), decode sync/poll work.

Prefill is streamed per layer and is bandwidth- and compute-bound, so chunking
amortizes each expert copy over many tokens:

- Chunk size `C` (default 2048, tunable; bounded by workspace, ~0.3 GiB).
- For each layer: compute attention for the chunk (causal, flash-attn tiled) →
  router for all `C` tokens (one batched GEMM) → host reads `C×8` ids (16 KB) →
  CPU groups tokens by expert (histogram, `C×8` assignments) → for each expert with
  tokens: ensure in cache (hot set) or stream into a **double-buffered ring of 2–4
  expert slots**; run grouped GEMM (`M_i` tokens × 768 × 2048 ×3) while the next
  expert uploads on the transfer queue → scatter-add weighted results.
- After the layer, optionally promote the chunk's most-frequent experts into the cache
  (bounded; respect dynamic slots) so subsequent chunks and decode reuse them.
- The hot set from calibration stays pinned through prefill; cold experts flow through
  the ring without polluting the cache unless promoted.
- **Chunk-size effect:** cold-expert bytes per chunk ≈ (6,144 − hot_slots) × 2.86 MB
  ≈ 12.5 GB regardless of `C`, so larger `C` reduces bytes/token; prefill becomes
  compute-bound around `C ≥ 2048`. `--chunk` is exposed and benchmarked.

### 6.4 Prompt-prefix KV cache (implemented, M6 round 2)

`Session` keeps `kv_tokens` = the exact token sequence currently valid in the KV
cache (`0..len`). Before each generation it computes the longest common prefix with
the new prompt and resumes prefill at that position (`Engine::set_pos` /
`MoeEngine.pos`; dense chunked prefill and both MoE prefill paths are position-
resumable), always leaving at least one prompt token to prefill so the final prompt
logits come from a fresh forward pass. Positions after the reused prefix are
overwritten by the suffix before being read. After generation `kv_tokens` = prompt
+ generated tokens actually decoded.

- Chat/server keep the cache across turns/requests (single-flight session). With
  the canonical Qwen3 template, the LCP stops where the previous answer's content
  begins (the previous generation prompt had a think placeholder / template-only
  prefix after the assistant header that the canonical next prompt lacks), so the
  continuation reuses everything up to the last assistant header — a canonical
  "checkpoint before the last answer" — and re-prefills the previous answer + new
  turn. Verified canonical output identical to a cold run on dense 0.6B.
- `run`/`bench`/`calibrate` call `Session::reset()` (clears both KV position and
  prefix cache) before each measured prompt; expert cache stays warm.
- `GenResult.cached_tokens`/`prefill_tokens`; server usage
  `prompt_tokens_details.cached_tokens`; bench JSON fields; logs report
  `(X cached, Y new)`.
- Rollback for the speculative verifier (round 24, implemented): KV is position-
  addressed, so rejecting drafted tokens is `set_pos(pos + accepted)` + truncating
  `kv_tokens` and re-feeding the replacement token; see 6.5.
- Limits: one prefix track per session (a divergent prompt resets reuse to its LCP;
  no multi-slot prefix cache yet); KV must have been produced by the same model/ctx
  config (one Session per model); reuse beyond `max_ctx` still rejected by the
  normal limit check.

### 6.5 Speculative decoding (round 24; opt-in, greedy only)

For greedy decoding (`SamplingParams::is_greedy`) and `--spec prompt` or
`--spec draft`, the loop maintains the invariant: target and draft KV contain
the same token sequence `kv_tokens` = prompt + emitted tokens fed so far, and the
target `logits` predict the next token. Prompt lookup proposes up to k tokens by
copying the continuation of the most recent earlier `ngram` match in
`history`; draft mode proposes k tokens by greedy decoding a dense draft model
(Qwen3-0.6B) whose KV is kept in lockstep (prefill suffix after LCP reuse,
accepted-token feed, rollback `set_pos`). `Runner::verify_drafts(d[0..k])` runs
one target forward pass over the block: dense uses `rmsnorm(count=m)` + batched
lm_head GEMM into `[8][vocab]` capture buffers; MoE forces the sequential
grouped chunk path (`prefill_grouped_chunk` / `_ernie`) with the same batched
head, so all draft positions share expert loads. With existing logits L0 and
captured Ld[i] (after d[i]), the first mismatch r compares argmax(L0/Ld[i-1])
with d[i]; emitted = d[0..r] + target token (replacement, or bonus token when
r == k). Target/draft KV roll back to `base + min(emitted, r)`; accepted drafts
are appended to `kv_tokens`; on continuing, the replacement token is fed to both
models. EOS/stop-id emit nothing and stop; stop strings emit then trim; `max_new`
may truncate a block; in all stop cases KV == kv_tokens. Non-greedy calls run
the original loop unchanged (a loaded draft is still fed each emitted token so
its KV stays valid).

Correctness: greedy ids match `--spec off` on Qwen3-30B IQ3_XXS (draft and
prompt lookup), dense Qwen3-0.6B, and ERNIE prompt lookup, including stop-id,
max-new and non-greedy-with-draft checks (M6_ROUNDS 2.28, M6_VALIDATION
round 24). Speed: **slower than baseline** on this engine - small-m verification
through batched prefill/grouped kernels is ~2x slower per token than decode
(30B IQ draft k=4: verify 249-270 ms per 4 drafts; grouped FFN 264.6 ms for
m=4), and draft cost is 25-29 ms/block; dense m=4 verify costs 24.2 ms vs
~27 ms for 4 decode steps. Kept default-off pending a decode-shaped/fused
verifier or MTP/DFlash drafters. Rationale: decode at high cache hit is
compute/launch-bound, so spec only pays if verification preserves decode
efficiency (or expert/cache misses dominate).

### 6.6 CPU-share of missed MoE experts (round 25; opt-in)

Motivation (round-24 spike): one AVX2 Q4_K expert is ~1.5x slower than a 6.9
GB/s upload, but batched multi-thread Q4_K reaches 0.36-0.44x upload time; when
decode is upload-bound (Q4_K_M with a small cache), moving some misses to the CPU
removes PCIe traffic from the critical path. Implementation:

- `cpu_share.rs`: AVX2+FMA + scalar Q4_K/Q6_K dot kernels and a persistent
  per-worker-channel pool. Layer work is split into row-range tasks
  (`GateUp`: act[r]=silu(gate_r.x)*(up_r.x); `Down`: out[r]=down_r.act), so
  1-2 experts can use several workers.
- `MoeEngine` keeps CPU-readable host pointers for all expert arenas (imported
  and fallback). `append_pre_attn` copies the ffn-norm input `xn` (h f32, 8-10
  KB) to a mapped host buffer with the router readback.
- `resolve_and_stage_ex` assigns misses on CPU-capable layers (gate/up/down all
  Q4_K/Q6_K) to the CPU: no slot, no upload, counted as a cache miss; hits stay
  on GPU; other misses use the normal LRU slot + upload path. Default policy:
  engage when a layer has >= 2 misses, take at most 1 expert/layer
  (`INF_CPU_SHARE_MIN/MAX`); this keeps CPU work under the GPU/upload window.
- Qwen3 decode (`decode_token_qwen_cpu_share`): phase A submits GPU FFN for
  hits/uploaded misses asynchronously; the pool computes CPU misses from the
  arena while the GPU runs; after a fence wait the weighted CPU outputs are
  folded into an h-float partial, copied to the device and added to `x`
  (`set_add_cpu`), then the next pre-attn/router or head is submitted. Layers
  with no CPU work use the normal one-command path. `--cpu-share <threads>`
  enables it (0 = off, default); models with no CPU-capable layers auto-disable
  and keep the normal path (ERNIE/IQ remain GPU-only until IQ CPU kernels land).
- Measured (Qwen3-30B-A3B-Q4_K_M, p2, ctx4096 q8, 24 slots/layer, 64-gen):
  baseline 5864.5 ms (91.6 ms/tok, 24507 MB uploaded) -> `--cpu-share 4`
  4009.6 ms (**62.7 ms/tok, 1.46x**, 18991 MB uploaded, -22.5 %), ids identical;
  CPU 2045 experts / 1473.7 ms wall overlapped. All-miss CPU (`max=8`) is slower
  (80.7 ms/tok at 16-gen): in-engine CPU expert ~0.67 ms vs 0.42 ms upload, so
  only a capped share that hides under GPU time wins; IQ3_XXS (high hit, ~36
  MB/tok) has little upload to remove. Next: IQ3_XXS/IQ3_S/IQ4_XS CPU kernels
  and the ERNIE CPU-share loop; lower per-layer pool dispatch overhead.

## 7. KV cache and attention

> **M2 status (implemented; simplified):** paged 64-token blocks with a device block
> table; `f16` and `q8` formats (q8 = ggml-style f16 scale per 32 elements + int8, 8.5
> bits/elem); K stored post-RoPE. Prefill uses causal attention with one wave32 WG per
> (head, token) looping positions (not yet LDS-tiled / GQA-shared); decode uses split-K
> over positions (~64 positions/split, up to 64 splits) + a reduce kernel. Validated on
> Qwen3-0.6B to 520-token parity ([M2_RESULTS.md](HISTORY/milestones/M2_RESULTS.md)).
>
> **M4 status:** `q4` KV is implemented as **per-32-element symmetric 4-bit blocks**
> (f16 scale per 32 + packed nibbles, 4.5 bits/elem; see [M4_RESULTS.md](HISTORY/milestones/M4_RESULTS.md))
> in store/both/prefill/split-K-decode kernels — coherent but lossy vs q8; the
> KIVI-style per-channel key variant / `seal3`/`seal2` are deferred (optimization pass).
> YaRN RoPE scaling (HF/Qwen3 `_compute_yarn_parameters`: factor, ramp over pair index,
> `0.1*mscale*ln(factor)+1` attention factor; auto factor 4 / orig 32768 / beta 32/1
> when `--ctx` exceeds native context) is in the RoPE and fused qk-norm+RoPE kernels;
> 128K with `--kv q4` runs on 30B (KV 3456 MiB, expert cache auto-fits to 16/layer).
> Still open (optimization pass): prefill attention is O(T²) and dominates at 4K;
> decode re-reads K/V once per query head (GQA group 2×/4×); long-position 128K timing;
> exact long-prompt YaRN parity vs llama.cpp. M1's fp32 `attn_decode.comp` remains
> compiled as a small-case parity reference.

- **Layout:** paged blocks of 64 tokens for future batching/prefix reuse, with a
  per-sequence block table; single-stream v1 uses a simple contiguous block list.
  Per (layer, kv_head) storage with token-major blocks; GQA (4 KV heads serving 32
  query heads).
- **Formats** (`--kv`):
  | Format | bits/val | 16K | 128K | v1 status |
  |---|---:|---:|---:|---|
  | `f16` | 16 | 1.50 GiB | 12.0 GiB | baseline/validation |
  | `q8` (default) | 8.5 | 0.80 GiB | 6.4 GiB | v1, default at 16K (exact greedy parity) |
  | `q4` (implemented: per-32 symmetric) | 4.5 | 0.42 GiB | 3.38 GiB | implemented, 128K mode (lossy) |
  | `q4` KIVI-style (planned) | ~4.5 | 0.42 GiB | 3.38 GiB | optimization pass |
  | `seal3` / `seal2` | 3.41 / 2.41 | 0.42 / 0.23 GiB | 2.62 / 1.85 GiB | R&D (optimization pass) |
  - `q8`: q8_0-style blocks of 32 along head_dim, fp16 scale per block
    (1.0625 B/elem). RoPE is applied before quantization; K and V stored post-RoPE.
  - `q4` (implemented): row = f16 scale per 32 elements then packed 4-bit nibbles
    (byte j = element j low nibble | element j+16 high nibble; signed two's complement
    value = nibble × scale; `amax/7`); row_bytes = `nblocks*18` (72 B at head_dim 128).
    Symmetric per-32 for both K and V, no per-channel key offset yet — coherent but
    lossy (differs from q8/llama.cpp after the first token on the 30B validation prompt).
  - `q4` KIVI-style (deferred): keys per-channel (scale/offset over a 64-token block)
    and values per-token (per 32-dim block); the per-channel key offset can be
    subtracted in registers during QK (the cheap SealKV insight).
  - **SealKV (R&D):** trellis-coded blocks quantized when sealed (e.g. 64-token
    blocks), subtractable per-channel offset, short trellis window, fused
    dequant-attention kernels. Target `seal3` (effectively lossless per the paper) and
    `seal2` (2.41 bits/val, ~1.85 GiB at 128K for this model) for long context. We
    implement the algorithm from the paper; no seppia code (BUSL).
- **Write path:** fused RoPE + KV-quantize + append kernel for K (and V quantize+append);
  attention kernels dequantize in registers while reading (llama.cpp's
  `flash_attn_mmq/dequant` pattern, reimplemented).
- **Attention kernels:**
  - **Decode:** split-K flash decoding. Workgroup = (KV head, context split); each
    warp handles one of the 8 Q heads sharing that KV head; online softmax fp32.
    Grid ≈ 4 KV heads × 16–32 splits = 64–128 workgroups across 32 CUs; partial
    `(m, l, o)` reduced in a second kernel. LDS ≤ 16–32 KB (KV tiles 32 tokens).
    Reads per token at 16K `q8`: ~0.8 GiB → ~3.2 ms at 256 GB/s; at 128K `q8` ~6.4 GiB
    (~25 ms) — the reason low-bit KV matters for 128K.
  - **Prefill:** causal tiled flash attention with shared K/V tiles across the GQA
    group; 32 KB LDS budget → small tiles (32–64 tokens). `--chunk` bounds per-submit
    work (Windows TDR/watchdog safety, analogous to RustingStrata's attention budget).
- **Context growth:** KV allocated for `--ctx` at startup; optional growth mode later.
  **128K:** requires YaRN RoPE scaling (`factor 4.0`, `original_max_position_embeddings
  32768`) — implemented in the RoPE kernel with the Qwen3 `mscale` formula.

## 8. Kernels and quantization

All compute shaders are wave32 (32-lane) and target ≥1 workgroup per CU, vectorized
16-byte loads where alignment permits, with subgroup reductions instead of LDS where
possible.

| Kernel | Notes |
|---|---|
| `gemv_qk` variants | Q4_K, Q5_K, Q6_K, Q8_0, Q4_0 (and F16/F32 for validation). One warp per output row (or 2–4 rows/warp), 128-bit loads, dequant to fp32 + FMA, subgroup add reduce. For decode, bandwidth-bound. |
| `gemm_qk` (prefill) | Tiled M×N×K with LDS staging, fp32 accumulation. **int8 `dot4` is the primary prefill path** (`dotPacked4x8AccSatEXT`; activations quantized to int8 per token, weights dequantized to packed int8, 4 MACs/instr) — RDNA2 exposes accelerated 4×8-bit dot and M0 measured 21.5–24.4 TOPS. An fp32 tiled fallback path comes first for correctness. |
| `moe_ffn_decode` | Fused for the 8 selected experts: gate+up GEMV (2×768 from 2048), SiLU·mul, down GEMV (2048 from 768), weighted accumulate. Slot offsets/weights via push constants. One dispatch per layer. |
| `moe_ffn_prefill` (grouped) | For one expert at a time: `gate/up` GEMM for its token subset, SiLU·mul, `down` GEMM, weighted scatter-add; token index list from host grouping (a GPU histogram/prefix-sum variant is an optimization). |
| `flash_attn_decode` / `_split_k_reduce` | GQA, online softmax, fused KV dequant. |
| `flash_attn_prefill` | Causal tiled. |
| `rmsnorm`, `rope` (+YaRN), `silu_mul`, `add`/`scale`, `top8_softmax`, `embed_lookup` | Small vector ops, fused where it pays. |
| `router_topk` | 2048→128 GEMV, softmax with `norm_topk_prob`, top-8 selection, writes compact ids+weights; can be fused with `rmsnorm`. |
| `kv_quantize_append` | Fused rope+store/quant for K, store/quant for V. |
| `lm_head_gemv` | 2048×151936; Q6_K/Q4_K; writes logits; optionally fused GPU argmax/sampling later. |

**M1 status (dense bring-up).** The first GPU forward path implements the decode-side
basics: RMSNorm, per-head QK-norm, NeoX RoPE, GQA decode attention (fp32 KV placeholder,
one wave32 workgroup per query head, `1/√head_dim` scaling), Q4_K/Q6_K quantized GEMV,
SiLU-mul, residual adds, tied/untied lm_head. Validated to exact top-5/logit and greedy
token-id parity on Qwen3-0.6B against an independent numpy reference
([M1_RESULTS.md](HISTORY/milestones/M1_RESULTS.md)). M2 then replaced the fp32 KV / token-by-token prefill
with paged f16/q8 KV, tiled fp32 GEMM prefill and split-K decode, validated on
64/128/520-token prompts ([M2_RESULTS.md](HISTORY/milestones/M2_RESULTS.md)); the fp16x2-vs-fp32 and
int8-dot4 conclusions below still stand — the M2 GEMM is fp32 (≈0.33 TFLOPS effective),
so int8 dot4 remains the main prefill lever in M4.

**M0 ALU measurements** (16 384 threads): fp32 FMA **4.40 TFLOPS**; int8
`dotPacked4x8AccSatEXT` **21.5–24.4 TOPS** (≈5×); fp16x2 FMA only **2.6–3.0 TFLOPS** —
*slower* than fp32 on this driver/compiler even with 8 independent accumulators.
Consequences: prefill GEMM takes the int8-dot4 path for speed; decode GEMV is
bandwidth-bound and uses fp32 FMA after dequant; fp16 remains a storage/format choice
(KV, weights) and for correctness, never a throughput assumption. VRAM copy measured
124–132 GB/s aggregate; a read-only kernel bandwidth test lands with the first GEMV.

- **Quant formats:** implement GGUF block layouts exactly as ggml defines them
  (QK_K=256 superblocks for K-quants; Q8_0/Q4_0 block 32). Validate against CPU
  reference vectors derived from the same GGUF file.
- **Numerics:** fp32 accumulation for norms/softmax/attention, fp16 for GEMM/GEMV
  accumulation where validated. Normalization: RMSNorm in fp32. `norm_topk_prob`
  renormalizes the 8 routing weights. Gate/up SiLU in fp32 after dequant.
- **Quantization roadmap:** Q4_K/Q6_K/Q8_0/Q4_0/Q5_K in M1/M3; IQ4_XS / Q5_K_XL / IQ
  formats when needed for the common Unsloth dynamic GGUFs (M6, after ik/ggml layout
  reference).
- **Sampling** is on the CPU for v1 (logits transfer ~0.6 MB/token, ~0.1 ms): temp,
  top-k, top-p, min-p, repetition/presence/frequency penalties, seeds, stop strings;
  a GPU sampler can replace it later.

## 9. Prefill/decode dataflow summary

- **Decode:** embed token → 48 × {attention stage; host top-8; upload misses/prefetch;
  fused MoE stage} → final norm → lm_head GEMV → sample. Pipelined command buffers;
  persistent timeline values; one readback per layer.
- **Prefill:** tokenize → chunks of `C` → embed → 48 × {attention over chunk (causal,
  prior KV) + KV append; router GEMM; host grouping; streamed grouped expert GEMMs} →
  final norm → lm_head on last token(s) → sample or continue. KV writes happen once per
  chunk.
- **Prompt cache (after v1):** retain KV blocks for a prefix and skip recompute on
  matching prompts (important for chat/agents); block table already supports it.

## 10. Server, CLI, tokenizer, front end

- **Tokenizer:** byte-level BPE implemented from GGUF vocab/merges according to
  `tokenizer.ggml.model` / `pre` (Qwen3/GPT-2-style regex pre-tokenization), special
  tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`), exact parity tests against
  llama.cpp. No Python, no external tokenizer lib required (may use `regex` crate).
  **Round 66:** qwen35moe chunked layer-major batched prefill. `MoeBatch` 16-row
buffers/sets; batched attention/GDN/router + batched shared expert per layer;
per-token routed MoE with per-row byte-offset sets and double-buffered async
staging; parallel staging; batch path in prefill/prefill_with_snapshots
(snapshots at chunk boundaries). p2 read 3995 -> 2887 ms (1.38x), write
unchanged; vs llama read gap -66% -> -49%, write +187%.
**Round 65:** final verification/status (`HISTORY/STRETCH_STATUS.md`): dense MTP
1.35x; qwen35moe p2 4132.8 ms prompt/918.4 ms gen, 98 slots/layer; q4 912/912
roles; tests engine 22. Open: qwen4exp forward engine; qwen35moe batched
verify/grouped prefill.
**Round 64:** qwen4exp GDN GPU pipeline. `q4_gnorm` (sigmoid gate) +
`q35_conv`/`q35_delta`/`gemv_f32`; GPU test matches CPU `gdn_step` to 1.05e-9
(out), 0 (conv), 3.49e-10 (delta state). Real IQ4_XS/BF16 wiring + forward
engine still open.
**Round 63:** qwen35moe verify snapshot trimming. Recurrent layers' conv+delta
only (62.8 MiB) + no KV copy (-27% at pos 54, -52% at pos 1024); rollback
replays accepted prefix. MTP k4 ids exact (incl. rollback path).
**Round 62:** qwen4exp QSA full-attention step CPU reference.
`qsa_attention_step` (indexer query/pool/selection + gated GQA over selected
cells + wo); hand test passes. All qwen4exp layer types now have complete CPU
step refs; still no forward engine.
**Round 61:** qwen4exp MoE block CPU reference. `moe_step` (router top-k
softmax, routed experts, shared expert with sigmoid gate); hand tests pass.
All layer types now have CPU references; no forward engine yet.
**Round 60:** qwen35moe per-layer expert-slot strides. `layer_stride[l]` /
`layer_base[l]` replace one uniform stride; 98 slots/layer in 4055.5 MiB (was
87 in 4078.1); staged experts addressed by absolute byte offsets; p2 4076.3 ms
prompt / 945.7 ms gen (ids exact).
**Round 59:** qwen4exp QSA key-pool state CPU reference. `rope_partial`,
`qsa_query_rows`, `QsaKeyPool` (raw/pooled keys per kpool=4 block, mean ->
RMSNorm -> RoPE at first member pos, pool/tail cells); hand test passes.
Missing: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE, MTP,
wiring.
**Round 58:** qwen4exp GDN single-token CPU reference. `gdn_step` (fused
qkv+z, fused beta/alpha, conv+history, L2 norm q/k, delta rule state
[32][128][128], sigmoid-gated RMSNorm, ssm_out); hand test passes. Missing:
GDN GPU/engine, QSA key-pool/sparse attention, grouped MoE, MTP, wiring.
**Round 57:** qwen4exp QSA GPU score kernel. `qsa_score` (Q,K,MASK,O; wave32
per key; per-head subgroup dot, ReLU sum, ×1/√idx_dim + mask) matches
`qsa_indexer_scores` to 1.49e-7 at 4 heads × 128 dims. Missing: top-k/selection
GPU, key-pool state, sparse attention, GDN, grouped MoE, MTP, wiring.
**Round 56:** qwen4exp QSA indexer/selection CPU reference. `qsa_indexer_scores`
(lightning indexer: (1/sqrt(dim)) * sum_h ReLU(q_h.k), mask -> -inf),
`qsa_select_cells` (top_k/kpool pools, live member cells, kpool-1 tail,
sentinel n_kv for padded/invisible/missing, dense mask). Key-pool state, GPU
sparse attention, GDN, grouped MoE, MTP still missing.
**Round 55:** qwen4exp PLE GPU + table gather. `ple_gate`, `ple_norm_gated`,
`ple_conv_add` + `gemv_bf16` key/value + `mhc_norm` grouped norms; GPU test at
real geometry vs CPU `ple_layer`: max hidden diff 2.74e-6, history 6.23e-6.
`ple_embedding` gathers real Q8_0 table rows (136 B/row, 20.75 GiB shard2);
`inferdna2 q4 --ple-sample` hashes/gathers sample tokens. Missing: QSA/GDN/
grouped MoE/MTP/engine wiring.
**Round 54:** qwen4exp PLE CPU reference. `ple_rows` (u64 n-gram hash,
per-head vocab+offset), `ple_rows_for_tokens` (EOS/missing cut rules),
`ple_layer` (key/value, grouped RMSNorm, signed-sqrt gate, gated value
broadcast, depthwise causal conv kern 4 × dilation 3 with 9-token history,
SiLU, residual add). Hand tests for hash/EOS/conv-history; PLE GPU, QSA, GDN,
grouped MoE, MTP still missing.
**Round 53:** qwen4exp mHC GPU pipeline. `mhc_norm`/`mhc_lo`/`mhc_mixed`/
`mhc_combine` (+ `gemv_q8k0` down/up, caller barriers) implement read+combine
at hc=4/hidden=2048/rank=256; GPU test vs CPU reference passes with max diff
3.9e-7 mixed / 2.4e-7 residual. Missing: PLE/QSA/GDN/grouped MoE/MTP.
**Round 52:** qwen4exp extra IQ GPU GEMV. `extra_table_words()` packs
KSIGNS/KMASK/IQ2XXS/IQ2XS/IQ1S grids (5666 u32); `gemv_iq_extra` (W,X,O,T;
wave32/row; ty 0/1/2) computes single-token GEMV for IQ2_XXS (66 B), IQ2_XS
(74 B), IQ1_M (56 B); GPU unit test vs CPU dequant+dot passes (3 rows x 3
types, in_dim 512, 1e-4). No qwen4exp forward yet; grouped MoE/mHC/PLE/QSA/
GDN/MTP remain.
**Round 51:** qwen4exp IQ dequant primitives. Grid tables `IQ2XXS_GRID[256]`,
`IQ2XS_GRID[512]`, `IQ1S_GRID[2048]`, `KMASK_IQ2XS` from ggml-common.h
(`KSIGNS_IQ2XS` verified equal); CPU `dequantize_row` for IQ2_XXS (66 B),
IQ2_XS (74 B), IQ1_M (56 B); golden tests against ggml `dequantize_row_iq*`
are bit-exact (max diff 0.0, 256/256 values). GPU decode kernels for these
types still missing; qwen4exp forward still open.
**Round 50:** qwen4exp foundation beyond the split loader. `ModelConfig`
supports qwen4exp from `Gguf`/`GgufSet` (`Qwen4Config`: mHC 4 streams/lr256, PLE
layer [1]/ngram 3x8/U64 hash multipliers, indexer 4x128/top 2048, GDN geometry,
recurrent/compress arrays); `inferdna2 q4` validates all 912 required tensor
roles (0 missing) on Qwen4-35B-A3B GSQ (35560 MiB; PLE table [128,160003584]
Q8_0 20752 MiB; quant histogram incl. BF16:78 F32:335 IQ1_M:2 IQ2_XS:9
IQ2_XXS:11 IQ3_S:66 Q8_0:281); BF16 dequant/GEMV kernels (GPU unit test vs
CPU) + dispatch wiring; mHC `mhc_mix`/`mhc_combine` reference math + tests. No
qwen4exp forward yet (mHC/PLE/QSA/GDN/MoE/MTP kernels remain).
**Round 49:** qwen35moe native MTP (`--spec mtp`, `blk.40`): new Q3_K MoE
kernels (`moe_gate_up_silu_q3k`/`moe_down_accum_q3k`); `MtpMoe` (Q8_0
attn/shared expert, F32 router/norms, Q3_K routed experts staged top-8 per
draft ~10.8 MiB, own f32 KV, post-output-norm pending/chain hidden); MTP
catch-up in target `forward_token`; sequential exact verify with target
snapshot+pending rollback and accepted-prefix replay (snapshots disabled when
active). qwen35moe 5-tok prompt + 16 gen: baseline gen 1754.0 ms (9.1 t/s) vs
MTP k4 1815.7 ms (8.8 t/s; 16 drafted/13 accepted = 81.2%, exact ids) — parity
because verify is token-by-token; default ctx16384 fits with staged experts;
dense MTP regression exact (365.8 ms/43.7 t/s).
**Round 48:** checkpointed verify rollback. `q35_conv_ck`/`q35_delta_ck` save
16 per-token GDN state slots inside the batched verify (delta transposed vec4
checkpoint groups; `q35_delta_restore` transposes back on rollback; ~804 MiB
lazy VRAM, fallback to replay if alloc fails); `set_pos` restores slot `keep` +
pending hidden row without replay. p2 16-gen MTP gen 373.1 ms (42.9 t/s) vs
baseline 525.4 ms (30.5 t/s) = 1.41x; p2 32-gen gen 970.7 ms (33.0 t/s) vs
1085.1 ms (29.5 t/s) = 1.12x (r=10 rollback step 356.5 ms, no replay); short
8-gen 779.4 ms (was 996.3; baseline 242.2); exact ids.
**Round 47:** dense qwen35 native MTP (`--spec mtp`, greedy, `--spec-k` 1..=15,
snapshots disabled). `Mtp` (blk.32) owns a f32 KV cache + post-output-norm target
hidden `pending`/chain hidden and runs catch-up inside single/batched target
forwards; `forward_batch_logits` + `verify_drafts` compute all draft logits in
one batch; rollback (`set_pos`) restores GDN (conv/delta) and pending from
backups then replays the accepted prefix; Session drafts `[argmax(logits)]` +
MTP tokens and grows blocks to 15 on full acceptance. p2 16-gen gen 388.8 ms
(41.2 t/s) vs baseline 525.4 ms (30.5 t/s) with 16/16 accepted and exact ids;
p2 32-gen slower (1406.9 vs 1085.1 ms) due to r=10 replay (~250 ms); prompt
lookup also enabled on qwen35 via same verify path (exact, slower).
**Round 46:** batched dense qwen35 prefill. q35 GDN/attention shaders take a
trailing `count` and loop batch tokens in-workgroup (state/KV advance token by
token); `Batch` buffers + `forward_batch` batch all projections/FFN (GEMM),
RMSNorm/SiLU/add up to 16 tokens per submit, head for the last token only;
`INF_Q35_BATCH` (default 16, 0=token-by-token), chunks break at snapshot
positions. Dense p2 54-token prompt 1119.8 ms (48.2 t/s) vs 1828.7 ms (29.5 t/s)
token-by-token, identical ids/text; serve A/C/B prompt 1137/170/249 ms with
48/32 cached; qwen35moe count=1 parity exact.
**Round 45:** periodic prefix snapshots + best-snapshot `<= LCP` reuse.
`INF_SNAP_STRIDE` (default 16; 0=off) adds periodic prefix snapshots during
suffix prefill alongside prioritized assistant headers; `INF_SNAP_KEEP` (default
8, max 16) bounds retained prefix snapshots. Reuse restores the greatest
snapshot position `<= lcp` and prefills only the remainder (not exact-match
only). Serve branch prompts: dense A 54 tok 1862 ms → C (shares 48) 48 cached/6
new 193 ms → B (shares 40) 32 cached/14 new 438 ms; qwen35moe A 4916 ms → C 275
ms → B 524 ms; chat regression unchanged (0/9/34, identical 62/0, turn4 58/28).
**Round 44:** CLI help refresh (all architectures, split GGUF, draft rejection
sampling + adaptive k, qwen35moe cache env, bench spec stats, environment
knobs) + final validation matrix: qwen35 dense 8-gen exact (33.4 t/s);
qwen35moe 16-gen exact (11.9 t/s) and p2 ids exact (17.5 t/s this run); 30B IQ
greedy baseline vs draft-spec ids identical (25.6 vs 8.2 t/s; drafted 8,
accepted 3); bench `--spec prompt` reported drafted 6 / accepted 4 (66.7%);
`cargo test --workspace` passes.
**Round 43:** boundary-snapshot retention: Session keeps old assistant-header
boundary snapshots with `pos <= reuse` across full-reuse/prefix restores, merges
them with newly captured suffix boundaries (sorted, deduped, max 4). Fixes an
identical request clearing boundaries so a following chat extension reset to 0.
3-turn chat + identical turn3 + turn4: dense cached 0/9/34 → 62/0 (0 ms) →
58/28 (904 ms, previously reset to 0/86); qwen35moe 0/199/222 → 242/0 (0 ms,
76 ms gen) → 244/20 (912 ms); replies unchanged.
**Round 42:** qwen35moe cache-cap resilience: 4 GiB offset-cap reduction and
allocation-failure retry now subtract 256 MiB per step instead of halving (min 8
slots), with a requested→effective warning. 4096 MiB is the effective max (87
slots/layer); 4352/4608/5120 requests settle there, keeping p2 8-gen at
18.6–18.7 tok/s (was 15.5–16.2 at 2304/2560 after halving).
**Round 41:** split-GGUF loader `GgufSet` (inf-gguf): detects `<base>-0000i-
of-0000N.gguf` sets from `split.count`/filename, opens all shards from any shard
path, verifies split.no/count and unique tensor names, serves metadata from the
metadata shard and tensor access from the owning shard (`tensor_bytes` points
into each shard's own mmap). `inferdna2 gguf` uses GgufSet and prints the merged
model with per-shard tags. qwen4exp 2-shard model: 912 tensors / 35570.5 MiB
(shard2 21.76 GB `per_layer_token_embd`); shard1 tokenizer works. qwen4exp
inference remains pending (mHC/PLE/QSA/IQ kernels).
**Round 40:** fast hybrid state snapshots: `snap_buf` prefers host-CACHED
coherent memory (save 434→24 ms dense / ~35 ms qwen35moe, restore ~15/~20 ms);
batched region copies (`snap_read_regions`/`snap_write_regions`) pack K all
slots, V all slots, conv, delta into 4 submits instead of one per region
(in-memory layout changed accordingly); `INF_SNAP_DEBUG=1` prints `[snap]`
timings. 3-turn chat prompt: dense 444/946/900 ms (was 735/1239/1228), qwen35moe
11335/1096/938 ms (was 11730/1503/1352); same outputs and cached counts.
**Round 39:** multi-turn chat reuse via assistant-header boundary snapshots:
`assistant_header_ends` finds `<|im_start|>assistant\n` token positions;
`Runner::prefill_with_snapshots` saves hybrid state after each selected token
count during suffix prefill; Session keeps at most the last 4 boundary
snapshots (no logits) and tries end → prefill → boundary candidates. 3-turn
serve chat: dense cached 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe cached
0/199/222 (turn1 11730 ms; turn2 1503 ms for 21 new; turn3 1352 ms for 20 new).
Boundary snapshots are exact-position only; capture cost during prefill is
included in prompt time.
**Round 38:** Session keeps two hybrid state snapshots (`prefill_snapshot` at
prompt.len() with logits; `end_snapshot` at generation end with logits). Reuse
tries end first then prefill against `lcp(kv_tokens, prompt)`; a full-prompt
match skips prefill entirely and uses stored logits; extended prompts restore
the end state and prefill only the suffix. Serve: identical 5-token requests
0 ms prefill (dense 158→0 ms, qwen35moe 829→0 ms), extended 13-token 12 cached
/ 1 new (34 ms dense, 69 ms moe); qwen35moe identical requests 31.4 t/s with
warm expert cache. Exact snapshot-position matches only; two snapshots/session
in host RAM.
**Round 37:** speculative rejection sampling + adaptive draft length:
sampling.rs now exposes `build_dist/prob_of/residual_dist` and
`Sampler::{sample_dist, next_uniform}`; Session allows non-greedy `--spec draft`
(draft filtered distribution p_i; target q_i from logits before draft i; accept
min(1,q/p); residual max(0,q-p) replacement on rejection; target bonus when all
accepted) while `--spec prompt` stays greedy-only (non-greedy falls back to the
baseline loop identically). `spec_k_cur` adapts draft length (start `--spec-k`,
+1 up to 8 on full acceptance, max(1,r) on rejection; `INF_SPEC_DEBUG` k_next).
Greedy draft output remains argmax-exact; 30B+0.6B non-greedy exercised the
residual path. Spec still opt-in/slower.
**Round 36:** qwen35moe expert cache default raised to 4096 MiB (87
slots/layer = 4078.1 MiB) with allocation-halving fallback (cache_mb/=2 and
recompute cap/bytes/tab_word/expert_total on alloc failure, down to 8 slots;
>4 GiB total-offset targets also halved). p2 8-gen 426.2 ms / 18.8 tok/s (vs
463.9 ms at 3072); 16-gen 1324.9 ms / 12.1 tok/s; ids exact. Tokenizer
`rewrite_py_str_methods` generically rewrites `ident.startswith/endswith` to the
minijinja helpers, so qwen35moe's template renders natively (192-token prompt
for `hi` incl. built-in system prompt; output "Hi. What do you need?"), while
the ChatML fallback remains for unsupported chained string methods.
**Round 35:** hybrid prompt-prefix reuse via full state snapshots:
`Runner::snapshot_state/restore_state`; `Qwen35Engine`/`Qwen35MoeEngine` save
used KV prefix (per full-attention slot, `pos*kv_n` floats K+V) + conv state +
delta state under magic `Q35S`; lib.rs helpers stage through a host-visible
coherent `snap_buf` with COMPUTE→TRANSFER / TRANSFER→COMPUTE barriers. Session
stores `state_snapshot: Option<(u32, Vec<u8>)>` at the end of each generate and
restores it when snapshot position == reused prefix length; otherwise qwen35
family resets to 0. Serve test: 12 cached tokens → qwen35 prompt 34 ms vs
158 ms; qwen35moe prompt 68 ms vs 808 ms; identical outputs. Exact-position only,
no disk persistence, empty-prefix `prefill` avoided by Session's len-1 rule.
**Round 34:** qwen35moe one-submit-per-layer pipeline: submit0 = embedding +
layer-0 attention + router-0; each layer submit = miss copies + FFN(l) +
shared expert + attention(l+1) + router(l+1) (head on the last layer); 41
submits/token vs 81; only IQ tables initialized in the cache buffer (no 3 GiB
zero-fill; whole 16-gen run 5.43 s). 16-gen 1328.0 ms (12.0 tok/s, 83.0 ms/tok,
1.63x vs no-cache); p2 prompt 4500.6 ms (1.67x), gen 463.9 ms (17.2 tok/s,
1.89x); ids exact.
**Round 33:** qwen35moe per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`,
default 3072 → 65 slots/layer, ~3047 MiB): cache buffer holds
`n_layer x cap x slot_stride` expert slots + IQ tables; only misses are copied
from mmap through host staging into absolute per-layer slots; LRU replacement
per layer; cache persists across reset(). 16-gen 2159.7 → 1371.1 ms (1.57x),
~65% expert hit rate by token 19; ids unchanged. Still no transfer overlap,
grouped prefill, or MTP.
**Round 32:** qwen35moe (35B-A3B) Vulkan engine (`Qwen35MoeEngine`): 40 main
layers (30 Gated DeltaNet + 10 full attention reusing the qwen35 shaders with
n_kv=2), every layer MoE with 256 experts top-8 FFN512 (IQ2_S gate/up via new
`ty=1` branch in `moe_gate_up_silu_iq.comp`; IQ3_XXS / IQ4_XS down via
`moe_down_accum_iq.comp` + `moe_reduce_residual.comp`) and an always-on shared
expert 512 (Q6_K/Q8_0) gated by `sigmoid(ffn_gate_inp_shexp . xn)` (new
`q35_shexp_add.comp`). Bring-up design: mmap'd host data + 2036 MiB resident
VRAM weights + per-layer ~9.4 MiB expert slot uploaded from a host staging
buffer (no cross-token expert cache / overlap / CPU-share; token-by-token
prompt; 2 submits/layer + router readback). MTP `blk.40` skipped; prefix reuse
off; `--spec` rejected. Qwen35moe 16-gen exact vs llama (110–135 ms/token).
**Round 31:** qwen35 dense now has a Vulkan hybrid engine (`Qwen35Engine`):
new q35_qprep/kprep/vstore/attn/conv/delta/gnorm shaders; Gated DeltaNet layers
(conv state 32x8192x3, delta state 32x32x128x128) + full attention every 4th
layer (joint Q+gate per head, q/k RMSNorm 256, partial NEOX RoPE 64 dims, GQA
16/4x256, two-pass f32-KV decode attention, sigmoid gate); other projections/
FFN reuse generic gemv/rmsnorm/silu/add kernels. Token-by-token only (prompt
tokens run through decode step); no MTP/qwen35moe yet; f32 KV cache; prefix
reuse disabled; `--spec` rejected. Default for arch qwen35 (CPU fallback via
`INF_QWEN35_CPU=1`). Qwen3.5-4B ~30 ms/token; exact 8-gen ids vs llama/CPU.
**Round 30:** qwen35 dense has a CPU fallback backend (`Qwen35Cpu` in
`inferdna2-engine`; `Runner::Qwen35Cpu`; selected by `Session::open` for arch
`qwen35`). `run`/`chat`/`bench`/`serve` work on Qwen3.5-4B at ~2.4 s/token
(16 GiB f32 weights, f32 state, `--kv` ignored, `--spec` rejected, MTP skipped,
no Vulkan hybrid kernels yet). `inferdna2-qwen35-ref` wraps the same type.
**Round 29:** project and CLI binary renamed `inf` → `inferdna2`; workspace
crates `inferdna2-*` (the `crates/inf-gguf` directory keeps its historical path
while its package is `inferdna2-gguf`); qwen35 reference tool
`inferdna2-qwen35-ref`; internal debug env vars keep the legacy `INF_*` prefix.
**Round 28:** a CPU reference for `qwen35` (`crates/inferdna2-cli/src/bin/
inferdna2-qwen35-ref.rs`) validates the hybrid math against llama.cpp (exact 8-gen match
on Qwen3.5-4B) before the Vulkan port; found/fixed `inferdna2-gguf` `dequant_q6_k`
(second 128-half must use `scales[8..16]`). qwen35 hybrid GPU engine is still
pending (full attention with head_dim 256 + partial RoPE + sigmoid gate, Gated
DeltaNet, MTP); qwen35moe adds IQ2_S MoE.
**Round 27:** IQ4_XS `scales_l` is 4 bytes (2 x 4-bit scales/byte); the GPU
decode down kernel (`moe_down_accum_iq`) and grouped prefill kernel
(`gemm_iq4xs_n64`) had read it as one word and shifted by `4*(ib&1)`, using only
byte 0 for all 8 subblocks. Both now use per-byte `scales_l[ib/2]`, matching
`gemv_iq`, ggml and the CPU kernel; ERNIE p2 raw 16-gen now matches llama
exactly (previously diverged at token 3), numeric/code prompts match too.
**Round 26:** `tokenizer.ggml.pre=qwen35|qwen4` uses the Qwen35 pre-tokenizer
(explicit-case contractions, Unicode marks in words, digit-by-digit numbers;
ids match llama-tokenize on Qwen3.5-4B, qwen35moe and Qwen4 shard 1). Qwen4
split shards and qwen35/qwen35moe tensor layouts are inspected by `inferdna2 gguf`;
no qwen35/qwen4exp engine support yet (Gated DeltaNet/conv/state, full
attention head_dim 256 + partial RoPE, IQ2_S MoE, MTP; see M6_ROUNDS 2.30).
**Round 23:** also `tokenizer.ggml.model=llama` SentencePiece
  (`inferdna2-tokenizer/src/spm.rs`): scores, highest-score bigram merge (ties smaller
  left), specials/user-defined (type 4, incl. digits)/byte tokens (`<0xXX>` type 6),
  `add_bos_token` (default true), `add_space_prefix` (default true), prepend U+2581
  per raw fragment; decode suppresses control/unknown/unused and expands bytes.
  Exact parity vs llama-tokenize on ERNIE-4.5 chat prompt (38 ids).
- **Chat template (implemented):** `Tokenizer::render_chat` renders GGUF
  `tokenizer.chat_template` with `minijinja` (context: `messages` with role/content,
  `add_generation_prompt=true`, `enable_thinking`, `tools=[]`, `bos_token`/`eos_token`),
  falling back to the built-in Qwen3 ChatML formatter if the GGUF has no template.
  **Round 23:** for ERNIE templates, Python-style `.startswith`/`.endswith`
  guards are rewritten to minijinja functions (`startswith(s,p)`, `endswith(s,p)`);
  the `system_settings`/`tools` branches render with the same context.
  Qwen3 thinking toggle (`enable_thinking`) is exposed via CLI/API (`--think`, request
  `enable_thinking`, or `chat_template_kwargs.enable_thinking`); stop token `<|im_end|>`
  (EOS) ends the turn. Verified think off/on and multi-turn assistant history
  (assistant turns render `<|im_start|>assistant\n{content}<|im_end|>\n`; with
  `enable_thinking=true` the generation prompt is `<|im_start|>assistant\n`, letting the
  model emit ` thinking` itself, matching the GGUF template).
- **Server (`inferdna2-serve`, implemented without axum/tokio):** `std::net::TcpListener`,
  thread per connection, one engine-owning worker thread consuming jobs from an mpsc
  queue (single-flight; queued requests wait in FIFO order). Endpoints `/health`,
  `/v1/models` (GGUF stems in the model's directory + loaded model), `/v1/chat/completions`
  (SSE streaming + non-stream), `/v1/completions` (SSE streaming + non-stream),
  and diagnostics `/slots` (snapshot pool + counters, JSON) / `/metrics`
  (Prometheus text; last published worker state, no queue round-trip); `usage`
  with prompt/completion token counts; `logprobs`/`top_logprobs` non-streaming
  and **streaming since round 132** (raw-logit log-softmax; chat content entries
  / completions tokens+token_logprobs+top_logprobs per chunk via `StreamText`
  buffering one entry per generated token; shared entry builders with the
  non-stream path); constrained JSON
  object mode (`response_format: json_object`; `json_grammar.rs` byte FSM +
  per-state allowed-token cache masks logits before sampling; EOS/EOT only after
  the root object closes; streaming supported); round-129 schema mode compiles
  `json_schema` subset to an order-preserving byte NFA (required/optional
  props, types, enums, arrays, minItems/maxItems; **round 132:** scalar
  `const`, `minLength`/`maxLength` in Unicode code points, exact-decimal
  `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` (numeric + draft-04
  boolean), `minProperties`/`maxProperties`, exact prefix-reachability pruning)
  sharing the same allowed-token mask cache; OpenAI `tools`/`tool_choice`
  pass-through to the GGUF template, tool-message history, and non-streaming
  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`
  (round 126; **round-131 incremental streaming**: prose `delta.content` as
  generated, Qwen3 JSON start chunk when `"name"` parses + canonical argument
  fragments at argument/top-level close, Qwen4 XML each call at `</tool_call>`
  close, lazy role chunk, malformed raw-content fallback; round-129 prose
  outside blocks kept as `content`); SSE
  `data:` chunks + `data: [DONE]`; **assistant token-id history (round 131,
  `history.rs`):** plain assistant history before the last user is rewritten to
  PUA sentinels, the template is rendered, and `Tokenizer::encode_with_overrides`
  splices recorded generated content ids back (qwen3*/qwen35*/qwen4exp/
  ernie4_5-moe only; `INF_TOKEN_HISTORY` cap 64, 0 disables; helps only when
  generated ids differ from re-tokenizing the text — live delta 0 on canonical
  generations, +23 cached on a forced non-canonical Qwen4 turn); sampling
  and stop options (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`,
  `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `stop_token_ids`,
  `max_tokens`, `stream`, `n` (1..=8 non-streaming choices, round 130));
  `Connection: close` per response; 400/404 JSON errors. v1 limits: single loaded model
  (no hot-swap), no keep-alive/chunked encoding, no client-disconnect cancellation
  (a dropped client's worker still finishes its token loop), `n=1`, no arbitrary JSON Schema beyond the documented subset (only
  `json_object`/`text` or schema subset), streaming tool JSON args arrive at
  argument/top-level close (XML at block close), first prose piece's leading
  whitespace kept raw. Sampling also accepts `logit_bias` (added to
  raw logits before logprobs/masking/sampling; baseline loop only, rejected with
  speculation).
- **Round-133 engine/serving additions:** Qwen4 batch **QSA fast path**
  (device-local `qsa_in` rows, batched wq/wo, per-row BF16 GEMVs + attention
  output sets; 2058 45.0→41.5 s −7.8 %, 4096 96.9→86.9 s −10.3 %, snapshots
  PASS); femto **GPU default for CLI/serve** + **upload-overlap** double
  buffer (`HOST_CACHED` staging, async transfer ∥ host memcpy; Hello16
  144.8→120.9 ms/tok −16.3 %) + full replay for non-rewindable state
  (`cached_tokens=0`); Muse **packed Q4_K DFlash draft** (2.5 GiB RAM, draft
  −22 %, 16-gen −8.2 %); Qwen35-MoE **MTP rollback-position fix** (`self.pos =
  vs.base` before replay; batched verify reverted negative); serving **n>1
  streaming** (per-choice chunks + final usage), **tool_choice enforcement**
  (`required`/named, 3 attempts, Qwen3/Qwen4), **echo** (completions text;
  echo+logprobs 400), Qwen4 tool-call token history, JSON Schema
  **pattern/format/multipleOf/uniqueItems/oneOf/anyOf/allOf/not** +
  **32-byte leading-whitespace guard**, and streaming-logprobs/tool-stream
  paths unchanged.
- **Round-134 additions (Tier 1):** Muse **GPU verify default-on** with
  auto gate (`start>=32`) + near-tie fallback (margin 0.5) and rollback-journal
  CPU replay (p2 DFlash n16 gen −10.8 %/verify −14.7 %, 19/19 exact; short
  prompts CPU baseline); completions **`echo`+`logprobs` prompt-position
  logprobs** via token-by-token replay (first prompt token null; generated
  logprobs self-consistent, greedy/top-1 equal; max Δ 0.036 Qwen3 / 0.002
  Qwen4); **Qwen3/Qwen3-MoE think-turn raw full-turn history** (ON cached 168
  vs OFF 22; Qwen4 effort-high/Qwen3.5 excluded by template evidence); JSON
  Schema **object/array `anyOf`/`oneOf`/`allOf`**, regex **`\p{...}`/`\b`**
  (Unicode 16 via regex-syntax), UTF-8 pending-range fix, `not` object/array
  + sibling combinator soundness 400s; donor snapshot sharing measured not
  worth it (restore 14.8 ms / 4.4 % wall); femto 64-gen/pool 4096 validation
  (4096 unsafe; 3584 0 evictions no gain; keep 3072); Qwen35-MoE batched MTP
  retry negative (+7.6 % aggregate; patch saved, default sequential).
- **CLI (`inferdna2-cli`, implemented):**
  - `inferdna2 info` — device/features/queues/heap; `inferdna2 m0` — M0 microbenchmarks.
  - `inferdna2 gguf <model>` / `inferdna2 tok <model> <text...> [--chat] [--think]`.
  - `inferdna2 run <model> [--prompt TEXT] [--prompt-ids a,b] [--ids-file F] [--max-new N]
    [--raw] [--think] [--ctx N] [--kv q8|f16|q4] [--chunk N] [--moe-chunk N]
    [--expert-cache-mib N]
    [--yarn-factor F] [--yarn-orig-max N] [--yarn-beta-fast F] [--yarn-beta-slow F]
    [--yarn-mscale F] [--no-yarn] [--profile path] [sampling flags] [--stop STR]
    [--dump-logits] [--token-ids]`.
  - `inferdna2 chat <model> [--max-new N] [--think] [sampling flags] [--stop STR]` —
    multi-turn REPL streaming tokens; `/exit` `/quit` `/clear` `/think`; resets KV and
    re-prefills the full rendered conversation each turn (no KV reuse yet).
  - `inferdna2 bench <model> [--prompt TEXT]... [--max-new N] [--runs N] [--raw|--chat]
    [--json] [sampling flags]` — table of prompt/gen tokens, prefill tok/s + ms, gen
    tok/s, ms/token, MoE hit %, MB/token; overall row; JSON for harnesses. `inferdna2 profile`
    is an alias of `bench`.
  - `inferdna2 calibrate <model> [--out path] [--max-new N] [--prompt TEXT]...
    [--prompts-file F]` — raw greedy prompts, collects per-layer expert counts; writes
    `<model>.profile.json` (counts + full hot order per layer), auto-loaded at Session
    open and applied as LRU eviction protection for the top `slots_per_layer` experts
    per layer.
  - `inferdna2 serve <model> [--host 127.0.0.1] [--port 8080] [--model-id ID]
    [--max-tokens N] [--think] [--quiet] [model flags]`.

## 11. Calibration and adaptivity

- **Offline profile (implemented):** `inferdna2 calibrate` runs prompts through the model
  (greedy, raw) and records expert selection counts per layer (`--out`, default
  `<model>.profile.json`; 8 built-in prompts or `--prompt`/`--prompts-file`). The
  profile JSON stores model name/size/arch, `n_layers`, `n_experts`, `counts` and
  `hot` (all experts sorted hottest-first per layer). At Session open the profile is
  auto-loaded from `<model>.profile.json` (or `--profile path`); it is validated on
  `n_layers`/`n_experts` (not a full file hash). Eviction protects the top
  `slots_per_layer` hot experts once resident while any non-protected expert is
  resident. **Preload (M6 round 1):** at Session open with a profile, the top
  `slots_per_layer` hot experts per layer are copied into slots once (3.5–4 GiB
  when 29 slots fit; 1.0 GiB at 8 slots/layer; logged separately, not in per-token
  stats). **Measured (prompt B, 32 gen):** hit **78.9 %** with profile+preload vs
  76.1 % idle baseline, uploaded **221.5** vs **253.6 MB/tok** (−12.6 % DMA). The
  earlier no-preload run (75.8 % vs 76.1 %) showed no gain at 29 slots/layer; the
  gain comes from starting decode with the hot set resident. Prefetch/online
  adaptation remain deferred.
- **Online adaptation (deferred):** routing counts update during serving; a background
  thread may swap pinned/dynamic experts between requests (never mid-command; slots in
  use are pinned by timeline values).
- **Auto-fit (partially implemented):** slot allocation pre-caps from
  `VK_EXT_memory_budget` and retries downward until buffers fit (128K q4 run fits at
  16 slots/layer); `--chunk`/prefetch tuning from profile + PCIe benchmark remains
  optimization-pass work.

## 12. Performance model and targets

> **Measured revisions (M3/M4/M6, RX 6600M `gfx1032`, 16K ctx):** **round 25
> (CPU-share):** `--cpu-share 4` on Qwen3-30B Q4_K_M (ctx4096 q8, 24 slots,
> 64-gen) cuts decode **91.6 -> 62.7 ms/tok (1.46x)**, upload 24507 -> 18991 MB
> (-22.5 %), greedy ids identical; default policy takes one miss per layer with
> >=2 misses (all-miss CPU is slower: CPU 0.67 ms/expert vs 0.42 ms upload).
> Auto-disables on IQ-only models (ERNIE/30B IQ) until IQ CPU kernels exist.
> **round 24
> (spec v1 + Stage-0 spikes):** speculative decoding v1 (prompt lookup + dense
> draft; greedy-exact, draft KV rollback) is correct but slower than baseline
> (30B IQ p2 64-gen draft k=4 13.8 vs 30.7 t/s, accepted 50/55; dense 0.6B 32-gen
> prompt lookup 92.0 vs 146.2 t/s; ERNIE 24-gen prompt lookup 11.7 vs 25.4 t/s)
> because small-m verification is 2x slower per token than decode; default off.
> Bench matrix (ctx4096 f16, 3 runs): 30B IQ p2/p8 warm medians 750/1324 ms
> prefill (73.3/163.9 t/s) and 30.2/30.4 t/s gen (33.1/32.9 ms); ERNIE (no
> profile) 1077/1624 ms (52.0/134.2 t/s) and 18.0/16.8 t/s (55.6/59.5 ms), hit
> 66.2 %, upload 216-255 MB per generated token (prefill included) - upload
> bound. Bench hygiene: run 0 cold for expert cache; table MB/tok includes
> prompt bytes. CPU Q4_K GEMV spike: one-thread AVX2 1.5x slower than 6.9 GB/s
> upload; batched 16/8 experts with 4-8 amortized threads 0.36-0.44x upload
> time -> CPU-share positive only with a persistent multi-thread pool (not
> wired; needs IQ/Q6_K kernels and exposed-stall measurement).
> **round 23
> (IQ prefill/profile + ERNIE-4.5-MoE):** 16x64 word-load IQ GEMMs
> (`gemm_iq_n64` + specialized IQ3_XXS/IQ3_S/IQ2_S; `gemm_q5k_n64`;
> `gemm_q8_0_n64`), sequential grouped IQ path fix, and a calibrated IQ3_XXS
> profile (8 prompts, 47,232 selections, 5 s) cut 30B p2/p8/p16 prefill to
> **785 / 1367 / 2106 ms (70.1 / 158.7 / 205.6 t/s)** (hits 73.7/58.4/50.3 %;
> ids unchanged); 64-gen p2/p8 26.7/28.0 t/s (37.5/35.7 ms, hits 80.7/64.1 %);
> same-window llama 30B IQ p2 64-gen 4532 ms prompt + 8307 ms gen -> **5.65x /
> 3.52x** (GPU window ~1.3x slower than round 21; Q4_K_M p2 64-gen 16.9 vs 22.3
> t/s); IQ prefill now at/above Q4_K_M in the same window. ERNIE-4.5-21B
> (8.89 GB, `ernie4_5-moe`, layer 0 dense IQ4_XS, 27 MoE layers 64 experts top-6
> + shared expert, router bias, tied output, NORM RoPE) with IQ4_XS (136 B/256) /
> IQ4_NL (18 B/32) and SentencePiece: deterministic greedy prompts match llama
> token-for-token (token + grouped paths); chat prompt 38 tokens 128-gen 895 ms
> prefill (42.4 t/s) + 6844 ms (18.7 t/s, 53.5 ms) vs llama 7.21 / 7.67 t/s
> (**5.9x / 2.44x**, ctx 4096 + profile; 5.2x / 2.07x default 16K ctx).
> **round 22
> (IQ3_XXS family, separate models, --kv f16):** IQ3_XXS/IQ3_S/IQ2_S grid/sign
> decode + Q5_K/Q8_0 kernels across dense GEMV/GEMM/dequant and MoE (experts,
> attn, embed, head); tables from ggml-common.h appended to weight/slot buffers.
> Qwen3-0.6B IQ3_XXS ids exact vs llama (5.6x prefill, 1.17x decode); 30B-A3B
> IQ3_XXS ids exact on 5-token and p2-p16 prompts; prefill 44.1-126.5 t/s vs
> eager llama 9.66-44.84 (2.82-4.56x), 8-gen decode 32.6-36.0 t/s vs 6.12-6.31
> (5.2-5.8x), 64-gen 30.3-32.2 t/s vs 8.59-8.61 (3.5-3.7x; llama 12 GB model
> partly on CPU). IQ prefill kernels are byte-load 16x32 (slower than Q4_K_M);
> 64-gen IQ decode faster than Q4_K_M (30-32 vs 22-23 t/s). **Round 21
> (8-token grouped fallback word loads; pass complete):** groups count <12 also
> use word qs + 3-word scales (ids identical; warm stats shift <=0.05% from FMA
> contraction): p2 **831/718 ms (66.2-76.6 t/s)**, p4 **994/996 ms (109.6-109.8)**,
> p8 **1364 ms (159.1)**, p16 **1832 ms (236.4)**; bench overall prefill 92.7
> t/s, gen 26.31 t/s; prompt B 676.5 ms / 24.2 t/s; dense 17.4 ms / 4.2 ms.
> Final vs eager llama: prefill **2.08-2.40x / 2.00-2.01x / 1.63x / 1.38x**,
> decode 2.5-3.1x (8-gen); cold matrix 98/154/232/256 t/s. Gains small -> pass
> complete; remaining ideas in M6_ROUNDS §5. **Round 20
> (word-load prefill GEMMs + 4-row GEMV):** prefill qs are read as words (8 per
> Q4_K j-span, 5-word windows for Q6_K) and scales/mins from 3 words; prefill
> Q4_K/Q6_K GEMMs no longer byte-load every weight byte (8-16x fewer weight-load
> instructions; bitwise identical): p16 prefill **1841 ms (235.2 t/s)**, p8
> **1375 ms (157.8)**, p4 1022 ms (106.9), p2 850/755 ms (64.7-72.8); p8 8-gen
> decode 35.9 ms (27.8 t/s), p16 38.2 ms (26.2); prompt B 676.5 ms / 24.0 t/s;
> 64-gen p2 22.3 / p8 23.4 t/s. Eager -lm none llama same window 31.90/54.73/
> 97.80/171.16 prefill, 9.42/9.31/9.25/8.89 decode -> our **2.03-2.28x / 1.95x /
> 1.61x / 1.37x** prefill, **2.5-3.1x** decode. Round 19: 4-row/WG Q4_K GEMV
> (~1 % decode, bitwise). Round 18: preload tick/preload-count negative; decode
> breakdown FFN GEMVs 4.4 / qkv 8.8 / head 3.0 ms of 37.2. **Round 17
> (decode hot-protect cap + 2-row Q6_K down):** decode long-gen is miss-upload
> bound (FFN GEMVs ~4.5 ms/tok; host ~0.3). Protect only top max(2, slots/8)=4
> hot experts/layer (was all 37 -> every miss evicted hot): p8 64-gen 50.8 ->
> **44.6 ms/tok (22.4 t/s)**, upload 16312 -> 13664 MB; p2 64-gen 56.2 -> **46.5
> ms (21.5 t/s)**, upload 17456 -> 13276 MB (-24%); prompt B 32-gen 21.4 -> 23.1
> t/s (prefill 650->699 ms tradeoff); bench overall gen 23.92 -> **24.85 t/s**;
> 8-gen unchanged (p8 26.6 t/s, p16 25.2-25.3); 128K q4 unchanged (73-74 ms/tok).
> 2-row/WG Q6_K down (24/32 lanes vs 12/32) ~1.5% at 64-gen, neutral short; kept
> on. llama -n64 eager: 63.3-63.6 ms/tok (15.7-15.8 t/s) vs ours 44.6-46.5
> (1.36-1.42x); equal-n=-n8 ratios 2.5-3.3x. INF_MOE_PROTECT,
> INF_MOE_DOWN2R. **Round 16
> (cold length matrix / stop):** fresh-process p2×2/4/8/16 (108/216/432/864 tokens)
> prefill **93.0 / 141.0 / 201.9 / 217.0 t/s**, decode **24.7 / 26.3 / 26.8 / 25.8
> t/s**; eager -lm none llama same window 54.62 / 95.67 / 168.15 / 150.51 and
> 9.33 / 9.54 / 8.94 / 7.25 → **1.70× / 1.47× / 1.20× / 1.44×** prefill, **2.65× /
> 2.76× / 3.00× / 3.56×** decode; ids identical. Decode sync/overlap each ~0.7
> ms/tok (low return); IQ3_XXS deferred (local models are qwen35moe/ernie4_5-moe/
> split with 8–10 quant types; block 98 B/256). Pass complete; remaining levers in
> M6_ROUNDS §5. **Round 15
> (expert-cache default 5632 MiB):** 36–37 slots/layer (was 32): p8 prefill 1577 →
> **1514 ms (143.3 t/s)**, decode 42.8 → **38.1 ms (26.2 t/s)**, hit 52.8 %, 6569
> MB; p16 prefill 2178 → **2132 ms (202.9–203.2 t/s)**, decode 44.6 → **40.1 ms
> (25.0 t/s)**, hit 45.6 %, 6610 MB; p4 1169→1115 ms / 25.9 t/s; p2 bench gen
> 20.2 → **22.1–22.9 t/s**, prefill 940/862 → 899/807 ms; overall bench gen 23.92
> t/s; prompt B 641 ms / 21.4 t/s. Q6 16×64 grouped tile negative (opt-in only);
> chunk 384 worse on p16 → 512 kept; 128K q4 auto-fits 18 slots (16.6–21.1 t/s).
> Eager `-lm none` llama same window 31.71/54.93/95.49/166.78, decode
> 8.91/8.98/7.97/7.97 → our prefill **1.93–2.15× / 1.77–1.78× / 1.50× / 1.22×**,
> decode **2.5–2.6× / 2.8–2.9× / 3.3× / 3.1×**. **Round 14
> (16×64 Q4_K grouped FFN tile):** p16 prefill **2178 ms (198.8 t/s; round-13
> 2229/194.2)**, p8 **1577 ms (137.6; 1593–1595/136.1)**, p4 1174–1184, p2
> 944/862; decode unchanged (p8 42.9, p16 44.5 ms); ids + warm stats identical
> (bitwise). Eager `-lm none` llama same window: 31.86/54.23/94.89/166.04 tok/s,
> decode 8.90/8.68/7.88/7.43 → our prefill **1.83–2.0× / 1.70–1.71× / 1.45× /
> 1.20×**, decode **2.3× / 2.6× / 2.9–3.0× / 3.0×**. **Round 13
> (16×64 Q4_K projection tile):** p16 prefill **2229–2231 ms (194.1–194.3 t/s;
> round-12 2337–2343/184.8–185.3)**, p8 **1593–1595 ms (136.0–136.2; 1641–1684)**,
> p4 1169–1179, p2 940/859 ms; decode unchanged (p8 42.8–43.1, p16 44.8–45.1 ms),
> ids + warm stats identical (bitwise). Eager `-lm none` llama same window:
> 31.86/54.23/94.89/166.04 tok/s, decode 8.90/8.68/7.88/7.43 → our prefill
> **1.84–2.0× / 1.70–1.72× / 1.43× / 1.17×**, decode **2.3× / 2.6× / 2.9–3.0× /
> 3.0×**. **Round 12
> (GQA-shared q8 prefill attention):** p16 prefill **2337–2343 ms (184.8–185.3
> t/s; round-11 2507/172.7, round-10 2653/163.2)**; p8 1641–1684 (128.9–132.2;
> 1690/128.4); p4 1194–1211, p2 951/869 ms; attn_prefill 242 → ~97 ms at p16,
> 66 → ~40 ms at p8; decode unchanged (p8 42.7–43.6 ms, p16 45.1–45.2 ms);
> ids identical, 0.2 % warm-cache stat shift (FP reassociation). Eager `-lm none`
> llama same window: prefill 31.62 / 54.57 / 95.13 / 166.29 tok/s, decode 8.40 /
> 8.97 / 7.90 / 7.87 → our prefill **1.83–2.0× / 1.65–1.67× / 1.36–1.39× /
> 1.11–1.12×**, decode **2.3× / 2.5–2.6× / 2.9–3.0× / 2.8×**. **Round 11
> (16-token grouped FFN tiles):** p16 prefill 2507 ms (172.7 t/s; round-10 2653
> / 163.2), p8 1690 (128.4; 1736 / 125.0), p4 1202–1214, p2 879–957 ms; decode
> unchanged (p8 42.8 ms / 23.4 t/s, p16 44.7–44.9 / 22.4); ids and warm cache
> stats identical (hit 77.0 %, 23524.9 MB). Eager `-lm none` llama same window:
> prefill 31.51 / 55.10 / 95.50 / 166.99 tok/s → ours **1.8–2.0× / 1.65× / 1.34×
> / 1.03×** (ahead at all four); decode llama 9.09 / 8.73 / 7.89 / 8.01 → ours
> **2.2× / 2.6× / 3.0× / 2.8×**. **Round 10
> (device-coherent router polling + baseline correction):** our idle-window
> prefill 57.5–62.4 / 89.4 / 125.0 / 163.2 tok/s at 55/109/217/433 tokens and
> decode 20.3 / 23.4 / 23.4 / 22.4 tok/s (42.8–49.4 ms/tok; prompt B 19.5 t/s /
> 51.2 ms); dense 0.6B prefill ~1050 tok/s, decode 228 t/s. Fair baseline,
> eager `-lm none` llama.cpp b13413: prefill 31.90 / 54.49 / 95.34 / 166.93 tok/s
> → **1.8–2.0× / 1.64× / 1.31× / 0.98×**; decode 9.25 / 9.08 / 7.89 / 7.99 →
> **2.2–3.0×**. Default-mmap llama prompt eval (11.72 / 20.54 / 37.66 / 66.34 t/s)
> includes ~4.8–5.0 s lazy first-touch; the pre-round-10 "vs llama" columns in
> this section compared against that mode and are one-shot CLI ratios, not steady
> state. Round 9
> (value-based final resident set in overlap prefill; [M6_ROUNDS.md](HISTORY/M6_ROUNDS.md)
> §2.12): prefill **57–62 / 89 / 125 tok/s** (55/109/217 tok) and **162 tok/s** at
> 433 tok vs llama.cpp same window 11.69 / 20.50 / 37.44 (4.9–5.3× / 4.4× / 3.3×);
> decode **19.0–22.7 tok/s (44–53 ms/tok)** vs llama.cpp 8.75 / 8.82 / 7.94
> (2.3× / 2.6× / 2.9×; prompt B 19.0 / 52.7 ms, p8 22.7 / 44.0, p4 22.7, p2 19.8,
> p16 21.9); dense 0.6B decode 228 tok/s (was 224 after round 8, 107 before).
> Warm `bench --runs 2` run 1 matches run 0 decode (p2 19.97 vs 19.82 t/s; p4
> 22.21 vs 22.73) and keeps faster prefill (882 vs 957 ms); bytes p8 8301 → 7339
> MB, p2 843 → 751 cold / 669 warm MB/tok. Cumulative decode round 6 → 9: prompt B
> 73.3 → 52.7 ms (+39 % t/s), p8 79.0 → 44.0 (+80 %), p2 80.9 → 50.4 (+61 %), p4
> 88.6 → 44.0 (+101 %), p16 81.6 → 45.6 (+79 %), dense 9.4 → 4.4 ms (107 → 228 t/s).
> 128K q4 tight slots: 16 slots/layer, prompt 1128 ms (48.8 t/s), decode 47.5 ms
> (21.1 t/s). Round 8 (q6_k
> word-load reuse in `gemv_q6_k` + `moe_down_accum_q6k`, [M6_ROUNDS.md](HISTORY/M6_ROUNDS.md)
> §2.11): prefill unchanged at **56–63 / 92 / 124 tok/s** (55/109/217 tok) and
> **159 tok/s** at 433 tok (llama.cpp same window 11.63 / 20.44 / 37.12 → 4.8–5.4×
> / 4.5× / 3.3×); decode **13.8–18.8 tok/s (53–73 ms/tok)** vs llama.cpp 7.6–8.8
> (1.6–2.2×; prompt B 32-gen 18.8 t/s / 53.2 ms, p8 16.0 / 62.4 ms, p2 15.4, p4
> 13.8, p16 14.7); dense 0.6B decode 224 tok/s (was 186 at round 7, 107 before).
> Cumulative decode round 6 → 8: prompt B 73.3 → 53.2 ms (+38 % t/s), p8 79.0 →
> 62.4 (+27 %), dense 9.4 → 4.5 ms (107 → 224 t/s). Other round-7/8 state: round-6
> profile after load work: attention+router ≈6–8 ms (qkv 2.5, o 1.9, norms/router
> ≈1.5, rope+attn ≈0.5; was ~22); FFN+copies 33–51 ms serialized in prof mode;
> missed-expert DMA 128–236 MB/tok ≈18–34 ms (largest serial decode cost; ~80–88 %
> hit). Grouped FFN 2×2 reverted (9–17 % slower on occupancy); coalesced-lane
> gate_up neutral. Round 6 (dense GEMM 2×2 + decode overlap + cache 4608/cap
> removal + chunk 512): prefill **56–63 / 92 / 123 tok/s** vs llama.cpp 11.71 /
> 20.43 / 37.27 (4.8–5.3× / 4.5× / 3.3×; old token path 9.4–9.6 → 5.9–13.1×) and
> **160.5 tok/s** on 433 tokens; dense 0.6B p2 1063 tok/s; decode 12.4–13.6 tok/s
> (1.4–1.6×). Cache 4608 default → 31–32 slots/layer, hit 46.7–47.7 %, p8 bytes
> 8300–8411 MB; p16 7852 MB total (18.0 MB/tok). Warm bench run 1: prefill faster
> (p2 880 vs 975 ms) but decode slower. Remaining: missed-DMA/warm-cache
> composition, cold bytes, long-chunk FFN alternatives (4-row tail/int8-dot4)/
> attention tiling/GQA/chunk tuning, sync/poll, speculative. Profilers:
> `INF_MOE_PROF`, `INF_MOE_PROF_ATTN`, `INF_MOE_PROF_DECODE`; `INF_MOE_OVERLAP=0`,
> `INF_MOE_DECODE_OV=0` sequential. Round 5 (transfer-queue DMA overlap +
> cached-first): **54–58 / 86 / 118 tok/s** vs llama.cpp 11.7 / 20.4 / 37.0
> (4.6–5.0× / 4.2× / 3.2×); p8 2213 → 1835 ms sequential→overlap; decode 10.7–14.4
> tok/s (1.4–1.9×). Idle M3 baseline:
> decode **13.1 tok/s** at 76 % hit rate / 253 MB/token, 5.73 GiB VRAM; llama.cpp
> b13413 best on this box 11.8–12.1 tok/s decode. **Optimization round 1**
> ([M6_ROUNDS.md](HISTORY/M6_ROUNDS.md), measured while a game shared the GPU — contended
> PCIe upload 5.3–5.8 GB/s): grouped/chunked prefill + hot preload gives prompt-eval
> 29.9 / 40.5 / 53.4 tok/s on 55 / 109 / 217-token prompts vs llama.cpp
> 11.1 / 19.4 / 35.5 (1.5–2.7× faster; 3–6× over the old token-by-token 9.4–9.6);
> decode 10.1–13.3 tok/s vs llama.cpp 7.1–7.9 in the same window (1.4–1.9× faster);
> 13-token prompt still token path 11.0 vs llama 14.7 tok/s. The absolute targets
> below (400–900 tok/s prefill) remain far away for both engines on this box:
> grouped GEMM is ~330–380 GFLOPS effective (scalar per-thread dequant), DMA upload
> is ~40 % of prefill, and 4K–16K prompt attention is still O(T²) per head with GQA
> re-reads — that is the rest of the optimization-pass work (faster GEMM/int8-dot4,
> DMA/compute overlap, tiled attention). 128K q4 runs (8 slots/layer under the
> game's 1.1 GiB VRAM, 16 idle); long-position attention cost was not measured.
> **M6 round 2:** prompt-prefix KV cache implemented (§6.4) — repeat server request
> 44/45 tokens cached (22 ms prompt vs 120 ms cold); 30B chat turn 2 reused 14 of 53
> tokens and re-prefilled the previous answer + new turn canonically; dense
> prefix-resumed output byte-identical to cold. Remaining big levers unchanged:
> faster GEMM/int8-dot4, DMA/compute overlap, speculative n-gram verification,
> decode round-trips/GQA sharing.

Constants for Qwen3-30B-A3B Q4_K_M: active expert bytes/token `A = 48 × 8 × 2.86 MB =
1.10 GB`; **M0-measured PCIe copy bandwidth `B = 6.93 GB/s`** (upload; 7.15 GB/s
download; flat from 1 MiB to 256 MiB; the link reports Gen4 x16 but effective is
~7 GB/s); hit rate `h`; fixed per-token time `F ≈ 10–15 ms` (16K attention over
0.86 GB of `q8_0` KV at 124–132 GB/s copy-engine bandwidth; resident attention +
lm_head weight reads; ~1.7 ms sync; partially overlapped). `T ≈ (1−h)·A/B + F`.

| hit rate h | expert bytes/token | PCIe time @6.93 GB/s | est. decode (F = 12 ms) | est. tok/s |
|---:|---:|---:|---:|---:|
| 0.30 | 0.77 GB | 111 ms | ~123 ms | ~8 |
| 0.50 | 0.55 GB | 80 ms | ~92 ms | ~11 |
| 0.65 | 0.39 GB | 56 ms | ~68 ms | ~15 |
| 0.80 | 0.22 GB | 32 ms | ~44 ms | ~23 |
| 1.00 | 0 | 0 | ~12 ms | ~80 (ceiling) |

- **Targets (revised after M0):** minimum viable **8 tok/s**; expected warm
  **10–15 tok/s**; stretch **20–25+** at hit rate ≥ 75–80 % or on a higher-bandwidth
  link. Re-measure on the actual XT.
- **Prefill:** per 2048-token chunk, cold-expert traffic ≈ 12.5 GB → 1.8 s transfer;
  int8-dot4 GEMM at ~8 effective TOPS → ~1.4 s compute; overlapped → **~900–1100 tok/s**
  (4096-token chunk: up to ~1400). A first fp32/fp16 GEMM-only path lands around
  400–600 tok/s. Target 600–900 tok/s, stretch 1200+.
- **Sync overhead:** 1.67 ms/token (coherent poll).
- **Important consequence:** pure-GPU streaming cannot exceed ~`B / ((1−h)·A)` tok/s
  (8.5 tok/s at h=0.5, 13 tok/s at h=0.65, 25 tok/s at h=0.8). With ~1,780 slots
  (29 % of experts), the workload needs routing skew + `inferdna2 calibrate` to reach ≥ 50 %
  hits. If measured hit rate stays below ~40 %, the prior-art-hybrid route (compute
  cold experts on the CPU) should be pulled forward from M6 — the engine keeps an
  expert-execution seam so that experiment needs no kernel/cache rewrite (ADR-2).
- **Risks to the model:** low hit rate; XT link bandwidth differs; resident-weight +
  KV read bandwidth (`F`) higher than assumed; fp16→int8 activation quant accuracy.
  Hit rate and `F` are measured in M3/M2 respectively.

## 13. Alternatives considered

| Alternative | Verdict |
|---|---|
| **CPU compute for cold experts** (RustingStrata, BigMoeOnEdge, llama.cpp `-cmoe`) | Rejected for v1 per requirement (pure GPU). Kept as a measured experiment: same why-not chosen — pure-GPU ceiling is PCIe-bound while CPU+GPU can overlap. The scheduler's "get expert weights into a slot" step is the seam. |
| **Experts on CPU only, GPU for attention** | Rejected: 3.3 B active params on a 5700X is ~5–10 tok/s; GPU is much faster if bytes can be fed. |
| **SSD streaming of experts** | Not needed: 96 GB RAM; page cache/arena is enough. (BigMoeOnEdge/PolyStrata use it for >RAM models.) |
| **Single static expert placement for all experts** | Impossible: 17.6 GB > 8 GiB; cache must be dynamic. |
| **GPU-side top-k-driven copies (indirect DMA)** | Vulkan compute cannot issue copies; host readback is required. Device-side "optimistic + replay on miss" considered; rejected for v1 (replay complexity) — per-layer readback is simpler and the measured round-trip should be small. |
| **Cooperative-matrix GEMM** | RDNA2 has no matrix cores (RustingStrata confirms); Vulkan advertises the extension, but we design tiled fp16/int8-dot4 GEMM instead. |
| **Paged KV from day one** | Layout is block-based (64-token blocks) so batching/prefix caching can be added; v1 single-sequence logic is simple. |
| **Separate quant format (EXL3/STQ)** | GGUF only for v1; we can repack to an internal expert-arena layout but keep GGUF as source of truth. |
| **llama.cpp/Vulkan shader generation reuse** | Concepts and quant math only; we want wave32/int8-dot4/cache-tuned shaders, not generic dispatch. |
| **Multi-vendor / multi-GPU / >8 GB models** | Out of scope by constraint. |

## 14. Architecture decisions

Detailed ADR history (ADR-1..48) moved to [HISTORY/ADR_LOG.md](HISTORY/ADR_LOG.md); compact summary in [DECISIONS.md](DECISIONS.md).
