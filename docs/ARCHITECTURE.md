# Architecture proposal

Engine name: `inferdna2` (working name). Target: RX 6600 XT / `gfx1032` only.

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
    inferdna2-gguf/     GGUF v3 reader: mmap, handlers, shards, tensor table, quant block sizes
    inferdna2-tokenizer/ BPE from GGUF metadata, special tokens, chat template (minijinja)
    inferdna2-model/    qwen3_moe config, tensor-role mapping, quant descriptors, dims
    inferdna2-vulkan/   ash context, device/queue selection, allocator, command ring,
                  pipelines, timeline semaphores, readback, shader modules
    inferdna2-kernels/  GLSL sources + build.rs (glslc) + Rust launch wrappers
    inferdna2-engine/   weight store, expert cache + scheduler, KV cache, forward pass
                  (grouped/chunked MoE prefill, decode), sampler, calibration/profiles
    inferdna2-serve/    OpenAI-compatible HTTP server (std::net threads + single-flight
                  engine worker; SSE streaming), shared Session/generation layer
    inferdna2-cli/      `inferdna2` binary: info | run | chat | serve | bench | calibrate | profile
  shaders/        *.comp / *.glsl sources; build.rs compiles to SPIR-V, embeds bytes
  docs/
  tests/          parity harness, quant reference vectors, tokenizer vectors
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
2. KV cache for `--ctx` and `--kv` format (table in REQUIREMENTS §7).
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
  78.9 % and uploaded bytes fell 253.6 → 221.5 MB/tok ([M6_RESULTS.md](M6_RESULTS.md)).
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

> **Implemented (M6 rounds 1–6; see [M6_RESULTS.md](M6_RESULTS.md)).** `--moe-chunk C`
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
max-new and non-greedy-with-draft checks (M6_RESULTS 2.28, m6_validation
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
> Qwen3-0.6B to 520-token parity ([M2_RESULTS.md](M2_RESULTS.md)).
>
> **M4 status:** `q4` KV is implemented as **per-32-element symmetric 4-bit blocks**
> (f16 scale per 32 + packed nibbles, 4.5 bits/elem; see [M4_RESULTS.md](M4_RESULTS.md))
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
([M1_RESULTS.md](M1_RESULTS.md)). M2 then replaced the fp32 KV / token-by-token prefill
with paged f16/q8 KV, tiled fp32 GEMM prefill and split-K decode, validated on
64/128/520-token prompts ([M2_RESULTS.md](M2_RESULTS.md)); the fp16x2-vs-fp32 and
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
**Round 65:** final verification/status (`docs/STRETCH_STATUS.md`): dense MTP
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
attention head_dim 256 + partial RoPE, IQ2_S MoE, MTP; see M6_RESULTS 2.30).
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
  (SSE streaming + non-stream), `/v1/completions` (SSE streaming + non-stream); `usage`
  with prompt/completion token counts; SSE `data:` chunks + `data: [DONE]`; sampling
  and stop options (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`,
  `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `stop_token_ids`,
  `max_tokens`, `stream`);
  `Connection: close` per response; 400/404 JSON errors. v1 limits: single loaded model
  (no hot-swap), no keep-alive/chunked encoding, no client-disconnect cancellation
  (a dropped client's worker still finishes its token loop), `n=1`, no grammar.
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
> complete; remaining ideas in M6_RESULTS §5. **Round 20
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
> M6_RESULTS §5. **Round 15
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
> (value-based final resident set in overlap prefill; [M6_RESULTS.md](M6_RESULTS.md)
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
> word-load reuse in `gemv_q6_k` + `moe_down_accum_q6k`, [M6_RESULTS.md](M6_RESULTS.md)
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
> ([M6_RESULTS.md](M6_RESULTS.md), measured while a game shared the GPU — contended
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

## 14. Architecture decision records (short)

- **ADR-1 — `ash` + manual Vulkan, no engine crate.** Rationale: exact control of
  queues, timelines, BDA, specialization, readback; single device.
- **ADR-2 — pure-GPU expert execution v1, pluggable seam.** Requirement; revisit with
  measurements in M6.
- **ADR-3 — per-layer host readback of top-8, prefetch-gated.** Correct and simple;
  latency hidden by temporal prefetch; no speculative routing.
- **ADR-4 — uniform expert slots + optional host arena.** Cheap copies, simple cache
  addressing; memory overhead ~few % vs ideal.
- **ADR-5 — 32 KB LDS contract.** Matches driver report; an opt-in override to 48 KB
  (like RustingStrata) can be tested after kernels work.
- **ADR-6 — q8_0 default KV at 16K; q4 for 128K; SealKV R&D.** Fits the 8 GiB budget;
  matches the user's "seal2 papers" interest without blocking v1.
- **ADR-7 — wave32 forced via subgroup size control.** RDNA2's native wave32; all
  reduction code assumes 32 lanes.
- **ADR-8 — multi-architecture MoE surface, not one fixed graph.** `MoeEngine`
  covers Qwen3-MoE (`qwen3_moe`, top-8, no shared expert) and ERNIE-4.5-MoE
  (`ernie4_5-moe`: leading dense layers, top-6/64, per-layer router bias,
  always-on shared expert, NORM RoPE, tied output) with runtime role/type checks;
  `qwen35moe` (SSM hybrid) and Qwen4 remain out of scope until their own graphs.
- **ADR-9 — low-bit formats behind one table region.** IQ4_XS/IQ4_NL join
  IQ2_S/IQ3_XXS/IQ3_S in `iq_tables.rs` (2852-word region appended to weights and
  slots); per-layer types may mix freely inside ERNIE MoE experts and attention.
- **ADR-10 — modularise on the repeating axes, not per architecture (round 67).**
  Capability registry + model feature probe + flow planner
  (`docs/ENGINE_FLOW.md`, `crates/inferdna2-engine/src/capabilities.rs`,
  `inferdna2 flow`). Quant format, block op, memory/state service and schedule
  are the modules; an architecture is a feature vector + recipe. Hot paths stay
  specialised/fused inside modules; the recipe/plan is static and resolved once.
  Reuse attaches to capabilities: grouped MoE (`moe.rs` pattern), expert
  cache/arena/staging, batched/layer-major prefill, GDN/mHC/PLE/indexer blocks,
  MTP/snapshots. qwen4exp is the first new recipe on this path, not a new
  vertical engine. See `docs/ENGINE_FLOW.md`.
- **ADR-11 — imported host expert arena for streamed MoE (round 68).** For
  qwen35moe, preload experts into VirtualAlloc'd RAM imported via
  `VK_EXT_external_memory_host` (10.35 GiB, ~5.2 s load) and DMA misses
  directly arena->VRAM slot; keeps the mmap->HOST_CACHED staging path as
  `INF_Q35MOE_ARENA=0`/automatic fallback. Cache sizing caps slots against
  `VK_EXT_memory_budget` minus 1 GiB headroom (`INF_Q35MOE_HEADROOM_MB`) so
  the desktop and post-cache host allocations cannot strand the cache. This
  is the generic `WeightStore`/host-arena service `moe.rs` already used,
  now shared in behaviour with qwen35moe (0.36 ms/miss staging -> direct DMA;
  p2 read 2887->2214 ms, decode 59->41.5 ms/step; llama read gap -49% -> -30%,
  write +391%).
- **ADR-12 - Muse-Glimmer-1.5-30B as a CPU-first text-decoder backend (round 70).**
  Muse-Glimmer-1.5-30B (52 layers, hidden 6656, FFN 19968, GQA 32/2x128, 3:1
  SWA 2048/NoPE, gated attention, IQ3_XXS body / Q4_K K,V / Q5_K head, 10.7 GiB
  mmap) does not fit the 8 GiB RX 6600M, so the first support is a CPU engine
  (`crates/inferdna2-engine/src/muse_cpu.rs`): AVX2 Q8_K/IQ3_XXS/Q4_K/Q5_K
  kernels, NORM-style RoPE on SWA layers only (matching llama
  `LLAMA_ROPE_TYPE_NORM` for `LLM_ARCH_MUSE_GLIMMER`), causal GQA SWA
  attention, qk-norm, sigmoid output gate, SwiGLU, post norms eps 1e-8, head
  logit_scale 0.196116138 + tanh softcap 20, f32 K+V KV cache (~416 MiB at
  4096). Prompt prefill is batched layer-major (chunk 16) with a shared-decode
  many-token IQ3_XXS kernel (round 71: grid/sign/scale per block decoded once
  for up to 16 tokens; `INF_MUSE_M4=1` keeps the round-70 4-token kernel);
  decode is token-by-token. Full-state snapshots (pos + used f32 K+V prefix;
  106,496 B/token) and `prefill_with_snapshots` enable Session chat/serve
  prefix reuse; Muse chat headers are `<|start|>assistant`. The process
  disables Windows 11 EcoQoS via
  `SetProcessInformation(ProcessPowerThrottling, StateMask=0)`; otherwise a
  windowless process falls from ~8 busy cores to ~2 after ~3 s and decode
  collapses from ~444 ms to ~2 s/token. Same-window greedy vs llama CPU:
  short prompt 1.38 vs 1.84 s (round 70: 1.70), short decode ~445 vs
  392 ms/forward, p2 prompt 7.1-7.8 vs 2.87 s (2.5-2.7x slower; llama tiled
  GEMM; round 70: 9.09 s) and p2 decode ~490 vs 398 ms/forward; greedy ids
  exact. Serve prefix reuse: identical 6-token prompt 6 cached/0 ms; chat
  turn 2 142 cached/21 new (3.7 s vs 20.5 s); snapshot ~15.1 MiB at 142 tok,
  ~416 MiB at 4096. Round 73 adds prompt-lookup speculation (`verify_drafts`:
  batched causal/SWA verify with Q5_K head at every draft position; Session
  greedy `--spec prompt`/`auto`, ctx clamp, end-snapshot logits taken from the
  rolled-back local logits): p2 16-gen decode 9.2-9.7 -> 5.0-5.3 s (k4) /
  4.0-4.2 s (k8), greedy ids exact across max-new 1..24 and stop-id; repeated
  serve 13.9 -> 4.0 s. Round 74 batches the Q5_K head (`q5k_dot_q8k_many_avx2`
  + `gemm_q5k_batch`, each 176-byte head block decoded once per 4-row group, so
  the 924 MB head is read once per verify): verify(k8) 1.72 -> 1.54 s, k8
  16-gen 3.4-4.2 s (2.3-2.7x), serve repeat 3.7-4.0 s. Round 72's tiled-lite
  prefill kernel was rejected (slower than the many kernel, logit drift). The
  round-72 vision probe (llama.cpp b13565 CPU works) fed round 75's CPU CLIP
  tower (ADR-13); `--spec prompt` is wired, DFlash2/MTP/draft-model remain
  open (Muse Q4_K_M draft GGUF downloaded in round 75; runtime not started);
  no Vulkan Muse path yet. The backend is selected by `Runner::MuseCpu`/
  Session; `--spec draft|mtp` are rejected and eos/eot (200001/200008) stop
  while `<|eom|>` (200007) continues.
- **ADR-13 — Muse-Glimmer-1.5 vision as a CPU CLIP tower + position-scoped image
  embeddings (round 75).** `crates/inferdna2-engine/src/muse_vision.rs` loads
  the `clip` mmproj only when `clip.vision.projector_type == "muse-glimmer-1.5"`
  (b13413 cannot load 1.5; 1.0 has a different conv0-only/pos-swapped graph),
  validates the fixed geometry (patch 14, hidden 1536, FFN 8960, 50 layers,
  16x96 heads, merge 2, proj 6656, 32x32 pos table) and runs: PNG/JPEG decode
  (png 0.18 / jpeg-decoder 0.3) -> smart_resize(28px cells, max_tokens 1024,
  llama larger-token tie) -> Lanczos3 antialias stretch resize -> mean/std 0.5
  normalize -> patch conv w0+w1 folded -> border-clamp bilinear pos table
  (`base[h*32+w]`, verified against b13565 dumps; HF zero-pads instead) -> LN
  pre -> 32x32-patch window order -> 50 blocks (LN1, Q/K/V+biases, 2D NORM RoPE
  adjacent pairs dims 0..47 pos_w=w+1 / 48..95 pos_h=h+1 theta 10000^(-j/24),
  non-causal window (37) or full-image (13: il%4==3 or 49) attention, O+bias
  residual, LN2, up 8960 GELU-erf, down residual) -> unpermute -> LN post ->
  2x2 pixel shuffle `out[4c+s]` s=TL,TR,BL,BR -> adapter mm0->GELU->mm1->
  GELU->mm2 -> raw `[n_out][6656]`. f32 GEMMs use `matrixmultiply::sgemm`
  split across `MusePool`; f16->f32 weight conversion is parallel per matrix.
  Image rows enter `MuseCpu` through absolute-position `image_ranges` (Runner
  `set_image_embeddings`) and receive the same weightless RMSNorm eps 1e-5 as
  token embeddings once (adapter output is pre-RMSNorm, matching b13565
  `projected`). CLI `run`/`chat` take `--mmproj`/`--image`/`--image-max-tokens`;
  `<|patch|>` (200092) expands to `<|image_start|>` (200080) + n_out `<|patch|>`
  + `<|image_end|>` (200081); `ChatMessage.images` renders minijinja content
  parts (`.get('type','')`/`.get('text','')` rewritten) and chat keeps first-turn
  images across turns. Validation: 896x896 -> 64x64 patches -> 1024x6656 in
  37-48 s (16 threads; b13565 45.5-45.6 s); vs b13565 encode dump corners:
  after_posemb/pre_ln <=5e-5, encoder_out <=5e-4, projected <=0.011 (sum
  25422.15 vs 25426.59); 16-gen output on `r72_vision_test.png` exactly matches
  the b13565 reference. Round 76 completes the vision path: `strftime_now`
  renders the template's `Current date: YYYY-MM-DD` line (wide prompt 681 = 169
  base + 512 image tokens; text chat 142 -> 153); serve opens one shared
  `Arc<MuseVision>` with `--mmproj`, accepts OpenAI content parts
  (`image_url`: `data:` base64 / `file://` / local path; HTTP fetch rejected),
  caches embeddings by URL hash (8 entries), and passes absolute
  `image_ranges` to worker jobs; multi-turn histories re-expand placeholders
  and reuse KV snapshots. 896x448 -> 512 emb in 22.9 s (b13565 21.9 s), 8-gen
  output exact (` to=self<|message|>We need to answer:`); serve 64x64 first /
  repeat / follow-up 41.0 / 4.8 / 11.4 s. Not bit-exact (llama flash-attn uses
  f16 K/V); HF zero-pad pos and smart_resize tie order differ from llama;
  Lanczos/Pillow non-square exactness unverified; image parts render before
  message text; HTTP fetch disabled. DFlash2 draft asset (Q4_K_M 1.755 GiB,
  sha256 verified) is local; its runtime landed in round 77 (ADR-14), closing
  the last `flow` gap (13 fast, 0 gaps).
- **ADR-14 — Muse DFlash2 draft runtime + anchor-verified greedy speculation
  (round 77).** `crates/inferdna2-engine/src/muse_dflash.rs` loads `dflash`
  GGUFs and validates the fixed geometry (5 layers, 6656/19968, 32 Q / 8 KV
  x128, block 16, dynamic conv kernel 2/group 16, selector rank 256/top-16,
  SWA 2048, rope 500000, eps 1e-5, `target_layers=[2,14,26,38,50]`, mask
  201818). Q4_K + BF16 tensors are dequantized to row-major f32 at load
  (~11 GiB, ~2.6-3.0 s) for exact bring-up; matmuls use `matrixmultiply::
  sgemm` split over output rows across `MusePool`. Target `MuseCpu` captures
  residuals entering layers 2,14,26,38,50 (`TARGET_TAP_LAYERS`, both chunk and
  single-token paths), exposes raw `token_embd` rows, a raw Q5_K head (no
  scale/softcap; Q8_K hidden), and `verify_anchor_drafts([anchor]+drafts)`
  (<=16 tokens, logits after each). The encoder (`fc` 33280->6656 ->
  `enc.output_norm`) injects per-layer K/V at target positions into a
  5x8x2048x128 f32 SWA ring (K per-head RMSNorm + NeoX RoPE 500k, V raw). The
  5-layer block maps `[anchor, MASK x n]` at `base..base+n` from raw target
  embeddings: RMSNorm -> dynamic conv (side 0; weight = base + projected group
  coeff, taps t/t-1) -> Q/K/V (no bias) -> Q/K per-head RMSNorm -> NeoX RoPE
  -> non-causal GQA attention (scale 1/sqrt(128); context `j >= p-2047` plus
  all block positions) -> Wo -> conv side 1 -> residual -> RMSNorm -> conv
  side 0 -> SwiGLU -> down -> conv side 1 -> residual; `output_norm` -> raw
  target head rows 1..n -> top-16 candidates -> selector `gate = hidden @ h`,
  greedy walk `S(b)=U(b)+<A(pred)*gate,B(b)>` (ordering self-consistent;
  ties by token id).
  Session: `--spec draft|auto --draft <dflash.gguf> --spec-k 1..15` (greedy
  only; non-greedy falls back to baseline). Each step anchors
  `argmax(logits)` at `base=kv_tokens.len()`, drafts `k=min(spec_k,15,
  remaining-2, ctx_room-1)`, verifies `[anchor]+drafts`, accepts a prefix via
  `lds[0..k]`, emits anchor+drafts+next, rolls target KV back to
  `base+1+keep`, injects verify taps for anchor+kept drafts, and feeds/injects
  `next` when continuing. Snapshots/prefix reuse are disabled while DFlash is
  active (the draft ring is rebuilt from prompt taps via `reuse=0`). Output is
  target-exact by verification; acceptance drives speed. p2 16-gen: ids exact,
  14/14 accepted, gen 9.51 -> 3.34 s (2.85x), n20 12.12 -> 5.85 s (2.07x);
  short prompt exact but slower (2/9 accepted; reference DFlash also slower).
  Limits: f32 draft weights ~11 GiB/2.7 s load, fixed k (no adaptive), raw
  selector head on Q8_K hidden vs reference f32 (acceptance can differ),
  single sequence, no `serve` spec flags, SWA boundary >2048 untested, only
  DFlash2 variant. `flow` now reports 13 fast steps and no gaps; remaining
  work is further prompt/DFlash polish, Vulkan Muse, and robustness tests.
- **ADR-15 — Tiled IQ3_XXS×Q8_K prompt GEMM, parallel elementwise, post-hoc
  snapshots (round 78).** The round-71 shared-decode many kernel processed one
  weight row against up to 16 tokens while holding all 16 weight/sign vectors
  live (spills) and read the token matrix per row; the round-72 tiled-lite
  probe was slower. The new path in `muse_cpu.rs`
  (`gemm_iq3xxs_tiled_avx2`, dispatched from `gemm_iq3xxs_batch` for nt>=4,
  `INF_MUSE_TILED=0` keeps the old kernel) unpacks each 256-value IQ3_XXS
  block with AVX2 grid LUT/sign masks into **signed weight bytes** `[-62,62]`,
  computes scales and the activation-bias correction `128·Σ_s scale_s·Σw`,
  builds pre-biased activations `q1b = q8 ^ 0x80` and block-major src1 scales
  once per call, and runs **row tiles of 16** against 8-token YMM accumulators
  (`maddubs(q1b, w)` + `madd(scale)` → int lanes → `hsum − corr` →
  `(d·0.25)·sum·src1.d`). The K-block token slice (14 KiB at 55 tokens) is
  reused across the 16 rows in L1; accumulators+weight+temps fit 16 YMMs.
  Microbench (16 threads, m=55, loaded): 19968×6656 18.25 ms / 801 GFLOPS
  vs many 28.29 / 517; 6656×19968 17.07 / 856 vs 31.02 / 471; 4096×6656
  4.30 vs 6.05 ms; 6656×4096 4.88 vs 5.82 ms. Main-thread prefill hotspots
  move to `par_ranges` (pre/post RMSNorm+residual, attention+gate with
  per-job `scores`, SiLU). `prefill_with_snapshots` prefills in
  `prefill_batch()` chunks (default 64, clamp 1..128) and captures requested
  snapshots post-hoc via `snapshot_state_at(pos)` because causal KV rows `<p`
  are final after the chunk containing them; snapshot boundaries no longer
  force 16-token forwarding. p2 55-token prompt falls to **4.73-5.18 s**
  loaded (profile: ffn 3.45, qkv 0.78, wo 0.59, attn 0.05 s) vs b13565 llama
  **4.06-4.20 s** = **1.20x**; DFlash p2 n16 gen 2.41 s, wall 11.5 vs base
  12.4 s; prompt-lookup k8 gen 2.43 s. Robustness: arbitrary batch >16 no
  longer hits the old `refs[16]` OOB; `MusePool` wraps jobs in `catch_unwind`,
  records panic messages and re-raises on the caller after the barrier (no
  deadlock; fast test), and snapshot/restore is covered by an ignored smoke
  test (chunked post-hoc logits ≤2e-5; single-token snapshot bytes exact).
  Cost/limits: tiled vs many per-matrix rounding ~5e-6 amplifies through 52
  layers to ≤0.53 logits (deterministic); greedy text parity vs b13565 on 5
  prompts matches 4/5 (short known anomaly) and on `primes` tiled matches
  llama while many differs; 64x64 image prompt token 4 is a near-tie flip
  (2991 many vs 51212 tiled; base==DFlash); `INF_MUSE_TILED=0` restores old
  numerics. Remaining prompt costs: quantize/norm/KV (~0.6 s+), GEMM fusion
  (wq+wgate, ffn gate+up), Q4_K tiled K/V, quiet-window measurement; still
  open: Vulkan Muse, further DFlash polish, more serve/chat robustness tests.
- **ADR-16 — Prompt parity: parallel Q8_K rows + hadd-tree tiled epilogue;
  serve snapshot reuse verified (round 79).** The round-78 profile left ffn
  3.45 s, qkv 0.78 s, wo 0.59 s against ~2.8 s of microbench GEMM. Two
  changes closed the gap: (1) `quantize_q8k_into` + `quantize_q8k_rows`
  parallelize per-token Q8_K quantization across the chunk (`par_ranges`,
  disjoint raw row pointers; m=1 scalar) and are used for
  xq_norm/xq_attn/xq_ffn/xq_act; (2) the tiled epilogue for full 8-token
  groups replaces 8 per-token `hsum_i32` + scalar `set_epi32` packing with a
  hadd tree (`hadd(acc[2i],acc[2i+1])` -> `hadd(h1,h2)/(h3,h4)` ->
  `permute2x128` lo/hi -> add -> sub corr -> cvt/mul/FMA). Microbench m=55
  t=16: 19968×6656 16.29 ms / 897.7 GFLOPS (+12%), 6656×19968 15.89 ms /
  920.1 GFLOPS (+7.4%); fast test `quantize_q8k_rows_matches_single` checks
  bit-equal d/qs/bsums. p2 55-token prompt profile becomes `total 4.03-4.12 s:
  emb 1.7, qkv 0.66, attn 0.04, wo 0.33-0.35, ffn 2.88-3.03, other 0.05`;
  same-window b13565 `llama-server` (16 threads) p2 prompt is 4.06-4.07 s ->
  **~1.00x** (round 78 1.20x; round 77 loaded 1.65-2.2x; round 70 2.5-2.7x).
  p2 base 16-gen wall 11.7 s (prompt 4.15, gen 6.39, ids exact); DFlash k14
  wall 10.8 s (prompt 4.33, gen 2.49, 14/14); prompt-lookup k8 gen 2.40 s
  (15/15); short 1.27 s. Serve snapshot/prefix-reuse regression
  (`r79_serve_regression.py`): `/v1/completions` same prompt first 4.13 s ->
  repeat 2.95 s (`cached_tokens: 6`); `/v1/chat/completions` "Hello" 153-tok
  first 13.47 s -> repeat 3.09 s (`cached_tokens: 153`) -> follow-up 178/153
  cached 5.07 s; identical outputs. This validates post-hoc snapshot capture
  (ADR-15) in the real server for completion and multi-turn chat. Tests:
  engine 40 + 4 ignored, gguf 7, model 1, serve 6, tokenizer 2; `flow` 13
  fast / gaps none. Residual optional: fusing wq+wgate and ffn gate+up tiled
  calls, SiLU in the up epilogue, Q4_K tiled K/V, quiet-window remeasure of
  older llama references, DFlash compressed draft weights/adaptive k/f32
  raw head/serve spec/prefix reuse, long-context and image snapshot tests,
  pool panic as Session `Err`, Vulkan Muse. The stated Muse objective
  (tiled prompt GEMM at llama parity, prompt-lookup + DFlash2 speculation,
  vision mmproj, snapshot/robustness tests, greedy-parity evidence, green
  workspace, recorded rounds 70-79) is met with these residuals optional.
- **ADR-17 — Quiet-window parity confirmation, Q4_K×Q8_K opt-in probe, serve
  spec/image + long-ring hardening (round 80).** Morning re-measure after
  7.5 h idle: the first p2 prompt run is **cold 24.6 s** (10.7 GiB weights
  evicted from page cache; ffn 18.3 s, qkv 2.9 s), warm runs 4.18-4.24 s;
  6-run warm median **4108.9 ms** vs same-window b13565 llama 4-run median
  **4087.0 ms** = **1.005x**, confirming round-79 parity in a quiet window.
  `INF_MUSE_PROF2` adds fine timers: qproj 555-667 ms (wq+wgate tiled + Q4_K
  K/V), wgemm 309-350, fgu 2003-2431, fdown 923-1187, silu 23-31,
  fquant/fqact 10-38, norms 4-6; sustained GEMM calls run ~19-20 ms vs
  16.3 ms burst microbench (all-core boost/thermal). A Q4_K×Q8_K AVX2 kernel
  (`q4k_dot_q8k_avx2`: nibble maddubs+madd, min term via Q8_K bsums;
  `q4k_dot_q8k_scalar`; `q4k_dot_q8k`; `gemm_q4k_q8k_batch`; test
  `q4k_q8k_dot_avx2_matches_scalar` <=2e-5 vs scalar) was implemented and is
  **opt-in** (`INF_MUSE_Q4K_Q8K=1`): it saves ~50-80 ms qproj but flips
  `primes` token 9 to old-many ids `[...,1102,954,1660]` instead of llama/
  f32-parity `[...,589,3321,7186]`, so the default remains f32-activation
  `gemm_q4k_batch`. Serve `--spec` needs no new plumbing (model flags parsed
  by `try_model_flag`); help now documents it: DFlash2 p2 16-gen first 6.43 s
  / repeat 6.08 s (reuse disabled while drafting), short 5.39 s; prompt-lookup
  p2 first 6.73 s / repeat **2.40 s** (`cached_tokens: 55`). Serve image
  multi-turn (64x64): first 26.72 s -> repeat **3.08 s** (cached 170) ->
  follow-up **5.16 s** (197/170), outputs identical to round 76; plain text
  with mmproj 2.56 s (155/128 cached). Ignored `dflash_long_ring_smoke`
  exercises >2048 SWA ring wrap at base=2049 (synthetic zero taps; draft load
  2.28 s, encode 2049 positions 6.36 s, draft block 0.86 s, deterministic
  `[2599,19925,3224,195043]`) — bounds/determinism only, not a semantic
  long-context oracle. Tests: engine 41 + 5 ignored, gguf 7, model 1, serve 6,
  tokenizer 2; `flow` 13 fast, gaps none. Residual optional: fusion polish,
  DFlash reuse/adaptive k/compressed weights, pool error as Session `Err`,
  semantic long-context text run, Vulkan Muse.
- **ADR-18 — Block-major Q8_K activation layout puts Muse prompt ahead of
  llama; grouped MoE fixed for qwen35moe; Qwen4 still unwired (round 81).**
  Muse's tiled GEMM had token-major pre-biased activations `q1b[t][kdim]`;
  for each 256-value K-block the 55 token slices sat 6656 bytes apart, so a
  row tile streamed 55 strided 256-byte slices per block. Re-laying the
  matrix as block-major `q1b[b][t][256]` (contiguous 14 KiB per block) and
  transposing the matching `sd[b*nt+t]` build preserves per-token arithmetic
  order exactly (bit-identical, `iq3xxs_tiled_matches_scalar` passes) while
  removing TLB/L1 thrash: p2 55-token prompt fell 4.11 -> **3.42 s**
  (3.38-3.43 across 4 runs) vs same-window b13565 llama **4.09 s** =
  **1.19× faster** (short 1.18 vs 1.69 = 1.44×); DFlash gen 2.03 s and
  prompt-lookup gen 2.35 s; base greedy decode stays ~430 ms/step vs llama
  ~300-340. `INF_MUSE_TILE_R` (default 16) remains for tuning. qwen35moe's
  opt-in grouped routed MoE (round 69) produced wrong tokens from token 0:
  `moe_group_down_iq.comp` `ty=2` decoded **IQ3_XXS with the IQ3_S layout**
  (qh/sc/signs at 66/106/74, table +288). Corrected to IQ3_XXS (d + qs64 +
  4-byte aux/subblock: 28-bit sign index + 4-bit scale; grid tab+32, signs
  table tab). Grouped prefill is now exact (short/p2/MTP k4) and default on
  (`INF_Q35MOE_GROUP=0` disables): p2 prompt **1.92-1.97 s** vs llama
  b13413 **2.07 s** = **1.05× faster**, gen 0.66 vs 2.63 s = 4.0×, total
  1.79×; profile ffn chunks 389/175/153/60 vs 547/253/253/90. Qwen3-30B-A3B
  remains 5.6× prompt / 5.2× decode faster than llama. **Qwen4-35B-A3B
  still has no forward engine**: only CPU math refs + `#[cfg(test)]` GPU
  primitives exist; llama b13413 supports qwen4exp but the local run is
  0.45 tok/s CPU-bound, and no golden ids/logits are saved. Scout findings,
  gaps and a 4-7 round bring-up plan are in `docs/QWEN4_BRINGUP_PLAN.md`
  (skip MTP initially; host PLE/QSA/router; Vulkan GEMVs/GDN; reuse
  qwen35moe arena/cache; PLE 21.76 GB stays host-mmap). r/LocalLLaMA
  (read via Wayback snapshots; direct 403) adds Qwen4 GSQ-RCO quant facts
  (IQ3_XXS 99.6%, 14.03 GB GPU + 21.76 GB n-gram RAM) and llama.cpp #33626
  / MTP 1.1-1.3× context; see `tools/ref/r81_reddit_scout.md`. The repo is
  published at `https://github.com/number782/inferdna2` (SHA-256 object
  format required by the remote; 588 files / 4.2 MB; generic author
  identity; no personal identifiers found in the staged tree).
- **ADR-19 — Qwen4 bring-up foundations: config, head mixer, extra-IQ
  dispatch, oracle (round 82).** Qwen4 is still unwired, but four blockers
  are removed. (1) `Qwen4Config` now carries `rope_dim` (64),
  `rope_sections` ([11,11,10,0]) and `kpool` (4, first
  `attention.compress_ratios` > 1); fixture/assertions updated. (2)
  `mhc_head_mix` CPU reference matches tandem's head `build_hc_mix`:
  `output_hc_norm` 8192 gamma, `output_hc_down` [256,8192],
  `output_hc_up` [8192,256], no inject rows, 1/hc lo scale, SiLU, sigmoid
  gate, mean over 4 streams; test equals `mhc_mix` with zero inject rows.
  (3) Extra-IQ dispatch helpers: `iq_extra_ty_code` (IQ2_XXS 0, IQ2_XS 1,
  IQ1_M 2), `extra_iq_table_bytes` (5,666 u32 = 22,664 B, packed
  KSIGNS/KMASK/IQ2XXS/IQ2XS/IQ1S), `dispatch_gemv_extra` (W/X/O/T set).
  (4) Reference oracle in `docs/QWEN4_ORACLE.md`: b13413 llama-server
  `-c 512 -t 8 -ngl 99 --no-warmup` loads in 49.3 s, prompt
  "The capital of France is" 6277 ms/5 tokens (1255 ms/tok), 8-gen 984 ms
  (140.6 ms/tok), output ` Paris. The capital of France is not`, ids
  `[11751,13,561,6511,314,9338,369,524]`, first-token logprob -1.1066,
  blk.40 ignored. Tests engine 43 + 5 ignored, model 1. Next:
  `Qwen4Engine` weight loading + first token.


- **ADR-20 — Qwen4 first working forward: `Qwen4Cpu` reference + CLI run
  (round 83).** `qwen4_cpu.rs` wires the validated CPU refs into a complete
  token-by-token qwen4exp graph: dense tensors dequantized to f32 once
  (4,948 MiB, 2.4 s), routed experts dequantized per selected expert from the
  mmap (all 13 formats via `dequantize_row`), state per layer (`GdnState`,
  QSA K/V history + `QsaKeyPool`, PLE conv history, token history for n-gram
  rows). Layer order follows tandem: embed -> hc identical residual copies ->
  layer 0..39: PLE at layer 1 -> mHC attn read -> GDN or QSA -> mHC combine ->
  mHC ffn read -> routed top-8 MoE + shared expert -> combine; head mixer ->
  Q6_K `output.weight`. `qsa_attention_step_hist` returns post-norm/RoPE K
  and raw V for the history (old wrapper unchanged). CLI `cmd_run` branches
  on `qwen4exp` before `Session::open` and generates greedily (temp>0
  rejected; `--dump-logits`, stop ids, prompt ids supported). Oracle result:
  steps 1-7 exact `[11751,13,561,6511,314,9338,369]`, step 8 near-tie
  (`11751` -0.980 / `524` -1.109 vs llama `524` -0.749 / `11751` -1.549);
  timing 28.0 s/5-token prompt + 4.87 s/step (CPU f32 scalar), vs llama
  b13413 `-t 16` 391 ms/tok prompt / 141 ms/tok decode (f32-KV run gives
  identical oracle ids). So Qwen4 now runs but is not yet fast; the Vulkan
  `Qwen4Engine` (GPU GEMV/GDN/mHC/PLE, host QSA/router, grouped MoE) and
  Runner/Session wiring are next. Ignored oracle test passes; tests engine
  43 + 6 ignored, model 1, workspace green.

- **ADR-21 — Qwen4 CPU parallelization: bit-identical speedup, then CPU wall
  (round 84).** `matvec_rows`/`matvec_rows_par` split large matrices
  (>=2M MAC) into row chunks on scoped threads (`INF_QWEN4_THREADS`, default
  available CPUs <=16); `mhc_mix_par`/`mhc_head_mix_par` do the same for the
  mHC/head projections; routed MoE experts run on 8 scoped threads. Because
  rows and experts are independent and accumulation order is preserved,
  logits/ids are bit-identical. CLI oracle run: 70.3 -> 43.5 s; prompt
  28.0 -> 16.45 s; gen 4.87 -> 2.97 s/step. Stage profile (16 threads): attn
  0.68 s, ffn+head 0.30 s, MoE **2.41 s** (unchanged from 1 thread: only 8
  expert workers, scalar `dequantize_row` + sequential matvecs, dequant/
  memory bound), PLE 0.01 s. Versus llama b13413 `-t 16` (391 ms/tok prompt,
  141 ms/tok decode) the CPU path is still ~8.4x/21x slower — CPU tuning has
  hit its wall (dense f32 ~9 GiB read + ~1 GiB expert dequant per token), so
  the Vulkan `Qwen4Engine` (resident quantized dense weights, host-imported
  expert arena/cache, GPU GEMV/GDN/mHC/MoE, host QSA for short context) is
  the required next step for the "faster than llama" objective.

- **ADR-22 — Qwen4 GPU offload (round 85): routed/shared MoE + Q6_K head on
  Vulkan, host keeps mHC/GDN/QSA/PLE.** `qwen4_gpu.rs` (`Qwen4Gpu`) is
  opt-in (`INF_QWEN4_GPU=1`; `Qwen4Cpu::open_gpu` forces it) and owns a
  Vulkan/FwdKernels context, mapped X/O buffers, resident Q6_K head
  (397.9 MiB) + 40 shared experts (Q8_0, 127.5 MiB), all 120 expert tensors
  in a VirtualAlloc'd imported host arena (11.28 GiB, ready 5.8 s), a 10.3
  MiB VRAM scratch for the 8 selected experts/layer, and descriptor sets for
  `gemv_iq`, `gemv_q4k`/`_r4`, `gemv_q5k`, `gemv_q6k`, `gemv_q8k0`,
  `gemv_bf16`, `gemv_iq_extra`. Per token the selected experts are DMA'd
  from the arena to scratch slots 0..7 (slot index k, not expert id — this
  was the initial OOB bug), gate/up GEMV (dispatch_gemv / extra for
  IQ2_XXS/IQ2_XS/IQ1_M), host SiLU, down GEMV, accumulate; shared expert
  3 GEMVs + host gate; head one GEMV. CPU `Qwen4Cpu` keeps its MoE host
  logic as the no-GPU fallback. Oracle ids unchanged
  (`[11751,13,561,6511,314,9338,369,11751]`, 8th top-2 near-tie), logits
  within 5e-6; prompt 5.66 s, 8 gen 7.48 s (0.93 s/step) vs CPU parallel
  16.45/2.97 s; stage profile attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s. So
  host attn (mHC/GDN/QSA CPU math) now dominates; next move dense
  projections to GPU, then batch/fuse GEMVs and expert MoE to reach llama
  141 ms/tok. Tests engine 43 + 7 ignored (GPU oracle 24.1 s).

- **ADR-23 — Qwen4 reaches faster-than-llama: dense GPU, batched GEMVs, VRAM
  expert cache (round 86).** `qwen4exp.rs` splits the host math from
  projections (`gdn_pre`, `qsa_attention_pre`), shared by CPU refs and GPU.
  `Qwen4Gpu` adds a 1,173 MiB resident dense buffer (mHC down/up x4/layer,
  GDN qkv/beta/out, QSA idx_q/idx_k/wq/wk/wv/wo, head down/up), batch slots
  (9 X slots x 8192 f32, 20 O slots x 12288 f32), lazily cached descriptor
  sets per (W buffer, kernel, x_slot, o_slot), and `run_jobs`/`dense_batch`
  (many independent GEMVs per submit). MoE runs 18 gate/up GEMVs in one
  submit, host SiLU, 9 down GEMVs in one; a 32-slot/layer VRAM expert cache
  (1,444 MiB, LRU) avoids re-copying repeated experts from the imported host
  arena (prompt reuse ~44% at 16 slots). GPU offload is default
  (`INF_QWEN4_GPU=0` CPU fallback; `open_cpu`/`open_gpu`). Result on the
  oracle prompt: prompt 169-179 ms/tok vs llama b13413 `-t 16` 391.3 ms/tok
  (2.2-2.3x faster), decode 123-125 ms/step vs 141.35 ms/tok (1.13-1.15x
  faster), prompt+gen 1.83-1.89 s vs 2.95 s (1.56-1.61x faster), ready
  ~10.3 s vs ~14 s warm / ~49 s cold; ids unchanged (7/8 exact, 8th top-2
  near-tie), logits within 1e-5. Remaining: Runner/Session/serve/chat/bench
  wiring; optional QSA GPU/MTP. Tests engine 43 + 7 ignored (GPU oracle
  14.2 s, CPU oracle 46.5 s).

- **ADR-24 — Qwen4 in Runner/Session/CLI (`run`, `bench`, `serve`, `chat`)
  (round 87).** `Qwen4Cpu` exposes the stateful forward as a Runner backend:
  `prefill(ids)`, `decode_token(t)`, `logits()`, `pos()`, `set_pos(pos)`
  (only 0/reset is meaningful), `max_ctx`/`set_max_ctx`. `Runner::Qwen4`
  forwards the shared Runner methods; speculation/snapshot/profile/image are
  unsupported and return errors/no-ops. `Session::open` first reads shard-1
  GGUF metadata: if `arch == "qwen4exp"`, `open_qwen4` builds the session
  directly (before the shared `Vulkan` context): ctx default 16384 clamped
  to native, spec only Off/Auto (others rejected), `Qwen4Cpu::open(model)`
  opens the 2-shard `GgufSet` + default GPU offload, `max_ctx` set. Because
  GDN/QSA state is recurrent and has no snapshot/rollback yet,
  `Session::generate` forces `reuse = 0` for `Runner::Qwen4`; each request
  replays the full prompt and chat/multi-turn works without prefix reuse.
  CLI `run` no longer has a qwen4 special case: it goes through `Session`
  (sampling, stops, `--prompt-ids`, `--dump-logits`); `bench`, `serve` and
  `chat` use Session as for other models. Tokenizer strips Qwen4's
  `{%- generation -%}`/`{%- endgeneration -%}` tags and falls back to the
  built-in ChatML formatter for qwen4 Jinja (unsupported map `.get` calls);
  raw prompts and `/v1/completions` bypass the template. Same-window
  evidence vs llama b13413 `-t 16`: prompt 458.4 -> 143-172 ms/tok (2.65-3.2x
  faster), decode 160.6 -> 121-125 ms/step (1.30-1.33x), prompt+gen 3.42 ->
  1.64-1.85 s (1.85-2.08x); oracle ids unchanged (7/8 exact, 8th top-2
  near-tie). Workspace green: engine 43 + 7 ignored, gguf 7, model 1,
  serve 6, tokenizer 2; CPU oracle 46.6 s, GPU oracle 14.1 s.

- **ADR-25 — Qwen4 GDN/mHC GPU pipelines, PLE parallel, 64-slot cache, and
  the baseline correction (round 88).** `qwen4_gpu.rs` now runs the mHC read
  as one submit (`mhc_norm` -> down GEMV -> `mhc_lo` -> up GEMV ->
  `mhc_mixed`) and the whole GDN layer as one submit (f32 aux conv/dt/a/norm,
  dense-buffer qkv/beta-alpha/ssm_out GEMVs, `q35_conv`, `q35_delta`,
  `q4_gnorm`, ssm_out) with conv/delta state resident in VRAM and zeroed at
  open/reset; `ple_layer` key/value run row-parallel on host; expert cache
  is 64 slots/layer (2,887 MiB; 96 slots fails the 4.23 GiB allocation).
  Result: prompt 97-99 ms/tok, decode 98.8-100.1 ms/step, total 1.28-1.30 s;
  ids 8/8 match llama's CPU backend (`-ngl 0`) including the step-8 token
  `11751`; llama Vulkan (`-ngl 99`) picks `524` at that near-tie. A
  systematic baseline check found llama **CPU-only** is the fastest valid
  llama configuration here (prompt 66-70 ms/tok, decode 104-109 ms/step, wall
  1.13 s), and `--spec-type draft-mtp` in b13413 emits wrong tokens on this
  model; rounds 86/87's "faster than llama" compared against `-ngl 99` and
  is corrected. Against best llama, decode is 1.04-1.07x faster, prompt 1.4x
  slower, prompt+gen ~1.13x slower — overall target still open, remaining
  ideas PLE-on-GPU, merged MoE copy+gate/up submit, pre-warm, 80-slot cache,
  QSA/grouped MoE.

- **ADR-26 — Qwen4 GPU router + GPU PLE + load pre-warm (round 89).** The
  MoE router (F32 `ffn_gate_inp`, 256x2048/layer) is packed in one f32 GPU
  buffer and dispatched as `gemv_f32` at the end of the ffn `mhc_mix_pipe`
  submit (reads `mhc_mix`, writes `router_out`), removing ~15-20 ms/token of
  host matvec. The PLE layer runs fully on GPU in one submit (f32 key/value
  GEMVs, `mhc_norm` key/query, `ple_gate`, `ple_norm_gated`, `ple_conv_add`);
  `ple_conv_add` reads the conv weights as **BF16 pairs**, so the f32
  weights are re-encoded with `f32_to_bf16` (the f32-bytes bug shifted
  logits by ~0.59 while keeping ids; maxdiff 0.278 -> 1e-6 after fix).
  Conv history stays on device and is zeroed with the GDN state on reset.
  `Qwen4Cpu::open_impl` pre-warms with `prefill(&[0])` + `reset()` when the
  GPU path is active (descriptor sets/shaders/clocks; mirrors llama-server
  warmup). Same-window llama CPU-only (`-ngl 0`, best valid baseline):
  prompt 66.3-68.5 ms/tok, decode 102.9-108.3 ms/step, wall 1.10-1.13 s.
  Qwen4 cold single query: prompt 94.6-95.1 ms/tok (1.38-1.43x slower,
  expert-cache misses), decode 66.2-66.6 ms/step (1.55-1.64x faster), total
  1.00-1.01 s (1.09-1.13x faster); warm: 62.5-62.6 ms/tok, 55.4-55.5
  ms/step, 0.755-0.757 s (1.06-1.10x / 1.86-1.95x / 1.46-1.50x faster);
  vs `-ngl 99` 4.8-7.4x/2.4-2.9x faster. Ids 8/8 match llama CPU-only.
  Objective met; only the cold first prompt remains slower.

- **ADR-27 — Qwen4 single-submit MoE + fused attention + lazy host dequant;
  GPU-vs-GPU baseline (round 90).** MoE now runs as one command buffer: merged
  expert-cache DMA copies, 18 gate/up GEMVs, 9 fixed `silu_mul` sets
  (O slot 2k/2k+1 → X slot k), 9 down GEMVs, then host weighted sum + shared
  gate on the 9 down outputs (72 KiB). The attention mHC read is fused into the
  GDN layer or QSA input projections in one submit: `mhc_stage` writes
  `mhc_mix_dev` (device-local); GDN qkv/beta GEMVs read it through dedicated
  sets into `gdn_qkvz`/`gdn_ba` (the first attempt wrote into O slots and
  produced wrong logits — conv/delta expect the dedicated buffers), QSA's five
  projections read it via `dev_set` into O slots 0..4. `Qwen4Cpu::open_impl`
  opens the GPU before host dequant and, on the GPU path, dequantizes only HC/QSA
  norms and `shexp_gate_inp` (host dense 4,948 → 0 MiB; load ~10.8 → ~9.1 s).
  Baseline: llama b13413 GPU configs (`-ngl 99 -t 16` and user-style
  `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"`) are equivalent (cold wall
  3.19-3.25 s, prompt 433-444 ms/tok, decode 140.3 ms/step; warm wall 1.27 s,
  prompt 64.4-65.8 ms/tok, decode 140.1-140.3 ms/step); Qwen4 is faster on every
  metric (cold prompt 4.2-5.3×, warm prompt 1.18-1.22×, decode 2.4-2.9×, cold
  total 3.3-3.7×, warm total 1.8-1.9×). vs best llama CPU-only: cold prompt
  1.22-1.49× slower; cold decode 1.78-1.89× / total 1.13-1.28×; warm 1.21-1.27×
  / 2.14-2.26× / 1.6-1.7× faster. Qwen3.8-Flash-Next feasibility in
  `docs/QWEN3.8_FLASH_NEXT.md`.

- **ADR-28 — Qwen4 device-resident residual, GPU combine/norm cache, fused QSA
  wo + head (round 91).** `mhc_res` is device-local (`res_host` staging for the
  per-token initial write and final read); PLE's gated-norm and conv-add bind
  it directly, so PLE no longer copies residual through host. All HC norms and
  `output_hc_norm` are packed in one `hc_norm_gpu` buffer at open; per-(layer,
  attn/ffn) `mhc_norm` sets avoid per-read gamma uploads. `mhc_combine` runs on
  GPU and is fused as the first step of the next attention/FFN submit
  (`comb_blk` 8 KiB, `mhc_inj` 4 f32), standalone only at the PLE boundary.
  QSA `wo` runs inside the combine+FFN submit (`wo_in` = n_head*hd = 4096 f32,
  device `wo_out`), and `finish_head(last_block)` does combine -> head mHC
  (cached norm, head down -> `mhc_lo` -> up -> `mhc_mixed`) -> lm_head in one
  submit. Leaving `mhc_res` host-visible cost ~10-20% (GPU PCIe accesses) and
  was rejected. Result: cold decode 55.3-55.6 ms/step, cold prompt 421-498 ms;
  warm prompt 259.9-260.3 ms (52.0-52.1 ms/tok), warm decode 46.1-46.2 ms/step
  (21.7 t/s), warm total ~0.629 s; serve 0.917 s cold / 0.648 s warm. Profile
  (`INF_QWEN4_PROF=1`, traced 52.1 ms): attn 26.7, moe 12.8, ffn 9.0, head 2.25,
  ple 1.1 ms. vs llama GPU: 4.3-5.4x cold prompt / 1.24-1.27x warm prompt /
  2.5-3.0x decode; vs best llama CPU-only: cold prompt 1.22-1.50x slower, cold
  decode 1.85-1.96x, warm 1.27-1.32x / 2.23-2.35x / 1.75-1.80x faster.

- **ADR-29 — Qwen4 all-device blocks/MoE + fused GDN attn/FFN (round 92).**
  Attention blocks and MoE output are device buffers (`gdn_blk_dev`, `wo_out`,
  `moe_out_dev`); `mhc_combine` binds them directly (`_gdn/_wo/_moe` sets), so
  no block D2H or upload. FFN mixed stays in `mhc_mix_dev`; router and MoE
  gate/up GEMVs read it. MoE is all-device: expert `gate|up` are the same type
  and contiguous (`gate_b == ag`, verified all 40 layers), so one `[2*ff]` GEMV
  per expert; `silu_mul_multi.comp` does all nine SiLU*mul in one dispatch;
  `moe_reduce_mix.comp` computes the weighted sum + shared-expert sigmoid gate
  (`shexp_gate_gpu`) into `moe_out_dev`. `gdn_mix_pipe(..., ffn_mats)` fuses GDN
  attn -> combine -> FFN mHC -> router in one submit; PLE fuses its leading
  combine; `finish_head()` combines from `moe_out_dev`. Result: warm prompt
  234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0 ms/step
  (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms, decode 51.0-51.5
  ms/step (one 61.9 outlier); serve 0.849/0.576 s. Profile (traced 47.1 ms):
  gdn_ffn 25.8, qsa 3.7, ffn_mix 2.1, moe 12.0, head 2.2, ple 1.0. MoE is now
  compute/dequant-bound (~12 ms for ~320 MB IQ weights); the next big lever is
  kernel efficiency (subgroup/int8 dot, grouped IQ MoE), not launch overhead
  (build ~0.0 ms, wait ~0.3 ms/layer). vs llama GPU: 4.7-5.8x cold prompt /
  1.37-1.40x warm prompt / 3.34-3.36x decode; vs best CPU-only: cold prompt
  1.12-1.40x slower, cold decode 2.0-2.1x / total 1.25-1.43x, warm 1.40-1.46x /
  2.45-2.60x / 1.90-1.97x faster.

- **ADR-30 — GEMV small-in_dim lane utilization (round 93).** Two generic GEMV
  kernels left most lanes idle on Qwen4's small-in_dim projections: Q8_0
  (one wave per row, lane = 32-value block) used only 8/32 lanes for the mHC
  up projection (in_dim=256), and the IQ / extra-IQ kernels (lane = 8-value
  group within a 256-block) used only 16/32 lanes for MoE down (in_dim=512).
  New small paths: Q8_0 `nblocks<=8` -> 4 rows/wave x 8 lanes (one block per
  lane, shared-memory reduction), grid `out_dim.div_ceil(4)`; IQ `nblocks<=2`
  -> 2 rows/wave x 16 lanes (half-wave shared reduction), grid
  `out_dim.div_ceil(2)`; per-block bodies factored into helpers. Gain ~1 ms
  (warm 41.7 -> 40.8 ms, prompt 235 -> 228 ms): these kernels are also
  conversion/compute-bound, and BF16 head GEMV (~200 GB/s) vs quant GEMV
  (~30-40 GB/s) shows dequant is the remaining limit. An f16 mHC experiment
  (f16 copies of 80 mHC down/up matrices + `gemv_f16`, +680 MB VRAM) regressed
  to 246 ms prompt / 43.5 ms decode and drifted logits; reverted. Result:
  warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok), decode 40.6-41.0 ms/step
  (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode
  50.5-55.0 ms/step; serve 0.847/0.561 s. vs llama GPU: 4.7-5.8x cold prompt,
  1.40-1.43x warm prompt, 3.42-3.45x decode; vs best CPU-only: cold prompt
  1.11-1.38x slower, cold decode 1.87-2.14x / total 1.27-1.41x, warm
  1.44-1.50x / 2.51-2.67x / 1.95-2.03x faster.

- **ADR-31 — MTP (`blk.40`) / GPU prompt batching: assessed, deferred (round
  94).** `blk.40` contains a full MTP QSA+MoE layer and `nextn` head (29
  tensors: Q4_K attn/MoE/mHC, BF16 indexer, `eh_proj` 4096×2048, `enorm`,
  `hnorm` over hc*hidden, `hc_head_norm/down/up`). Draft step ≈3.2–3.7 ms
  (MTP layer 1.1–1.4 + lm_head ~2.0). Sequential target verification costs the
  same 40.8 ms/token, so MTP cannot speed decode without a batched
  verification forward (k=3–4 tokens) across the stateful GDN/QSA/mHC/MoE
  stack, plus state snapshot/rollback for rejected drafts, batched GEMV→GEMM
  for every target quant type, and a 41st-layer engine — estimated 3–5 focused
  rounds for ~1.2–1.35× greedy decode (tandem acceptance 2.78–2.81; llama.cpp
  #33626 1.1–1.3×; llama's own MTP is wrong on this IQ3_XXS model). Prompt
  batching needs the same batched forward (5-token demo gain small). Deferred
  with a concrete continuation plan in `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`.
  Rejected probes: BF16 PLE key/value (no gain, reverted); Q4_K r4 variants
  (`INF_GEMV_R4=0` 41.2 vs 41.1 ms -> r4 not a limiter). Phase-2 result stays:
  warm decode 40.6–41.0 ms/step, warm prompt 228–231 ms, faster than llama GPU
  on every metric.

- **ADR-32 — Muse-Glimmer layer offload: Vulkan projections/FFN/head + AVX2
  remaining layers (round 95).** For a dense 30B model (~10.4 GiB) there is no
  expert sparsity: the useful tier is a layer offload. `muse_gpu.rs` keeps the
  first `ngl` decoder layers' projections and FFN in VRAM (one 185.8 MB packed
  buffer per layer) plus an optional 924.6 MB Q5_K head; the host keeps
  attention, qk-norm, RoPE, f32 KV cache and snapshots (so prefix reuse,
  vision and DFlash2/prompt-lookup state are unchanged), and CPU prompt
  prefill / spec verify stay on AVX2. Per offloaded layer decode does three
  submits (q/k/v/gate -> host attention -> wo -> host FFN norm -> gate/up +
  `silu_mul` + down). `--ngl N` selects the split (default 31 with automatic
  fallback to a CPU head and smaller splits; 0 = CPU-only); the Q5_K head is
  also offloaded by default (`INF_MUSE_GPU_HEAD=0` keeps it on CPU and lets 36
  layers fit when VRAM is free). `gemv_iq.comp` caches the IQ3_XXS ksigns/grid
  tables in LDS (~50-59 -> ~107 GB/s), which also benefits Qwen4. Results on
  the RX 6600M: Muse decode 450-460 -> 247-259 ms/step (run, VRAM free);
  bench 278-281 ms/tok vs 490-547 CPU; under ~2.3 GiB desktop VRAM the auto
  split falls back to 27 layers + CPU head (326-334 ms/tok); ids exact (short,
  24-gen, p2 DFlash); llama b13171 Vulkan `-ngl 31` remains 200-216 ms/step.
  Deferred: GPU prompt pass, GPU attention/KV, GPU spec verify, faster IQ3_XXS
  layout. Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.99.

- **ADR-33 — Muse hybrid tuning: 2-row IQ3_XXS, greedy VRAM fit, AVX2
  attention, Q8_K-aligned GPU activations (round 96).** Follow-up to ADR-32.
  - `gemv_iq.comp` runs two IQ3_XXS output rows per wave for `in_dim > 512`
    with one 32-value x load (`iq3xxs_pair`); 4-row was slower (register
    pressure). With LDS tables this reaches ~101-106 GB/s on Muse FFN matrices
    (was ~50-59 before round 95), and benefits Qwen4 IQ3_XXS paths (oracle
    re-verified).
  - `MuseGpu::open` fits greedily: allocate layers `0..ngl` until a layer
    allocation fails, then add the Q5_K head only if it fits; one pass, no
    repeated uploads. Session default is 31 layers + GPU head when VRAM allows
    (matches CPU greedy ids on the short/p2/24-gen checks); `--ngl 40` chooses
    the max layers that fit (37 + CPU head on an empty 8 GiB card; a bit faster
    in short runs, equal in the bench average, but flips near-ties); `--ngl 0`
    is CPU-only.
  - Host attention is AVX2/FMA (`attention_avx2`, unit test vs scalar <2e-5):
    at context ~220, CPU attention stage 57 -> 37 ms/token, CPU decode 490 ->
    440 ms/step, hybrid 38-layer 300 -> 238 ms/step; long prompt prefill
    ~14.2-16.6 -> ~13.3 s. rmsnorm AVX2 was tried and reverted (flipped the
    24-gen token-20 near-tie, no speed gain).
  - GPU activations are Q8_K-quantized-then-dequantized (`q8k_dequant`), the
    same activation quantization the CPU IQ kernels use; `INF_MUSE_Q8K=0` is
    the raw-f32 A/B. Hybrid is still f32 GEMV + host f32 attention vs CPU
    integer Q8_K dots, so near-ties can flip depending on the split; `--ngl 0`
    is the strict parity reference.
  - Results (RX 6600M, ~7.3 GiB VRAM free): bench CPU 414-424 ms/tok vs default
    234-237 (1.78x) and `--ngl 40` 230-239 (1.80x); under ~4 GiB free greedy
    selected 19 layers + CPU head (362-405 vs 489-519 = 1.32x). Long context
    (~220 tokens): CPU 438-455 vs default 250-270 / 38 layers 234-242 ms/step.
    llama b13171 Vulkan `-ngl 31`: 200-216 ms/step in its quiet window (noisy
    later), so our best 218-246 is within ~5-15%. Still open: GPU attention/KV,
    GPU spec verify/prompt pass, faster CPU IQ decode.

- **ADR-34 — Muse GPU attention + VRAM KV for offloaded layers, with a
  host-attention parity threshold (round 97).** Follow-up to ADR-32/33.
  - `muse_qkprep.comp` (one workgroup per q/kv head, wave32): per-head RMSNorm
    with the layer q/k-norm weights and eps, NORM-RoPE on SWA layers, K/V write
    into the layer VRAM cache (`[cache_len][n_kv][hd]`; SWA ring slot
    `pos % cache_len`, full layers slot `pos`), and host staging copies of the
    post-norm/rope K and raw V.
  - `muse_attn.comp` (one workgroup per query head, wave32): GQA head mapping,
    online softmax (no score buffer, any ctx), causal/SWA range, sigmoid output
    gate. `FwdKernels` gains `muse_qkprep` (10 bindings, push 32) and
    `muse_attn` (5 bindings, push 28).
  - `MuseGpu::qkv_attn_wo` is one submit per offloaded layer: q/k/v/gate GEMVs
    (device outputs) -> qkprep -> attn -> `wo` (device attention -> host proj).
    Host reads proj + kout/vout only; the host KV cache is still written every
    token and stays canonical for snapshots/rollback/CPU layers. `upload_kv`
    stages the host prefix in ring order when the VRAM cache is stale (first
    GPU-attention token, threshold crossing, verify rollback, snapshot restore);
    normal decode does no KV upload.
  - Dual path: host attention below `gpu_attn_min` (default 64; env
    `INF_MUSE_GPU_ATTN_MIN`, `INF_MUSE_GPU_ATTN=0` disables) keeps round-96
    numerics and ids on short checks; GPU attention at/above it. `gpu_kv_pos`
    tracks the VRAM cache; host-mode steps mark it stale so crossing the
    threshold uploads once.
  - Greedy fit: requested `ngl <= 32` reserves the GPU head first (default 31 +
    GPU head survives a tight budget despite VRAM KV); `--ngl 40` fills layers
    first (36 + CPU head at ctx 4096 with VRAM KV; 4 MB/SWA layer, 8 MB/full).
  - Results: long ctx ~970 tokens (p2 x18, ctx 2048) CPU 328.4 ms/step (prompt
    59.2 s) vs hybrid 237.3 ms/step (prompt 58.1 s) = 1.38x, ids match; ~220
    tokens hybrid 234-260 ms/step; short-ctx bench 233-250 ms/tok vs 417-458 CPU
    (~1.8x); DFlash 14/14 (2403 ms, verify CPU); prompt-lookup 14/14 (3183 ms).
    Ring wrap at ctx > 2048 is reviewed but not yet exercised live; GPU
    prompt/spec verify and faster CPU IQ decode remain open.

- **ADR-35 — Muse batched KV sync, parallel host attention/SiLU, fixed per-step
  metric (round 98).** Follow-up to ADR-34.
  - `MuseGpu::upload_kv_all` replaces per-layer `upload_kv` (31 layers x 2
    `upload_bytes` = 62 staging allocations/submits). One HOST_CACHED staging
    buffer holds all layers' active K then V tokens (filled through the
    mapping) and one transfer submit issues batched `cmd_copy_buffer` regions.
    SWA layers stage active ring tokens in token order (`t = start..pos`) and
    copy into destination ring slots: one range when `pos < cache_len`, two
    wrapping ranges otherwise; full layers copy the contiguous prefix. The
    current token's slot is written by `muse_qkprep`. First 1k-token step:
    280 ms vs 256-260 steady (sync ~20-24 ms, was ~130 ms); 220-token sync
    ~12-19 ms (was ~50 ms).
  - `attention_heads(q, kc, vc, out, scores, h0, h1, ...)` is the shared
    per-head-range kernel (AVX2 or scalar); `attention_par` splits the query
    heads over the pool with `scores_par` (`threads * max_ctx` f32) as
    per-worker score scratch. Identical per-head math/order -> bit-identical
    (`attention_par_matches_serial`); serial below ~32 heads x 64 tokens x 128
    dim or `INF_MUSE_ATTN_PAR=0`. At 1k hybrid the `attn` stage drops 31-35 ->
    19-20 ms.
  - `forward_one` CPU-layer SwiGLU `silu(g)*u` is parallel over the pool
    (`INF_MUSE_SILU_PAR=0` disables).
  - Metric: non-spec generation's `decode_ms` covers N-1 forward passes
    (token 1 is sampled from the prefill logits). `decode_steps(tokens, spec)`
    = `max(N-1,1)` (spec: N); run/bench `decode_step avg`, `ms/tok`, `gen t/s`
    and JSON `decode_tps`/`ms_per_token` use it (`decode_steps` added). Old
    numbers undercounted per-step by N/(N-1); round-97 restated: short16
    272-280, 24-gen 265, p2 268, DFlash 2563, long 970 hybrid 316.4 vs CPU
    437.9 (1.38x ratio unchanged), bench 241-258; llama `eval time/runs`
    633.7/200-216 already per-pass.
  - Rejected (removed): GPU `unpackUnorm4x8`/`unpackSnorm4x8` + sign-nibble
    LDS table (0.565 vs 0.476 ms), db hoist (0.497), CPU `vpgatherdd`
    (18-23 vs 22-27 GB/s), CPU 2-row pair (3.77 vs 3.77 ms).
  - GPU read ceiling probe: IQ3_XXS 104-107, Q4_K 109, Q5_K 102-103, Q5_K
    head 111-112 GB/s, unchanged at 1000 iters -> ~105-112 GB/s effective
    device read bandwidth on this 6600M (desktop RX 6600 per `llm.asm`:
    197-218 GB/s, 224 spec). This makes the IQ3_XXS GEMV memory-bound here;
    llm.asm layout ideas (IQ3_XXS SoA repack, 4 rows/wave 256-thread WG,
    factored Q5_K/Q4_K formula, fused gate+up+SwiGLU, split-head attention)
    are deferred until the GPU power/memory state allows. Reports:
    `tools/ref/r99_research_llm_asm.md`, `r99_research_aidevgen.md`,
    `r99_research_prior_art.md`.

- **ADR-36 — SWA ring wrap validation and incremental KV sync for long-context
  speculation (round 99).** Follow-up to ADR-35.
  - Ring-wrap run: p2 x40 (~2160-token prompt, `--ctx 4096`) exercises SWA
    `cache_len` 2048 wrap end to end: `upload_kv_all` stages tokens 114..2160
    (pos 2161, `start = pos+1-cache_len`), copies ranges `[114, 2048)` +
    `[0, 113)` into the ring; `muse_qkprep` writes slot `pos % cache_len = 113`;
    `muse_attn` scans `114..=2161` slots. Hybrid prompt 136.4 s, steps
    332.8/277.7/283.1 ms (first includes full sync ~53 ms), ids
    `[200007,200022,140680,328]`; CPU-only prompt 155.1 s, steps
    464.2/457.5/461.9 ms, same ids -> hybrid 1.62x steady, 1.14x prompt.
    Context 2k+ vs 973 costs +12 ms GPU attention (qkv 60.6 vs 48.5) and
    +15 ms CPU-layer host attention (34.5 vs 19.8).
  - `upload_kv_all(kc, vc, from, pos)`: SWA effective start is
    `max(from, pos+1-cache_len)`; tokens staged in token order; copy runs split
    at ring wraps (<=2); full layers `[from, pos)`; no-op when `from >= pos`.
    `sync_gpu_kv` passes `gpu_kv_pos` when it is a valid position `<= pos`
    (speculative verify: only accepted draft rows are missing), else `0`
    (prefill from scratch, threshold crossing, snapshot restore; `MAX` stale).
  - Ring prompt-lookup (`--spec prompt --spec-k 4 --max-new 12`, ~2160 tokens):
    first decode step 327.9 ms (full 2161-token sync), later decode steps
    271.8-289.5 ms (delta sync); 5 drafted / 1 accepted (20%), greedy ids
    exact; at low acceptance long-ctx prompt-lookup is slower than plain decode
    (376 vs ~280 ms/token) because verify stays CPU.
  - Swap readiness: `Vulkan::new` scores "6600"/AMD discrete (picks RX 6600
    XT), VRAM fit reads `VK_EXT_memory_budget` at open, no 6600M-specific
    constants. Expected automatic uplift on the XT: GPU read ceiling 105-112 ->
    ~200-218 GB/s (`llm.asm` desktop 6600), converting the ~70 ms GPU portion
    of a 239 ms short step to ~35-45 ms; CPU 21 layers (~165 ms) then bind.
    Kernel layout work (IQ3_XXS SoA/4-row/256-WG, Q5_K head 4-row, fused
    gate+up+SwiGLU) stays queued until the measured ceiling moves; a startup
    bandwidth probe can choose layouts if needed. `r99_research_ds4.md` report
    added (no Vulkan/Windows/IQ3_XXS; MTP predictor cache-only prefill,
    chained verify, in-kernel state snapshots, draft-head subset, DSpark
    scheduler, ABBA/CI methodology are the transferable ideas).

- **ADR-37 — Research-derived IQ3_XXS SoA repack + 256-thread WG kernels
  (round 100).** Follow-up to ADR-36 and `r99_research_llm_asm.md`.
  - Round 98's IQ3_XXS kernel read 105-112 GB/s on this 6600M; `m0` shows the
    device-local copy ceiling is 125.77 GB/s, so the gap was kernel load/shift
    pressure. Applied the llm.asm layout:
    - `repack_iq3xxs_soa` at Muse layer load: row -> `[d: 2*nb][qs: 64*nb]
      [gas: 32*nb]` in place (same 98 B per 256-block; even nb 26/78/16 keeps
      qs/gas/aux 4-aligned). Q4_K wk/wv untouched; odd nb errors.
    - `gemv_iq3_soa.comp`: 256-thread WG = 8 wave32 subgroups, 2 rows/wave
      sharing the 8-vec4 x slice (16 rows/WG), LDS tables once/WG, 8 q3 index
      bytes = 2 u32 loads + aux 1 u32 load (was 12 byte-word loads), local
      `p0/p1` per 32-weight group then row add -> bit-identical.
    - Generic `gemv_iq.comp` also 256-thread WG (8 waves; 16 rows/WG pair,
      8 rows/WG single) with tables once/WG; `dispatch_gemv` grids updated.
    - New ignored test `muse_iq3_soa_matches_generic` (0 diff in_dim
      6656/19968/4096/1024); `muse_gemv_bench` `INF_MUSE_GPU_BENCH_SOA=1`.
  - Bench N=200 same window: gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s),
    down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s), wq 0.161 -> 0.146 ms
    (64.7 -> 71.6). IQ3_XXS read now at the 125.77 GB/s copy ceiling.
  - End-to-end default: short16 225.7 ms/step (was 238.5-241.4; CPU 410.6 ->
    1.82x; ids exact), 24-gen 222.8, p2 231.2, 220 tokens 224.8/231.4/236.6
    (prompt 12.04 s), lookup 14/14 2957 ms, DFlash 14/14 2050 ms; short ffn
    stage 155-180 (was 170-193). Qwen4 re-verified after generic IQ 256-WG:
    ids/logits exact, 57.1 ms/step (was 60.0). Tests: engine 45 + 10 ignored.
  - Remaining research items: Q5_K head 4-row/factored (8.45 ms @109.5), Q4_K
    256-WG/factored (109.9), split-head `muse_attn`, fused gate+up+SwiGLU, GPU
    batched prefill/verify, CPU spin pool, Qwen4 DLD/FR-Spec/MTP. On the RX 6600
    XT rerun `INF_MUSE_GPU_BENCH_SOA=1`, test 4 rows/wave + fused gate+up.

- **ADR-38 — Q4_K 256-thread WG; Q5_K row-batching negative; Qwen4 GDN
  coalesced state and adaptive expert cache (round 101).**
  - `gemv_q4_k_r4.comp`: 256-thread WG = 8 waves x 4 rows = 32 rows/WG, grid
    `ceil(out_dim/32)`; bit-identical. Bench: Q4_K ffn gate/up 0.678 -> 0.619
    ms/gemv, 110.3 -> 121.1 GB/s (+9.8%); wk 0.127 -> 0.094 ms.
  - Q5_K 2/4-row experiments regressed on the 6600M (4-row/256-WG ffn 1.280 ms,
    head 12.58 ms; 2-row 1.003/9.02 ms vs 1-row 0.883/8.35 ms) - VGPR/spill
    pressure; reverted. 1-row stays; retry with factored terminal/repack or on
    the XT. Bench additions: Q8_0 12288x2048 132.5 GB/s (copy ceiling); Q6_K
    2048x4096 64.7; IQ4_XS 12288x2048 68.9; BF16 2048x2048 30.9.
  - Qwen4 `q35_delta` state transposed to `[layer][hv][i][j]` so thread j's
    i-loop accesses consecutive j across lanes (coalesced); `q35_delta_ck`
    keeps checkpoint `[hv][i/4][j][4]`; `q35_delta_restore` writes transposed;
    per-thread arithmetic order unchanged -> bit-identical. GDN 25.0 -> ~13.0
    ms; Qwen4 decode 57.1 -> 45.6 ms (48-gen 42.5 ms), prompt 225 -> 169 ms;
    ids/logits exact; qwen4exp test compares transposed state.
  - Qwen4 expert cache slots now from `VK_EXT_memory_budget` (free - 512 MiB
    reserve), capped so cache data < 4 GiB (MatRef.off / kernel w_byte_off are
    u32; 109-slot auto choice wrapped offsets -> NaN; 4.8 GiB full staging
    upload also failed): 90 slots on 8 GiB, env `INF_QWEN4_CACHE_SLOTS`,
    table-only upload via `upload_bytes_at`, alloc fallback halves slots.
    90 vs 64 slots over 48 gen: 42.5 vs 42.6 ms -> MoE (~20 ms) is ~570 small
    GEMV launches/token (~35 us each), not expert DMA. Next: batched expert
    GEMV (grid z / per-expert weight offsets, shared x or per-expert x slots).
  - Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
    qwen35 ck/restore updated consistently but not live-run (no Qwen35 model
    locally); Qwen4 exercises q35_delta.

- **ADR-39 — Batched expert GEMV for Qwen4 MoE (grid z = expert) and the
  expert-DMA bottleneck (round 102).**
  - `gemv_iq_batch.comp` / `gemv_iq_extra_batch.comp` are direct transforms of
    `gemv_iq` / `gemv_iq_extra`: grid z = expert; `w0..w7` push byte offsets
    into the bound W buffer; `x_base/x_stride` in vec4 units; `o_base/
    o_stride` in float units; per-row math/lane mapping unchanged ->
    bit-identical. Push 68 B / 64 B; 3 / 4 bindings.
  - `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch` (per-expert x/y
    rules, z = n_exp); Qwen4 prebuilds 4 batch sets and runs 8 routed gate/up
    in one launch + 8 routed down in one launch (19 -> 7 GEMV launches/layer;
    shared Q8_0 experts unchanged; fallback for >8/non-IQ;
    `INF_QWEN4_NO_MOE_BATCH=1` restores).
  - Qwen4 ids/logits exact; 24-gen ids identical batch vs no-batch; 48-gen
    A/B 42.2/42.0 vs 42.4/42.6 ms (~0.4 ms/token, ~1%) -> launches are only
    ~1-2 us.
  - Slot sweep (16 gen, `INF_QWEN4_CACHE_SLOTS`): 90/24/8/1 =
    44.9/52.4/71.0/93.6 ms -> expert DMA ~6.5 GB/s PCIe; steady ~1.25
    misses/layer = ~50 MB/token = ~7.6 ms/token at 90 slots. MoE non-DMA
    ~14 ms = small-kernel GPU work + per-layer barriers/submit.
  - Next: split cache into two <4 GiB buffers (u32 offset cap: 90 -> ~125
    slots on 8 GiB; usage ~5.7 of 7.21 GiB), fused gate+up+SwiGLU, transfer-
    queue down-copy overlap (`submit_async`/`wait_fence`), GDN fusions, opt-in
    DLD top-6. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6,
    tokenizer 2.

- **ADR-40 — GPU submit polling (`PollSync`) and opt-in DLD (round 103).**
  - `PollSync` (engine lib): after queued compute work, append a memory barrier
    (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`; compute|transfer
    -> compute) and a 1-thread `WRITE_VALUE` marker kernel writing a monotonic
    seq into 16 B of `DEVICE_COHERENT|HOST_VISIBLE|HOST_COHERENT` memory;
    submit; CPU polls the marker (`submit_poll_wait`, ~26 us vs ~54 us fence
    round-trip) then calls `wait_fence` for API safety. Fence fallback when
    unsupported / `INF_GPU_POLL=0`; one timeout disables polling for the object.
  - Qwen4: all 11 compute submits use it; 48-gen poll 38.6/39.0/38.9/39.6 vs
    fence 42.0/41.6/42.4/43.2 ms (~3.5 ms/token, 8%); prompt 157.5 ms; exact
    ids/logits. Muse wired then reverted: short16 poll/fence 232.4/251.9 vs
    229.3/243.4 ms under load (no gain; Muse's per-submit GPU work hides fence
    wake latency).
  - `INF_QWEN4_DLD=k` (1..7, default off): keep top-k of 8 experts, renormalize
    weights (GPU + CPU paths); reduce push `n_used=ids.len()`; shared slots
    unchanged. DLD6 48-gen 37.2/37.2 vs off 41.2/42.5 ms but greedy diverges at
    token 5 and loops; DLD7 diverges at token 7. Lossy experimental knob only.
  - Diagnostics: `INF_QWEN4_MOE_NODMA=1` (stale cache, timing only) 36.7 vs
    42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench`
    `INF_MUSE_GPU_BENCH_BURST=N`: true kernel times Q8_0 12288x2048 0.133 ms/
    201 GB/s, IQ3_XXS ffn 0.385/132, Q4_K ffn 0.495/151; expert gate/up
    0.008-0.013 ms, down 0.008-0.009, Q8_0 shared 0.009-0.010.
  - Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.

- **ADR-41 — Qwen4 fused GDN delta+gnorm and fused gate+up+SwiGLU (round 104).**
  - `q4_delta_gnorm.comp`: Qwen4-only fusion of `q35_delta` + `q4_gnorm` in one
    128-thread/V-head WG; bindings W,Y,ALPHA,BETA,STATE,OUT=gn,Z=gdn_qkvz@conv_ch;
    36 B push adds norm_f32. Pass-1 decayed-state store kept: recomputing it
    in pass 2 drifted logits 1-2 ulp (bitcast and plain variants), so rejected
    to keep bit-identity. `gdn_delta_gnorm_set`; `gdn_mix_pipe` +
    `gdn_step_pipe`; `INF_QWEN4_GDN_OLD=1` fallback; qwen35/Muse kernels
    unchanged.
  - `gemv_iq_gateup.comp` (from gemv_iq via `tools/ref/gen_gateup.py`): 256-
    thread WG/8 waves; grid x=ceil(ff/8), z=expert; wave computes gate row r
    and up row r from the fused [2*ff, hidden] cache matrix (up at +gate_b)
    sharing x, writes SiLU(gate)*up to X slot e row r; 64 B push (w0..w7,
    gate_b, in_dim, out_dim, ty, tab, o_base, o_stride, n_exp).
  - `gemv_q8_gateup.comp`: shared Q8_0 gate+up+SwiGLU, one wave32/row, x slice
    reused, writes X slot 8; 16 B push (g_off, u_off, in_dim, out_dim).
  - `moe()` fused path for <=8 experts, gemv_iq gate type, shared Q8_0:
    30/40 layers (IQ3_S 18, IQ2_S 9, IQ3_XXS 3); extra-IQ 10 layers keep old
    batch+shared+silu; 5 kernels/2 barriers vs 7/3; `INF_QWEN4_NO_GATEUP_FUSE`
    fallback. Both exact (ids/logits; 24-gen ids).
  - 48-gen A/B (loaded desktop): gate/up 38.3/38.2/38.1 vs 38.3/38.3/38.4;
    GDN 38.7/38.3 vs 38.8/38.8; combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 ms
    (~0.1-0.3 ms/token). Launch/barrier count is no longer the limiter.
  - Negatives: LFU cache misses identical to LRU (reverted; steady misses
    compulsory at 90 slots); decay-write recompute 1-2 ulp (rejected). NODMA:
    expert DMA ~6.0 ms/token; MoE non-DMA is small-kernel row work (~50-70
    GB/s effective); GDN near DRAM floor (12.6 ms). Qwen4-shape burst bench
    added. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.

- **ADR-42 — 8-row routed-down batch, fixed shared Q8 fusion, deferred MoE
  submit (round 105).**
  - `gemv_iq_down8.comp` (gen_down8.py): small-in_dim routed IQ down batch; 8
    rows/wave (2 halves x 4 rows), x slice loaded once per ib per half and
    reused via `iq_block_dot_x`; 17 u32 push, grid ceil(out/64) x n_exp,
    16-lane in-order reduction -> bit-identical. 0.0519-0.0547 -> 0.0348-0.0361
    ms/layer; 48-gen ~0.8-1.0 ms/token; `INF_QWEN4_NO_DOWN8=1` fallback.
  - `gemv_q8_gateup.comp`: low-register rewrite (d0/d1 per block, direct x
    loads, local s0/s1, a0 += s0) -> 0.0361 -> 0.0175-0.0184 ms/layer.
  - Deferred MoE: `moe_cmd` (2nd command buffer same pool), `moe_fence`,
    `moe_pending`; `moe()` records into `moe_cmd`; defer default (off under
    trace or `INF_QWEN4_MOE_DEFER=0`) ends and `submit_async`s; next pipe's
    marker/fence wait provides ordering on the compute queue; next `moe()`
    waits/resets fence; non-defer uses `poll.finish(moe_cmd, moe_fence)`.
    `moe_gate_dispatch` takes cmd (fixes shared/extra fallback recording into
    self.cmd). 48-gen defer 35.1/36.5/37.3 vs sync 37.7/37.8/38.7 ms (~1.3-1.6
    ms/token); prompt 144.7 vs 157.5; exact ids/logits, 24-gen exact, poll-off
    exact.
  - mHC fusion (`mhc_down_lo`, `mhc_up_mixed`) tried and reverted: 0.0164 vs
    0.0160 and 0.0164 vs 0.0151 ms/stage (slightly slower; tiny separate
    kernels are nearly free).
  - New ignored microbench `qwen4_moe_kernels_bench` (burst): old routed
    gate/up+silu 0.0884-0.0904 vs fused 0.061-0.064; shared 0.0143-0.0157 vs
    0.0175-0.0184; down 0.0519-0.0547 vs down8 0.0348-0.0361; shared down
    0.0094-0.0111. Tests: engine 45 + 11 ignored, gguf 7, model 1, serve 6,
    tokenizer 2.

- **ADR-43 — GPU-decided MoE (top-8 + LRU cache + device cache fill) and
  deferred GDN/QSA-ffn submits (round 106).**
  - `moe_select.comp`: 256-thread shared-memory top-8 (logit desc, id asc
    ties); lane 0 computes top-8 softmax (+ optional DLD k renorm) and the
    exact host-LRU-equivalent cache update; writes per-layer meta (64 u32):
    gate_off[8], down_off[8], ids[8], miss_mask, n_used, slots[8], ws bits,
    miss_count. The single-thread version cost 12.1 ms/token; parallel
    select ~0.2-0.5 ms.
  - `moe_cache_copy.comp`: uvec4 arena->cache fill for misses (5 bindings,
    20 B push; grid ceil(max matrix bytes/4096) x 24; 7.09/6.98 GB/s = PCIe
    ceiling; arena imported `TRANSFER_SRC|STORAGE_BUFFER`).
  - Dev GEMV variants from `gen_dev_moe.py` (`gemv_iq_gateup_dev`,
    `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev`; grid z=8; offsets/n_used
    from meta) + `moe_reduce_mix_dev` (n_used/ws from meta). Shared fused/down
    and extra-layer shared path unchanged.
  - `Qwen4Gpu`: `router_dev`/`mhc_router_logits_set`, `moe_meta`,
    `cache_ids_dev`/`cache_tick_dev`, select/copy/dev sets, `moe_clock`, an
    8-slot async ring (`ring_acquire`/`ring_submit`), `record_moe_gpu`,
    `gdn_layer_gpu` (whole GDN layer deferred), `qsa_ffn_moe_gpu` (deferred
    after host QSA attention); `gdn_delta_gnorm`/`dispatch_dev` take a cmd.
  - `qwen4_cpu`: `gpu_moe` default; QSA host attention still syncs (10
    qsa_mix waits); syncs/token ~51 -> ~13. `INF_QWEN4_HOST_MOE=1` or
    `INF_QWEN4_GPU_TRACE=1` restore the r105 host top-k/cache path.
  - 48-gen A/B: GPU **33.7/34.3** vs host r105 35.5/35.9 ms (also 33.9-34.2
    vs 35.2-36.7; ~1.8-2.5 ms/token); prompt neutral 289-292 ms (copy-bound).
    Greedy ids exact (8/24/48-gen; 24-gen identical); logits drift 2-3e-6
    (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) from
    GPU exp vs CPU expf in the softmax (ws <= 1.49e-8; CPU-model ids/cache
    exact over 20 near-tie steps; DLD6 exact ids/tail). `INF_GPU_POLL=0` ids
    exact; trace old path; `INF_QWEN4_DLD=6` works; `INF_QWEN4_MOE_STATS=1`
    miss counts (320 cold, then 20-65/token steady on 90 slots).
  - Tests: engine 45 + 12 ignored (new `qwen4_select_copy_bench`), gguf 7,
    model 1, serve 6, tokenizer 2.

- **ADR-44 — QSA attention on GPU and one host wait per token (round 107).**
  - `qsa_prep.comp` (7 bindings, 32 B push): raw-key 4-cell ring + block
    mean/RMSNorm/RoPE pooling, indexer query rows, K norm+RoPE into K history
    at `pos`, raw V into V history, q_n + sigmoid gate; host-precomputed
    `theta^(-2j/64)` frequencies in a device buffer (matches CPU `powf`);
    GPU cos/sin.
  - `qsa_select.comp` (3 bindings, 20 B push): dense shortcut `sel=0..n-1`
    for n_cells <= top_k+kpool-1 = 2051 (all cells attended); sparse indexer
    scores in shared memory + parallel rank (score desc, index asc), top 512
    pools in rank order, tail cells + sentinel.
  - `qsa_attend.comp` (5 bindings, 16 B push, grid 16): one WG per query
    head; GQA 8, hd 256, scale 0.0625, sigmoid gate -> `qsa_attn`.
  - `Qwen4Gpu`: `QsaGpuCfg`, `qsa_norms` (768 f32/layer), `qsa_rope_inv`,
    fixed scratch, `prepare_qsa(ctx)` (ctx-sized K/V history + pool state),
    `wo_qsa_set`, `record_qsa_attn`, `qsa_layer_gpu` (whole QSA layer in one
    deferred ring submit); `write_residual_deferred`, `ple_pipe_deferred`
    (single PLE layer) -> only `finish_head` waits per token.
  - `open_with_ctx`/`qsa_ctx_hint`: cache auto-shrinks for QSA state
    (ctx 16384 -> 76 slots + 660 MiB; 4096 -> 88 + 165; 2048 -> 90 + 83;
    32768 -> 59 + 1320). `INF_QWEN4_HOST_QSA=1`/ctx>32768/alloc failure ->
    round-106 host QSA + `qsa_ffn_moe_gpu`.
  - Validation: ignored `qsa_gpu_bench` dense 8 tokens 6e-8, sparse 2100-cell
    history 2.8e-7 vs CPU, sel sets equal (one near-tie pool rank swap).
    Greedy ids exact 8/24/48-gen (`gpu==host` 48), 30-token prompt 16-gen
    identical; logits 17.591297/16.203794/16.121712 vs r106 17.591293/
    16.203793/16.121712 (+4e-6/+1e-6/0); bit-exact host path unchanged.
  - Perf: 48-gen GPU QSA cache 76 **32.3/32.4** vs r106 default (host QSA
    cache 90) 34.0/34.2 ms (host cache 76 33.6); prompt 284 vs 288 ms ->
    ~1.7-1.9 ms/token. Remaining: GQA-shared long-context attention (8x less
    K/V traffic at the top-k limit ~650 MB/token), MoE cachemiss copy (~6-8 ms;
    >90 slots needs u64 offsets), bit-exact only via host path.
  - Tests: engine 45 + 13 ignored (new `qsa_gpu_bench`), gguf 7, model 1,
    serve 6, tokenizer 2.

- **ADR-45 — QSA K/V history f16 then q8_0 (rounds 108-109).** K/V history is
  no longer f32. Round 108 packed half2 (one u32 word = 2 values): 660 -> 340
  MiB at ctx 16384 (cache 76 -> 83 slots), 680 MiB/75 @32k; greedy ids exact,
  logits drift ~1.3e-4. Round 109 made q8_0 the default: per KV head row 8
  blocks of 32 values, each block = f32 scale + 32 signed int8 (9 words,
  1.125 B/value), cell 144 words; state 200 MiB @16k (cache 87) / 400 MiB @32k
  (cache 82). `INF_QWEN4_QSA_KV=f16` selects the f16 shaders/buffers
  (`qsa_prep_f16`, `qsa_attend_f16`); `prepare_qsa` logs the format. Accuracy:
  greedy ids exact 8/24/48-gen and 30-token prompt; q8 logits drift
  -0.018/-0.031/-0.033 short context (up to ~0.4 at 2058-token prefill, ids
  identical); f16 ~1.3e-4; host fallback bit-exact. Bench dense 9.7e-4 (q8) /
  1.2e-4 (f16), sparse 6.4e-7 / 2.4e-7.
- **ADR-46 — GQA-shared attention: validated but not enabled (round 110).**
  `qsa_attend_gqa` (grid 2, local 256, forced wave32 => 8 subgroups/heads per
  KV head, shared-decoded `s_k`/`s_v`, online softmax, q8 only) matches 16-WG
  to <=3.7e-7 dense n=600 / 8.4e-7 sparse vs CPU, but is slower on RX 6600M
  (2 CUs + 2 barriers/cell; 16-WG q8 K/V already served by L1/L2/Infinity
  cache): 2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms decode at 2058
  tokens. Default stays 16-WG; `INF_QWEN4_QSA_GQA=1/auto` opts in. Sparse
  >2051 validated end-to-end on a 2058-token prompt: host f32 127.3 s/96.5 ms,
  GPU q8 60.5 s/35.5 ms, f16 62.6 s/37.4 ms, GQA 64.9 s/39.8 ms; identical
  greedy ids `[561,6511,314,9338,369,11751,13,561]`; raw logits differ
  0.1-0.5 across runs (long-prefix/MoE near-tie sensitivity).
- **ADR-47 — Qwen4 prompt-prefix reuse via full-state snapshots (round 111).**
  `Q4SN` v1 serializes: 16-word header (magic/version/pos/tokens/layers/qsa_n/
  ctx/kvw/fmt/maxpools/n_gdn/conv_bytes/delta_bytes/ple_bytes), tokens, GDN
  conv + delta per recurrent layer (30 layers: 2.9 MiB conv + 60 MiB delta),
  PLE conv history, QSA K/V cells `0..pos`, completed pooled blocks + 4-cell
  raw ring per QSA layer. Staged copies via reusable 16 MiB host-cached buffer;
  restore writes + transfer->compute barrier; layout validated. `Qwen4Cpu`/
  `Runner` snapshot hooks; `Session` no longer forces `reuse=0`. Save ~40 ms /
  restore ~15 ms; ~67 MiB short prefix, ~270 MiB at full 16k. Serve: identical
  prompt `cached_tokens=17` (315 vs 1199 ms), turn2 13/40 (1264 vs 2057 ms),
  long-prefix 64/90 (1060 vs 3400 ms), content identical to fresh replay.
  Host fallback modes keep full replay (`supports_state_snapshot()==false`).
  Limits: re-tokenized assistant text stops LCP at header boundary; GDN state
  dominates snapshot size/time; snapshot store in host RAM.

- **ADR-48 — femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1 (round
  112).** A new model family: 24 physical layers (prelude 0..5, core 6..17 x3
  passes = 48 cache slots, postlude 18..23), hidden 2304, 24 q / 8 kv heads x
  128 (no RoPE; relative bias `attn_rel` + `attn_rel_bias` + per-query sinks +
  qk/rel L2 clip + sigmoid output gate; full layers log-scaled tau), 128
  experts top-8 with sigmoid routing + `exp_probs_b` bias + route_scale 8 +
  SiTU, shortconv k=4, depth-attention residual mix, loop cross-pass control
  MLPs, softcap 30, vocab 201024 padded / 200058 usable. PTQ1_0 (ggml type
  143): 128-weight/28-byte blocks, ternary {-1,0,+1}, 1.75 bpw. Hadamard
  folding: 193 folded weights (per-weight block sizes 32 ffn_down / 1024
  attn_output / 256 otherwise; signs 1152/2304/3072) + inverse-after-lookup
  `token_embd`; forward `H(D x)`, inverse `D(H z)`, output.weight folded.
  Added `inf-gguf` PTQ1_0 dequant, `Inkling2Config`/`PrismConfig`, tokenizer
  `pre=inkling2` + `ignore_merges`, `femto_prism.rs`, `femto_cpu.rs` +
  `Runner::FemtoCpu` + `Session::open_femto`. Validated against a locally
  patched llama.cpp master `70138320` oracle (upstream lacks per-weight prism
  blocks/attn_rel/inkling2 whitelist): prompt1 greedy 8/8 ids exact, "Hello"
  16/16 exact, chat start exact; first-step logits r=0.999970, mean|diff|
  0.028, top-20 20/20 (residual = oracle q8_0 expert activation quantisation
  vs our f32). CPU-only (~4.3 s/token warm, 16 threads; cold first prefill
  ~125 s for 5.76 GiB); no Vulkan/serve/bench/vision/tool parser yet; `flow`
  not femto-aware; snapshots <=256 positions.
