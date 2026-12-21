### 2.29 Round 25: CPU-share of missed MoE experts (Q4_K/Q6_K; +1.46x on Q4_K_M)

**Implementation.** Stage-0 spike (round 24) showed AVX2 Q4_K GEMV is 1.5x slower
than a 6.9 GB/s upload per expert single-threaded, but a batched 16/8-expert
multi-thread run reaches 0.36-0.44x upload time. Round 25 turns that into an
opt-in decode path:

- `crates/inf-engine/src/cpu_share.rs`: AVX2+FMA and scalar Q4_K and Q6_K row
  dot products, plus a persistent worker pool (per-worker mpsc channel, workers
  spawned once per MoeEngine). Work is split into `GateUp` (act[r] = silu(gate.x)
  * (up.x)) and `Down` (out[r] = down.act) row-range tasks, so one or two missed
  experts per layer can still occupy several worker threads. `--cpu-share <n>`
  selects n workers (0 = off, default off).
- Arena: the host arena pointer vector now also covers the fallback (non-imported)
  path (kept for CPU reads and freed in Drop), so expert weights are directly
  readable from host RAM for every layer.
- `MoeEngine`: `resolve_and_stage_ex(..., allow_cpu)` assigns missed experts on
  CPU-capable layers (gate/up/down all Q4_K/Q6_K; all 48 layers of Qwen3-30B
  Q4_K_M) to the CPU: `slots[i] = u32::MAX`, no slot allocation, no staging/
  upload; the expert is counted as a cache miss. Hits always stay on the GPU;
  non-CPU misses use the existing LRU slot + upload path. Policy: engage when a
  layer has at least `INF_CPU_SHARE_MIN` misses (default 2), take at most
  `INF_CPU_SHARE_MAX` experts per layer (default 1); both env-overridable.
- `append_pre_attn` copies the ffn-norm input `xn` (h f32 = 8-10 KB) to a mapped
  host buffer together with the router readback. Qwen3 decode branches to
  `decode_token_qwen_cpu_share` when `cpu_share > 0`: per layer, phase A submits
  the GPU FFN for hits/uploaded misses asynchronously; the CPU pool computes the
  CPU-assigned missed experts from the host arena while the GPU runs; after a
  fence wait the weighted CPU outputs are folded into an h-float host partial,
  copied to the device and added (`x += partial`, new `set_add_cpu` + `cpu_dx_*`
  buffers), then the next layer's pre-attn/router (or final head) is submitted.
  Layers without CPU experts use one command (copies + FFN + next pre-attn).
- Auto-disable: if no MoE layer has CPU-capable expert types (e.g. Qwen3-30B
  IQ3_XXS, ERNIE), `--cpu-share` logs `[moe] cpu-share: no Q4_K/Q6_K expert
  layers ...; disabled` and the normal decode path runs (no regression). IQ3_XXS
  /IQ3_S/IQ4_XS CPU kernels and the ERNIE CPU-share loop are the next step.
- `MoeStats` adds `cpu_experts` / `cpu_ms`; summary appends
  `, cpu N experts (X ms)` when nonzero; `INF_CPU_SHARE_DEBUG=1` prints per-token
  total/gpu-wait/cpu/uploaded; `INF_CPU_SHARE_MIN/MAX` override the policy.

**Correctness.**
- Qwen3-30B-A3B-Q4_K_M, p2, `--kv q8 --ctx 4096 --expert-cache-mib 3500`,
  64-gen: greedy ids identical between baseline and `--cpu-share 4` (64/64);
  ids also identical in all 16-gen policy sweeps and 8-gen spot checks.
- Kernel unit tests `q4k_avx2_matches_scalar` and `q6k_avx2_matches_scalar` pass
  (AVX2/FMA vs scalar, two-block random rows, relative 1e-2). `cargo test
  --workspace` passes.
- CPU FP arithmetic differs from the GPU kernels in general (different summation
  order); on the deterministic p2 prompt the 64-token greedy output matched
  exactly, but this is not claimed bitwise for arbitrary near-tie prompts.

**Performance (same window; Q4_K_M, p2, ctx 4096, kv q8, cache 3500 MiB = 24
slots/layer, 64-gen; baseline gen includes the same prompt/cache state):**

| config | gen 64 | t/s | ms/tok | uploaded MB | hit% | notes |
|---|---|---|---|---|---|---|
| baseline | 5864.5 ms | 10.9 | 91.6 | 24507 | 62.5 | 24 slots/layer |
| `--cpu-share 4` (default min2/max1) | **4009.6 ms** | **16.0** | **62.7** | **18991** | 62.4 | **1.46x**; CPU 2045 experts, 1473.7 ms CPU wall overlapped; gpu-wait 28.1 ms |

Policy sweep (16-gen, same config; baseline 1020.3 ms / 63.8 ms/tok):
`max=8` (all misses on eligible layers) 80.7 ms/tok; `max=2` 65.2 ms/tok;
`max=1` **56.4-57.3 ms/tok** (4T), 65.5 (2T), 65.6 (6T), 61.1 (8T); `min=1,max=1`
63.1 ms/tok. Why the cap matters: in-engine CPU work per 30B Q4_K_M expert is
~0.67 ms wall vs 0.42 ms to upload 2.92 MB at 6.9 GB/s, so computing a whole
burst of 7 misses per layer exceeds the GPU FFN window and becomes the critical
path; one CPU expert per multi-miss layer hides under the GPU/attention/upload
work while still removing ~22% of upload bytes. The same CPU pool is idle during
GPU-only phases, so the default is deliberately conservative.
Q4_K_M again needed `--expert-cache-mib 3500` (24 slots/layer, 2 slot buffers) in
this window; the default 5632 MiB auto-fit failure from round 24 persists
(40->39 slots then small host alloc failure). With 24 slots, Q4_K_M decode is
strongly upload-bound (~208 MB per processed token in baseline), which is why
CPU-share pays there; the profiled 30B IQ3_XXS (high hit, ~36 MB/tok) has little
upload to remove and its IQ layers are not CPU-capable yet. ERNIE (5.21 MiB
experts, no profile, 34 slots/layer) is the most upload-bound case (~79 MB per
processed token / ~216-255 MB per generated token) and is the next CPU-share
target once IQ3_S/IQ3_XXS/IQ4_XS CPU kernels are added.

**Next:** IQ3_XXS/IQ3_S/IQ4_XS CPU GEMV kernels + ERNIE CPU-share loop; reduce
per-layer pool dispatch overhead (per-worker channels, one task set per phase);
then qwen35moe/MTP and qwen4exp/split-GGUF.

