# Qwen4 Q6_K host-decided MoE path — optimization report (2026-12-27)

Branch `q4-hostmoe` (worktree `tools/ref/scan_work/q4_hostmoe_wt`, base `f1747c6`,
commit **`ff602f3`**).
Scope: the **host-decided** Qwen4 MoE path (`INF_QWEN4_HOST_MOE=1`), i.e. host
top-k + host expert-cache lookup + per-expert Q6_K GEMVs + deferred submit.
Root owns the GPU-decided Q6_K path in main; `q4-cpufast` owns CPU-share of
missed experts. This branch is independent and defaults to **unchanged
f1747c6 behavior** (new kernels are opt-in).

## TL;DR

- **The host-decided path is PCIe-bandwidth-bound on expert-cache misses.**
  At 32 slots/layer, 32-token decode at ctx 4096 averages **62.1 misses/token**
  (hit rate 0.806; steady last-10 52.5, hit 0.836) = **152.9 MB DMA/token**.
  That is **~25 ms/token at ~6.4 GB/s**, ~46% of the 54.5 ms/token step.
  Non-MoE work is ~26 ms/token; the MoE GEMV kernels themselves are ~3 ms.
- **Fused/batched Q6_K kernels were implemented and validated bit-identical,
  but are ~1.3% slower in A/B** (1716–1725 ms vs 1697–1700 ms for 32 gen), so
  the default stays the per-expert path; the fused path is opt-in
  (`INF_QWEN4_Q4_MOE_FUSE=1`). Decode is DMA-bound, not dispatch-bound.
- **Direct-from-host-arena GEMV is a dead end**: shader reads from imported
  host RAM run at ~5.9 GB/s (same as DMA) but every access would cross PCIe;
  all-direct measured 157 ms/token (6.3 tok/s), 5× slower than the cache.
- **Cache-policy simulations** (on the real access trace): online pinned
  hot-set saves only ~6–10% of misses at 32 slots; 41 slots saves 31%, 48 slots
  38%. More slots is the only meaningful DMA lever in this path.
- **Slot ceiling (quiet desktop, this box)**: 38 slots loaded and ran; 40 and
  41 failed `vkAllocateMemory` → silent CPU fallback (0.4 tok/s). 32 is safe;
  36 was observed to load slowly when other GPU work was active.
- Recommended big lever for this path: **CPU-share of missed experts**
  (`q4-cpufast`) or root's GPU-decided Q6_K path. This branch provides the
  instrumentation to measure both (misses/DMA bytes per token) and the
  opt-in fused kernels if a hit/miss split is later useful.
- Parity caveat: the host-decided path's greedy text on the near-tied
  `"The capital of France is"` continuation is `" Paris. The capital of Spain
  is Madrid. …"`, which differs from the GPU-QSA dev path / llama
  (`"…France is not London…"`). The lead attributes this to host QSA KV
  (f32) vs GPU QSA KV (q8_0) at a near-tie branch. All parity claims below are
  **within the host-decided path** (baseline f1747c6 == this branch).

## Changes (commit on `q4-hostmoe`)

Files:

- `crates/inferdna2-engine/src/qwen4_gpu.rs`
  - `HostMoeTokenStats` + `hm_stats` field + `take_host_moe_stats()`.
    Counts hits/misses/DMA bytes/per-layer misses and host MoE time in
    `Qwen4Gpu::moe`; optional per-call access trace.
  - Fused Q6_K routed dispatch in `moe()` behind `INF_QWEN4_Q4_MOE_FUSE=1`:
    one `q4_moe_gateup_q6k` (gate+up+SiLU, all ≤8 experts), one
    `gemv_q8_gateup` (shared gate+up+SiLU → X slot 8; bit-identical to the
    two Q8_0 GEMVs + `silu_mul_multi`), one `q4_moe_down_q6k` (all ≤8 experts),
    one shared down GEMV. 20 GEMV/SiLU dispatches per layer → 4.
    Descriptor sets: `q4_gateup_cache_set`, `q4_down_cache_set`,
    `q4_gateup_direct_sets`, `q4_down_direct_sets`.
  - `INF_QWEN4_HOST_MOE_DIRECT=1` experiment: read all routed experts from the
    imported host arena with the fused kernels (no DMA/cache).
  - `INF_QWEN4_MOE_SKIP=1` timing diagnostic: skip the whole MoE block
    (stale output) to attribute the non-MoE share.
- `crates/inferdna2-engine/src/qwen4_cpu.rs`: per-token
  `[qwen4-hostmoe] pos=… hits=… misses=… hit_rate=… dma_mb=… host_ms=…` line
  when `INF_QWEN4_HOST_MOE_STATS` is set (`=2` also prints per-layer misses).
- `crates/inferdna2-kernels/src/lib.rs`: register `q4_moe_gateup_q6k`
  (4 bindings, 76 B push) and `q4_moe_down_q6k` (3 bindings, 48 B push).
- `shaders/q4_moe_gateup_q6k.comp`, `shaders/q4_moe_down_q6k.comp`: batched
  Q6_K kernels over `n_exp` (grid `(out_dim/2, 1, n_exp)`, wave32 = 2 rows of
  one expert, flattened `(row, block)` slots and per-row dot order copied from
  `gemv_q6k_r2`; gate/up share X loads; SiLU uses the `silu_mul_multi`
  expression; down writes raw acc into O slot e so `moe_reduce_mix` still
  applies `ws[e]`; output is arithmetically identical to the per-expert
  `gemv_q6k_r2` pair + `silu_mul_multi` / per-expert down).

No tracked docs/tools changed; no main-tree edits; no push.

## How to enable / diagnostics

```powershell
$env:INF_QWEN4_HOST_MOE = '1'
$env:INF_QWEN4_CACHE_SLOTS = '32'        # 38 fits when desktop VRAM is quiet; 40/41 fail
# diagnostics (all safe, no behavior change):
$env:INF_QWEN4_HOST_MOE_STATS = '1'      # per-token misses/DMA/host time (=2: per-layer)
$env:INF_QWEN4_HOST_MOE_TRACE = 'S:\work\inf\tools\ref\scan_work\trace.txt'  # slow (~+2-3 ms/tok)
# opt-in experiments (default off):
$env:INF_QWEN4_Q4_MOE_FUSE = '1'         # fused batched Q6_K gateup/down (~1.3% slower here)
$env:INF_QWEN4_HOST_MOE_DIRECT = '1'     # direct-from-host arena; requires Q4_MOE_FUSE=1 (5x slower; validation only)
$env:INF_QWEN4_MOE_SKIP = '1'            # timing only, wrong output
$env:INF_QWEN4_MOE_NODMA = '1'           # existing timing-only flag
```

Build: `$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'; cargo build --release -p inferdna2-cli`
(two new shaders compile via `inferdna2-vulkan/build.rs`).
Engine test binary compiles (`cargo test --release -p inferdna2-engine --lib --no-run`).
The full test suite was not run in this window to avoid GPU contention with the
lead/bench/q4-mtp runs; the default path executes no new GPU code (all new
branches are env-gated), and the fused/direct paths were validated end-to-end
by the identical 32-token greedy ids above.

## Measurements

All runs: `c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`, greedy, `--raw --token-ids`,
ctx 4096 unless noted, GPU runs serialized via `gpu_lock.py`. Baseline binary saved as
`tools/ref/scan_work/q4_hostmoe_baseline.exe` (copied from main at f1747c6, 19,809,792 B).
Host CPU/GPU load matters a lot: early runs of the *same* config were 15–20% slower
(1866/1916 ms) while other agents were rendering/benchmarking; the clean A/B below was
interleaved.

### Interleaved A/B, 32 gen, ctx 4096, 32 slots (`q4_hm_ab_*.log`)

| run | gen 32 | avg decode | tok/s | prompt 5 tok |
|---|---|---|---|---|
| nofuse 1 (default) | 1699.9 ms | 54.8 ms | 18.2 | ~480 ms |
| nofuse 2 (default) | 1696.7 ms | 54.7 ms | 18.3 | ~480 ms |
| fuse 1 (`Q4_MOE_FUSE=1`) | 1724.5 ms | 55.6 ms | 18.0 | ~480 ms |
| fuse 2 (`Q4_MOE_FUSE=1`) | 1716.2 ms | 55.4 ms | 18.1 | ~480 ms |

Fused: **+0.7 ms/token (≈ -1.3%)**. Profile medians (fuse vs nofuse,
`q4_hm_fuse32.log`/`q4_hm_nofuse32.log`): step 54.6 vs 53.5; attn 41.6 vs 40.9
(gdn 29.2 vs 29.8, qsa_proj 10.5 vs 10.7); head 4.8 vs 4.7; moe-host bucket
1.5 vs 1.9 ms; host_ms 1.13 vs 1.51 ms. So batching cut host time ~0.4 ms and
dispatches 20→4/layer, but the GPU time did not drop (the fused gateup kernel
is 2× the work/wave and likely register-limited; decode is DMA-bound anyway).

### Where the ~54.5 ms/token goes (clean runs)

| config | decode avg | tok/s | note |
|---|---|---|---|
| default (32 slots, fused off) | 54.7 ms | 18.2–18.3 | `q4_hm_ab_nofuse_*.log` |
| `MOE_NODMA=1` (8 gen warm-ish, clean) | 30.2 ms | 29.0 | `q4_hm_nodma32_8.log`; stale experts; gdn 17.1, qsa_proj 4.0, head 3.2, ple 1.1, ffn_mix 2.0, moe-host 1.7 |
| `MOE_SKIP=1` (32 gen) | 28.5 ms avg / 26.2 median | 35.1 | `q4_hm_skip32.log`; gdn 13.8, qsa_proj 2.7, head 3.0, ple 1.1, ffn_mix 2.1, moe-host 0.5 |
| `HOST_MOE_DIRECT=1` (all 320 experts from host arena) | 159.9 ms | 6.3 | `q4_hm_direct32.log`; gdn 105.7, qsa_proj 35.6; ids identical |

Derived (32 slots, clean): **non-MoE ≈ 26 ms**, **MoE ≈ 28.5 ms** of which
**DMA ≈ 25 ms** (62.1 misses × 2.58 MB = 152.9 MB at ~6.4 GB/s), MoE GEMVs
≈ 3 ms, host top-k/cache/submit ≈ 1.5–2 ms. `MOE_NODMA` 8-gen run was taken
in a quiet window and is the cleanest kernel-only sample; a later NODMA run
(`q4_hm_nodma32.log`) was polluted by external GPU/CPU stalls (a 293 ms step).

### Cache hit/miss instrumentation (32 gen, 32 slots, `q4_hm_inst32_32.log`, trace `q4_hm_trace32.txt`)

Pre-token misses (all 40 layers, 320 accesses/token): prefill tokens
320, 211, 267, 156, 147; decode: 123, 85, 133, 95, 71, 63, 88, 71, 47, 83, 54,
53, 44, 70, 57, 33, 67, 49, 40, 38, 50, 49, 37, 60, 93, 38, 31, 63, 51, 40,
51, 61. Decode average **62.1 misses/token** (152.9 MB/token), steady
(last 10) **52.5** (hit 0.836). The trace run itself is ~+2–3 ms/token slower
(per-call file append) and is not a timing run.

### Cache policy / slot simulations (validated against the trace)

The simulator reproduces the measured 32-slot LRU miss count exactly
(1988 misses / 32 gen = 62.1), so the trace is representative for this prompt.
Decode-window misses per token:

| slots | LRU (current) | online pinned hot-set (K=24–32) | retrospective top-N (upper bound) |
|---|---|---|---|
| 24 | 91.7 | 84.9–88.6 | — |
| 32 | 62.1 (steady 51.3) | 57.3–58.2 (steady 45–46) | top-24 38.1, top-32 18.7 |
| 41 | 42.6 (steady 28.2) | 42.2–42.4 | top-41 6.7 |
| 48 | 38.3 | — | — |
| 64 | 37.2 | — | — |

- Pinned hot-set (top-K by access count, min count 2, evict non-pinned LRU):
  ~6–10% fewer misses at 32 slots. Not implemented: modest gain, short trace
  window, cross-prompt staleness risk, and CPU-share would likely supersede
  admission policy.
- LFU / "static" (admit only if count > victim count) ≈ LRU on this trace.
- Direct-read + promote-on-reuse (admit only on 2nd/3rd access, direct-read
  the rest) was simulated and is **worse** in PCIe bytes (e.g. 32 slots,
  promote at 2: 79 direct + 42 promotion = 121 reads/token vs 62) because
  delayed admission lowers the hit rate. Not pursued.
- Retrospective top-N shows the routing is highly skewed (top-32 could cover
  93%), but online policies cannot learn it fast enough from 32 tokens.

### Slot probes (quiet-ish desktop, `q4_hm_probe_slots*.log`)

| slots | load / result | note |
|---|---|---|
| 32 | 16–17 s | safe baseline |
| 36 | 43.5 s load (contended), 4-gen 5.9 tok/s | contaminated by other GPU jobs; not a valid timing |
| 38 | 16.2 s load, 4-gen 14.8 tok/s (includes warm-up) | loads and runs; cache 3741 MiB |
| 40 | init failed → CPU fallback 0.4 tok/s | `vkAllocateMemory` 11 KB fail |
| 41 | init failed → CPU fallback | same; auto-fit previously picked 41 once |

The cache is ~103 MiB per slot (40 layers × 2.58 MB); 38 slots = 3.74 GiB.
Expected DMA saving at 38–41 slots: misses 62 → ~42–45/token → ~6–8 ms/token
(~12–15% faster) **if** VRAM allows. 40/41 did not fit under current desktop
load. Keep 32 as the safe default; 38 is the ceiling with a quiet desktop.

## Correctness / parity

- Baseline 8-gen ids on `"The capital of France is"` (ctx 4096, 32 slots):
  `[11751, 13, 561, 6511, 314, 17163, 369, 23327]` → `" Paris. The capital of
  Spain is Madrid"` (matches the documented f1747c6 result).
- 32-gen ids: `[11751, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511,
  314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13, 561, 6511,
  314, 32208, 369, 77916, 13, 561, 6511]` → `" Paris. The capital of Spain is
  Madrid. The capital of Germany is Berlin. The capital of Italy is Rome. The
  capital of Portugal is Lisbon. The capital"`.
- **Identical 32-gen ids** for: baseline exe (f1747c6), worktree default
  (instrumented, fused off), worktree fused (`Q4_MOE_FUSE=1`), and
  worktree `HOST_MOE_DIRECT=1` (fused kernels reading arena directly) — the
  last is a strong check that the fused kernels match the cache/per-expert
  path bit-for-bit.
- Fused kernels were designed to be arithmetically identical to the
  per-expert `gemv_q6k_r2` + `silu_mul_multi` / per-expert down (same
  flattened `(row, block)` schedule and expression order as
  `gemv_q6k_r2.comp`, same SiLU expression as `silu_mul_multi.comp`), so
  greedy parity is expected on other prompts too.
- **Not run** (lead asked to stop GPU probes): 61-token-prompt parity through
  the opt-in fused path. The default path does not execute any new GPU code
  (only env-gated stats), so it is unchanged from f1747c6; prior f1747c6
  evidence (61-token prompt, `"The capital of Germany is"` → `" Berlin"`,
  CPU-reference parity) still applies to the default path.
- Near-tie caveat: host-decided/QSA-host greedy output (`"…Spain is Madrid"`)
  differs from the GPU-QSA dev path / llama (`"…France is not London…"`) after
  `"The capital of"`, likely host QSA KV f32 vs GPU QSA q8_0 at a near-tied
  country choice. Do not compare tokens across those paths; compare within the
  host-decided path, as done here.

## Remaining bottlenecks / recommendations

1. **PCIe miss DMA ≈ 25 ms/token (46% of decode) at 32 slots** — the dominant
   cost and the only host-path lever with big upside. Options, in order:
   - **CPU-share of missed experts** (`q4-cpufast`): compute missed experts on
     the CPU thread pool directly from the host arena (no PCIe) and add the
     partial on GPU; expected floor ~26–30 ms/token (~33 tok/s) if the pool
     keeps up. The instrumentation here (misses, DMA MB, per-layer misses) is
     exactly what is needed to measure it; the `HOST_MOE_DIRECT` result
     (~5.9 GB/s shader/PCIe read) confirms the miss bytes are the wall.
   - **More slots**: 38–41 saves 30–35% of misses (~6–8 ms/token) when VRAM
     allows. Auto-fit already tries; 40/41 currently fail under desktop load.
   - **GPU-decided Q6_K path** (root, main): removes the per-layer host
     top-k/readback sync and enables GPU QSA/snapshots/batch prefill, but its
     cache-fill DMA is the same 160 MB/token at 32 slots, so combine with
     CPU-share or more slots for the full win.
2. **Non-MoE ≈ 26 ms/token**: GDN ≈ 14 ms (not host-MoE scope; 30-ish layers),
   head ≈ 3 ms, QSA proj ≈ 2.7 ms, PLE 1–3 ms, ffn_mix 2.1 ms, host top-k/cache
   1.5–2 ms. Even a perfect MoE would leave ~26 ms (≈38 tok/s ceiling).
3. **Prefill** is token-by-token in host-MoE: 5 tokens ≈ 480 ms (first token is
   320 misses = 787 MB ≈ 130 ms). 61-token prompt ≈ 3.4 s (f1747c6 doc).
   CPU-share should help prefill most (early tokens are almost all misses).
4. **Fused kernels**: keep opt-in only; no win on this box. If a future
   hit/miss split or CPU-share wants a "hits-only" batched kernel, the
   existing `q4_moe_gateup_q6k`/`q4_moe_down_q6k` can be adapted (they need a
   `kidx` slot map because hits are a subset of the 8 routing slots).
5. Direct-from-host GEMV: measured ~5.9 GB/s, same as DMA; only conceivably
   useful for the miss subset to hide the ~3 ms kernel time, but needs an
   admission redesign; not worth it given CPU-share/GPU-Q6K.

## Artifacts

- Baseline binary: `tools/ref/scan_work/q4_hostmoe_baseline.exe`.
- Logs: `q4_hm_ab_{fuse,nofuse}_{1,2}.log` (clean A/B), `q4_hm_inst32_32.log` +
  `q4_hm_trace32.txt` (misses/trace), `q4_hm_nodma32_8.log`, `q4_hm_skip32.log`,
  `q4_hm_direct32.log`, `q4_hm_fuse32.log`, `q4_hm_nofuse32.log`,
  `q4_hm_base32.log`, `q4_hm_probe_slots{36,38,40,41}.log`,
  `q4_hm_build_final.log`.
- Analysis scripts: `q4_trace_analysis.py`, `q4_sim2.py`, `q4_sim3.py`,
  `q4_sim4.py`, `q4_prof_an2.py` (in `tools/ref/scan_work/`).
- Worktree: `tools/ref/scan_work/q4_hostmoe_wt`, branch `q4-hostmoe`.

## Integration notes

- Merge order with `q4-cpufast` / root's GPU-decided Q6_K work: my edits touch
  `Qwen4Gpu::moe` (uses `self.hm_stats`, `q4_*` sets, env branches), the
  `Qwen4Gpu` struct/constructor, `qwen4_cpu::step_inner` (stats print),
  `inferdna2-kernels/src/lib.rs`, and two new shaders. The instrumentation and
  opt-in branches are independent of cache/MoE policy; if CPU-share rewrites
  `moe()`, keep `hm_stats` counters (hits/misses/DMA bytes) around the new
  miss path and keep the `q4_*` sets only if the fused path is kept.
- Default path behavior is f1747c6; no quality/output change unless
  `INF_QWEN4_Q4_MOE_FUSE=1` (bit-identical ids) or diagnostic flags are set.
