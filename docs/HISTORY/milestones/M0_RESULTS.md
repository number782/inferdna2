> **ARCHIVED milestone report (M0-M5, historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# M0 results — hardware spike

Date: 2026-12-17. Machine: Radeon RX 6600M (`gfx1032`, 8 GiB, heap reports 7.98 GiB),
AMD proprietary 26.11.2, Vulkan 1.4.315, Ryzen 7 5700X, 96 GB RAM, Windows.
Raw output: [m0_run.txt](m0_run.txt). Reproduce: `cargo run --release -p inf-cli -- m0`.

## Summary

| Area | Measured |
|---|---|
| Device / queues | compute = QF1 (4 queues), transfer = QF2 (2 queues), separate; QF0 graphics+compute+transfer×8 |
| Subgroup control | default `gl_SubgroupSize=64`; with required 32 → **32**, `subgroupAdd` verified |
| 32 KiB LDS | pipeline with exactly 32 768 B shared memory creates and runs |
| fp32 FMA | **4.40 TFLOPS** |
| fp16x2 FMA | **2.6–3.0 TFLOPS** (slower than fp32 on this driver; not a speed path) |
| int8 `dotPacked4x8AccSatEXT` | **21.5–24.4 TOPS** (≈5× fp32) |
| PCIe upload (staging→VRAM) | **6.93 GB/s**, flat from 1 MiB to 256 MiB chunks |
| PCIe download (VRAM→staging) | **7.15 GB/s** |
| External-memory-host DMA | import works (min alignment 4096); **6.93 GB/s**, no CPU copy needed |
| Device-local copy (copy engine) | **124–132 GB/s** aggregate read+write |
| Compute / transfer overlap | 97.2–97.7 % of the shorter task hidden with separate queues (concurrent 9.74 ms vs sequential 19.2 ms) |
| Readback sync per layer | fence **75 µs**, timeline semaphore **76 µs**, device-coherent poll **35 µs** |
| 48-layer sync overhead | 3.60 ms (fence), 3.65 ms (timeline), **1.67 ms (coherent poll)** |

## Raw tables

### Subgroups
```
default     : gl_SubgroupSize={64} expected=64 subgroupAdd_ok=true -> OK
required 32 : gl_SubgroupSize={32} expected=32 subgroupAdd_ok=true -> OK
```

### ALU (256 groups × 64 lanes = 16 384 threads)
```
fp32 FMA      : iters=   200000  time=    5.955 ms  rate=4402.30 GFLOPS
fp16x2 FMA    : iters=   500000  time=   86.778 ms  rate=3020.85 GFLOPS
int8 dot4     : iters=   500000  time=   10.724 ms  rate=24443.47 GOPS
```
A second run gave fp16x2 2.57 TFLOPS and int8 dot4 21.5 TOPS; both are reported as
ranges. fp16x2 has 8 independent accumulators, so latency is not the explanation —
the driver/compiler does not turn `f16vec2` FMA into a 2×-rate packed instruction
here.

### PCIe (transfer queue, pinned host-visible staging → device-local)
```
1 MiB             :  256 copies, 268435456 B, time= 38.680 ms ->  6.94 GB/s
2.86 MB (expert)  :   89 copies, 266846208 B, time= 38.490 ms ->  6.93 GB/s
4 MiB             :   64 copies, 268435456 B, time= 38.767 ms ->  6.92 GB/s
8 MiB             :   32 copies, 268435456 B, time= 38.780 ms ->  6.92 GB/s
16 MiB            :   16 copies, 268435456 B, time= 38.865 ms ->  6.91 GB/s
single 256 MiB upload  : time= 38.756 ms -> 6.93 GB/s
single 256 MiB download: time= 37.566 ms -> 7.15 GB/s
```
`DEVPKEY_PciDevice_CurrentLinkWidth = 16`, `CurrentLinkSpeed = 4` (Gen4 x16) is
reported by Windows, yet the effective copy bandwidth is ~7 GB/s in both directions
and independent of chunk size/path. Treat **~7 GB/s** as the budget on this machine;
the XT on a different link may be higher (re-measure on the target card).

### External memory host
```
2.86 MB (expert): imported host buffer, locked=false, 89 copies, time= 38.511 ms -> 6.93 GB/s
8 MiB           : imported host buffer, locked=false, 32 copies, time= 38.738 ms -> 6.93 GB/s
min_imported_host_pointer_alignment = 4096
```
`VirtualLock` failed (locked=false) but the pages were touched and resident. Import
still gave full bandwidth and skips the CPU→staging memcpy.

### Device-local copy
```
128 MiB copy: time= 2.156 ms -> 124.49 GB/s (read+write)
```
Second run 132 GB/s. This is the copy engine aggregate; a read-only shader may do
better — measure in M1/M2 when the GEMV/attention kernels exist.

### Overlap
```
busy alone (compute queue)      :  9.656 ms
copy alone (64 MiB, transfer q) :  9.760 ms
sequential (same queue)         : 19.179 ms
concurrent (both queues)        :  9.743 ms
overlap: 9.436 ms saved vs sequential (97.7% of the shorter task hidden)
```

### Sync (200 iterations each; values verified)
```
fence wait              : 74.98 us/round-trip  (48 layers -> 3.60 ms/token)
timeline semaphore wait : 76.10 us/round-trip  (48 layers -> 3.65 ms/token)
device-coherent poll    : 34.89 us/round-trip  (48 layers -> 1.67 ms/token)
```
"Round-trip" includes recording the command buffer, submitting, waiting, and
observing the result (the poll variant times submit→value seen, then waits the fence
outside the timer).

## Findings and plan changes

1. **PCIe is ~6.93 GB/s, not the 10.5 GB/s assumed in the first draft.** The
   bandwidth model and acceptance targets are revised (below). Pure-GPU decode is
   PCIe-bound; hit rate is everything. The XT must be re-measured.
2. **`VK_EXT_external_memory_host` works** with 4 KiB alignment and the same
   bandwidth as the staging ring. Decision: the arena path DMAs directly from an
   imported host buffer (no CPU copy, no staging ring) when available; keep a
   staging-ring fallback for drivers where import fails. `VirtualLock` failed, so
   the arena stays pageable — touch it at load and keep the 96 GB host as margin.
3. **Device-coherent host memory works** (`DEVICE_COHERENT_AMD` types exist) and
   polling the top-8 readback is ~2× faster than fence/timeline waits. Decision:
   per-layer routing readback uses a device-coherent mapped buffer with poll; the
   fence/timeline path stays as fallback. Expected sync cost: **~1.7 ms/token**.
4. **Separate transfer and compute queues hide ~97 % of transfer behind compute.**
   Confirms the main overlap assumption; prefetch and prefill double-buffering are
   worth building.
5. **fp16x2 arithmetic is slower than fp32 here (2.6–3.0 vs 4.4 TFLOPS).** Do not
   design around a 2× fp16 rate. Use **int8 dot4 (21.5–24.4 TOPS)** for prefill
   GEMM; for decode GEMV the kernels are bandwidth-bound, so dequantise to fp32
   (or fp16) and FMA at fp32 rate. KV cache may still be stored fp16/q8 for
   memory, but arithmetic should be fp32-accumulated.
6. **Forced wave32 works** (required subgroup 32) with valid subgroup reduction;
   all engine kernels will set it. Default is wave64.
7. **32 KiB workgroup LDS works at the exact driver-reported limit**; no
   `STRATA_VK_SMEM_LIMIT`-style override is needed for M2 tiles. A 48 KiB opt-in
   experiment is optional and deferred.
8. **VRAM copy bandwidth is 124–132 GB/s aggregate**; read-only kernel bandwidth
   is still to be measured. With 16K q8 KV (0.86 GB read/token), attention alone is
   at least ~4–7 ms/token at this bandwidth.
9. **Heap sizes:** VRAM heap 7.98 GiB, host-visible heap 76.74 GiB. Memory types
   exist for device-local host-visible (BAR) and host DEVICE_COHERENT|UNCACHED;
   the budget plan (0.40 margin, 1.30 static, 0.30 workspace, 0.06 staging,
   0.80 KV → ~5.1 GiB expert slots) still holds, with ~7.98 GiB available.

## Revised performance expectations (16K, Q4_K_M, warm)

Constants: active expert bytes/token `A = 1.10 GB`; measured PCIe `B = 6.9 GB/s`;
fixed per-token overhead `F ≈ 10–15 ms` (16K attention + resident weight reads +
sync; measured precisely in M1/M2). `T ≈ (1−h)·A/B + F`.

| hit rate h | expert bytes/token | PCIe time @6.93 GB/s | est. decode (F=12 ms) | est. tok/s |
|---:|---:|---:|---:|---:|
| 0.30 | 0.77 GB | 111 ms | ~123 ms | ~8 |
| 0.50 | 0.55 GB | 80 ms | ~92 ms | ~11 |
| 0.65 | 0.39 GB | 56 ms | ~68 ms | ~15 |
| 0.80 | 0.22 GB | 32 ms | ~44 ms | ~23 |
| 1.00 | 0 | 0 | ~12 ms | ~80 (ceiling) |

- **Decode:** minimum viable **8 tok/s**; target **10–15 tok/s warm**; stretch **20–25+**
  (requires hit rate ≥ 75–80 % or higher effective bandwidth).
- **Prefill:** per 2048-token chunk, cold-expert traffic ≈ 12.5 GB → 1.8 s transfer;
  int8-dot4 GEMM at ~8 effective TOPS → ~1.4 s compute; overlapped → **~900–1100
  tok/s** (with a 4096 chunk, up to ~1400). A first fp32/fp16 GEMM path alone lands
  around 400–600 tok/s. Target: **600–900 tok/s**, stretch 1200+.
- **Sync overhead:** 1.67 ms/token with coherent polling.
- **Consequence:** with a 5.1 GiB expert cache (~1,780 slots, 29 % of experts) the
  workload is feasible only if routing skew (and calibration) yields ≥ 50 % hits;
  `inf calibrate` becomes a required, not optional, feature. If measured hit rate
  stays below ~40 %, the CPU cold-expert fallback experiment (M6) should be pulled
  forward before further kernel tuning — but pure-GPU remains the default.

## Follow-ups

- Re-run `inf m0` on the actual RX 6600 XT and record its PCIe/VRAM numbers.
- Measure a read-only VRAM bandwidth kernel and an fp16-storage GEMM to refine `F`.
- In M3, measure real Qwen3-30B-A3B expert hit rate under 5 GiB cache and calibrate
  the prefetch policy from that data.
