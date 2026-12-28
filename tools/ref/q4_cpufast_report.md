# Q6_K CPU expert FFN — llama-style Q6_K × Q8_K AVX2 path

**Owner:** `q6k-cpu-fast` (subagent of `lead`)
**Worktree:** `S:\work\inf\tools\ref\scan_work\q4_cpufast_wt` (branch `q4-cpufast`)
**Commits:** `d52386f` — `cpu_share: llama-style Q6_K x Q8_K AVX2 expert FFN path`; `a627738` — `cpu_share: fused small-batch expert task + optional worker spin window` (branch tip; parent `f1747c6`). The main tree already has `d52386f` applied; `q4_cpufast_cpu_share.patch` is the incremental `d52386f -> a627738` diff (504 insertions: fused task + spin window + small-batch bench).
**Files changed:** `crates/inferdna2-engine/src/cpu_share.rs` only (+1552 / −3). No `lib.rs`, `qwen4_gpu.rs`, `qwen4_cpu.rs` or `session` edits.
**Patch for the main tree:** `S:\work\inf\tools\ref\scan_work\q4_cpufast_cpu_share.patch` (incremental diff vs the *current* main working-tree `cpu_share.rs`; `git -C S:\work\inf apply --check` succeeds). Commit `d52386f` also contains main's previously uncommitted `CpuPool::submit`/`wait` + `bench_q6k_cpu_pool` (the worktree base `f1747c6` lacked them); main has since applied that state, so only `a627738` is in the patch.
**Bench log:** `S:\work\inf\tools\ref\scan_work\q4_cpufast_bench.log`
**Build note:** needs `INF_GLSLANG=S:\work\inf\tools\glslang\bin\glslang.exe` (pre-existing vulkan build-script requirement).

---

## 1. Bottom line

* Implemented `q6k_q8k_dot_avx2` (port of `ggml_vec_dot_q6_K_q8_K`, AVX2 branch), `Q8KAct` activation quantization matching `quantize_row_q8_K_ref`, an exact-integer scalar reference, and pool-integrated tasks `CpuTask::GateUpQ6KQ8` / `CpuTask::DownQ6KQ8`.
* **Per-expert Q6_K FFN (gate 512×2048 + up 512×2048 + down 2048×512, 2.46 MiB weights), 64 experts > 32 MiB L3, 8 threads, latest run:**
  * old f32 kernel: **0.145–0.155 ms** sequential, **0.087–0.110 ms** layer-batched (main-tree bench shape/constant bytes: 0.143–0.162 ms);
  * new integer kernel: **0.087–0.096 ms** sequential (4 chunks), **0.071–0.075 ms** layer-batched; best measured **0.0711 ms** (8t, 8 chunks).
  * **Like-for-like 8t sequential speedup 1.5–1.7×; layer-batched 1.2–1.5×; vs the 0.162 ms main-tree baseline 1.7–2.3×; single thread 3.3–3.4×.**
  * 105 experts/token: **7.5–9.2 ms** (old main-tree baseline 15.0–17.0 ms); 320/token: **22.7–27.9 ms** (old baseline 45.8–51.7 ms).
* **Memory-bound:** effective **34–36 GB/s** at 8 threads vs a measured contiguous streaming-read ceiling of **32.1 GB/s** (8t) / 24.5 GB/s (1t). The kernel is at the box's DRAM limit; further SIMD tuning (multi-row, VNNI, AVX-512) has no room on this 5700X.
* **Correctness:** AVX2 integer kernel vs exact-integer scalar reference max rel. error **7.5e-7**; integer kernel vs f32 dot on Q8_K-dequantized activations **1.5e-6**. Pooled AVX2 vs scalar 6e-6 abs on full FFN.
* **Small-batch / pool latency (commit `a627738`):** added fused `CpuTask::ExpertQ6KQ8` (gate/up -> in-task barrier -> Q8_K act -> down, **one submit + one wait**), `q6k_fused_chunks(threads, nm)`, and optional worker spin (`INF_CPU_SHARE_SPIN_US`). Per-layer CPU pool time at 8 threads, hot / after a 1 ms idle gap: **0.043–0.071 ms at nm=1**, 0.094–0.175 at nm=2, 0.266–0.348 at nm=4, 0.586–0.648 at nm=8 (old two-stage f32: 0.11–0.15 / 0.22–0.27 / 0.45–0.53 / 0.92–0.99). **Pool wake latency is only ~10–50 µs on this box** (not 0.5–1.5 ms); the rest of the 0.5–1.5 ms/layer seen in `moe_cpu_share` must be `read_host` / GPU-part-1 wait / mapped copy / contention — instrument those separately (§6).
* **Accuracy/greedy risk:** the only error is the lossy Q8_K activation quantization (same approximation llama.cpp CPU-MoE uses). Realistic synthetic full FFN: out **1.83% rel-L2**, max abs 0.54. Real Qwen3-30B-A3B Q6_K `ffn_down_exps` rows (768-wide): aggregate **1.55% rel-L2**, max abs 0.137 (RMS 3.66), worst near-zero row 73% rel. Error sources: x quantization ~1.0% rel-L2, act quantization ~1.6% rel-L2 on the down output. Must be A/B'd on real Qwen4 ids/logits before defaulting; keep an env fallback to the f32 variants (they still compile and pass their tests).

---

## 2. API / integration notes (for `Qwen4Gpu::moe_cpu_share`)

Public items added to `cpu_share` (all reachable as `crate::cpu_share::…`):

```rust
pub struct Q8KBlock { /* d: f32, qs: [i8;256], bsums: [i16;16], repr(C), 292 B */ }
pub struct Q8KAct { /* Vec<Q8KBlock> + dim */ }
impl Q8KAct {
    pub fn quantize(x: &[f32]) -> Self;      // x.len() % 256 == 0 (asserts)
    pub fn dim(&self) -> usize;
    pub fn blocks(&self) -> &[Q8KBlock];
    pub fn as_ptr(&self) -> *const Q8KBlock; // for the tasks below
    pub fn dequant(&self, out: &mut [f32]);  // diagnostics/tests
}
pub const Q6K_Q8K_CHUNKS: usize = 4;
pub fn q6k_fused_chunks(threads: usize, nm: usize) -> usize; // nm=1..8 @ 8t -> 8,4,2,2,1,1,1,1

pub enum CpuTask {
    // unchanged: GateUp {..}, Down {..}, plus IQ paths / supported() etc.
    GateUpQ6KQ8 { gate: *const u8, up: *const u8, h: u32, xq: *const Q8KBlock,
                  act: *mut f32, row_start: u32, row_end: u32 },
    DownQ6KQ8   { down: *const u8, ff: u32, actq: *const Q8KBlock,
                  out: *mut f32, row_start: u32, row_end: u32 },
    /// Fused gate/up -> in-task barrier -> act Q8_K quant -> down; one submit + wait.
    ExpertQ6KQ8 { gate, up, down, h, ff, xq, act, out,
                  gate_row_start, gate_row_end, down_row_start, down_row_end,
                  barrier: *const AtomicUsize, chunks: u32 },
}
```

* `GateUpQ6KQ8`: gate **and** up must be Q6_K, `xq` points at `h/256` blocks; computes `act[r] = silu(gate·x) * (up·x)` in f32 (SiLU stays f32, same `silu()` as old path). Quantize `x` **once per layer** and share `xq.as_ptr()` across all missed experts.
* `DownQ6KQ8`: down must be Q6_K; `actq` points at `ff/256` blocks; `out[r] = down_row · act`. Quantize `act` **once per missed expert** after stage 1.
* **Mixed stages work independently** because `act` is f32 between stages:
  * gate/up Q6_K + down Q4_K → `GateUpQ6KQ8` then old `Down` (f32 `act`);
  * gate/up Q4_K (or mixed) + down Q6_K → old `GateUp` then `Q8KAct::quantize(act)` + `DownQ6KQ8`;
  * all Q6_K → both new variants.
* **Lifetime/safety:** raw `xq`/`actq` pointers must stay valid until the pool has finished those tasks (`CpuPool::run`, or `submit` + `wait`). Keep `Q8KAct` values in scope across the `wait`. `Q8KAct` is a plain `Send + Sync` Vec; `CpuTask` already has `unsafe impl Send`.
* **Runtime dispatch:** AVX2+FMA checked once per task (`is_x86_feature_detected!`); scalar fallback `q6k_q8k_dot_scalar` otherwise. No VNNI/AVX-512 paths: the Ryzen 7 5700X (Zen 3) has only AVX2+FMA, so they would never execute here.
* **Fused small-batch task (`ExpertQ6KQ8`):** recommended for the hybrid MoE layer path (see §7). One pool submit + one wait per layer instead of two; in-task per-expert atomic barrier (`chunks` tasks per expert) replaces the host-mediated GateUp -> Down gap and lets the whole CPU FFN overlap the GPU hit/shared-expert command buffer. Caller contract: each expert gets `chunks = q6k_fused_chunks(threads, nm)` tasks with a fresh `AtomicUsize(0)` barrier (`&barriers[i] as *const AtomicUsize`, kept alive until wait); disjoint gate/up and down row ranges; `xq`, `act` (per-expert ff f32), `out` stay alive. With `chunks` a divisor of the pool thread count, all `chunks` tasks of an expert are in the same round-robin wave, so the barrier cannot deadlock; `nm > threads` uses `chunks = 1` (barrier target 1, safe). Gate/up and down are both Q6_K in this task.
* **Worker idle spin (`INF_CPU_SHARE_SPIN_US`, default 0):** after finishing a job, `CpuPool` workers poll their channel for this many microseconds before blocking. 200-500 µs removes most wake latency for small inter-stage/inter-layer gaps at modest CPU cost; 1000-2000 µs keeps workers hot across ~1 ms gaps (cold ≈ hot) but burns 8 workers while waiting (measure end-to-end; can contend with the Vulkan driver/main thread). 0 = old blocking behavior.
* **Chunking / threads (measured):** use `Q6K_Q8K_CHUNKS = 4` chunks per expert per stage (rows_per = `ff.div_ceil(4)` = 128 for gate/up, `hidden.div_ceil(4)` = 512 for down). Four chunks already saturate DRAM and cut worker wakeups; 8–16 chunks cost ~10–20 µs of extra sequential latency and gain nothing. **Pool threads: 8** is the sweet spot (4 is nearly as good and slightly better for large batches; 16 adds wake latency without bandwidth). Root's current default `available_parallelism()` is 16 logical — prefer 8 for this pool.

Sketch for `moe_cpu_share` (minimal diff from the current main-tree version):

```rust
// stage 1
let xq = if nm > 0 && e.gate_ty == GgmlType::Q6_K && e.up_ty == GgmlType::Q6_K {
    Some(crate::cpu_share::Q8KAct::quantize(&x_host))
} else { None };
let chunks = crate::cpu_share::Q6K_Q8K_CHUNKS;
let rows_per = ff.div_ceil(chunks).max(1);
for (i, &k) in miss_ks.iter().enumerate() {
    // ...
    let mut r0 = 0;
    while r0 < ff {
        let r1 = (r0 + rows_per).min(ff);
        match &xq {
            Some(q) => jobs.push(CpuTask::GateUpQ6KQ8 {
                gate: gptr, up: uptr, h: hidden as u32, xq: q.as_ptr(),
                act, row_start: r0 as u32, row_end: r1 as u32,
            }),
            None => jobs.push(CpuTask::GateUp { /* as today */ }),
        }
        r0 = r1;
    }
}
let n1 = pool.submit(jobs); // xq stays alive
// ... GPU work / wait(n1) ...
// stage 2 (after wait(n1))
let actqs: Vec<Q8KAct> = if e.down_ty == GgmlType::Q6_K {
    (0..nm).map(|i| Q8KAct::quantize(&mact[i * ff..(i + 1) * ff])).collect()
} else { Vec::new() };
let rows_per = hidden.div_ceil(chunks).max(1);
for (i, &k) in miss_ks.iter().enumerate() {
    // ...
    match actqs.get(i) {
        Some(aq) => jobs.push(CpuTask::DownQ6KQ8 {
            down: dptr, ff: ff as u32, actq: aq.as_ptr(), out,
            row_start: r0 as u32, row_end: r1 as u32,
        }),
        None => jobs.push(CpuTask::Down { /* as today */ }),
    }
}
let nm2 = pool.submit(jobs); // actqs stays alive
// ... wait(nm2), copy mout to cpu_o_host as today ...
```

Note: stage 1's fallback must keep the old `rows_per = ff.div_ceil(threads)` shape if you want the old f32 path at its best (old path is compute-bound and likes 8 chunks); using 4 chunks for old is only ~5–10% worse sequentially but was actually faster in layer-batched mode. Either is fine; `chunks` may be `min(threads, 8)` for old, `4` for new.

`cpu_share` itself reads only `INF_CPU_SHARE_SPIN_US` (worker idle spin window, default 0). Suggested root-side toggle for A/B: e.g. `INF_QWEN4_CPU_SHARE_Q8K=0` selects the old f32 `GateUp`/`Down` path; default on after ids/logits pass.

**Fused one-submit variant (recommended for the layer path; see §7 for numbers):**

```rust
let chunks = crate::cpu_share::q6k_fused_chunks(threads, nm);
let barriers: Vec<std::sync::atomic::AtomicUsize> =
    (0..nm).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
let mut jobs = Vec::with_capacity(nm * chunks);
for (i, &k) in miss_ks.iter().enumerate() {
    // gptr/uptr/dptr for expert ids[k], act = mact[i*ff..], out = mout[i*hidden..]
    let rg = ff.div_ceil(chunks);
    let rd = hidden.div_ceil(chunks);
    for c in 0..chunks {
        let (g0, g1) = ((c * rg).min(ff), ((c + 1) * rg).min(ff));
        let (d0, d1) = ((c * rd).min(hidden), ((c + 1) * rd).min(hidden));
        jobs.push(crate::cpu_share::CpuTask::ExpertQ6KQ8 {
            gate: gptr, up: uptr, down: dptr,
            h: hidden as u32, ff: ff as u32,
            xq: xq.as_ptr(), act: act_ptr, out: out_ptr,
            gate_row_start: g0 as u32, gate_row_end: g1 as u32,
            down_row_start: d0 as u32, down_row_end: d1 as u32,
            barrier: &barriers[i] as *const _,
            chunks: chunks as u32,
        });
    }
}
let n = pool.submit(jobs);
// submit GPU part 1 (promotions + shared/hit gate/up/down) while CPU runs the
// whole missed-expert FFN; then wait GPU fence + pool.wait(n); copy mout.
```

`xq` (once per layer), `barriers` and `mact`/`mout` must stay alive until `pool.wait(n)`. This removes the stage-1 `wait(n1)` + stage-2 `submit` entirely; the GPU part-1 wait can happen after submitting both. Keep the two-stage `GateUpQ6KQ8`/`DownQ6KQ8` variants for the non-Q6_K fallback and any future overlap.

---

## 3. Benchmark

**Environment:** AMD Ryzen 7 5700X (8 cores / 16 threads, 32 MiB L3), Windows, `rustc 1.100.1`, `cargo test --release -p inferdna2-engine -j 4`. Buffers: 64 expert copies of gate+up+down = `64 × 2.46 MiB = 157.5 MiB` (>> L3, freshly random-ish Q6_K rows each run; zero page-cache effect since read once per round). `release` profile (opt-level 3 + debuginfo).
**Method:** persistent `CpuPool`, same as main-tree `bench_q6k_cpu_pool`; two modes:
* *sequential*: per expert, `pool.run(8 or 4 gate/up jobs)` then `pool.run(down jobs)` — same shape as the main-tree bench and what root gets for `nm = 1`–`2` missed experts/layer;
* *layer-batched*: all 64 experts' gate/up in one `pool.run`, then all 64 experts' down in one `pool.run` — what root's `moe_cpu_share` already does for `nm = 8`.
7 rounds, medians reported; `INF_CPU_SHARE_THREADS`, `INF_CPU_SHARE_BENCH_CHUNKS`, `INF_CPU_SHARE_BENCH_EXPERTS`, `INF_CPU_SHARE_BENCH_ROUNDS`. The box is shared with other agents' builds, so run-to-run medians move ~±15%; all numbers below are from the same final session except where noted.

| config | old f32 seq | new Q8K seq | old f32 layer-batched | new Q8K layer-batched |
|---|---|---|---|---|
| 8 threads, 4 chunks | 0.1481 ms | **0.0873 ms** | 0.0868 ms | **0.0753 ms** |
| 8 threads, 8 chunks | 0.1446 ms | 0.0991 ms | 0.1057 ms | **0.0711 ms** |
| 4 threads, 4 chunks | 0.1555 ms | 0.0926 ms | 0.1279 ms | **0.0739 ms** |
| 16 threads, 4 chunks | 0.1572 ms | 0.0839 ms | 0.0924 ms | 0.0789 ms |
| 1 thread | 0.5061 ms | **0.1530 ms** | 0.4783 ms | **0.1389 ms** |
| main-tree `bench_q6k_cpu_pool` (old f32, 8t, seq, constant bytes) | 0.143 ms (earlier 0.162 ms; parent baseline 0.162) | — | — | — |
| earlier session, 8t/4c | 0.1552 ms | 0.0964 ms | 0.1103 ms | 0.0792 ms |
| earlier session, 8t/8c | 0.1537 ms | 0.0959 ms | 0.1140 ms | 0.0804 ms |

**Effective bandwidth** (2.46 MiB / ms): old 8t seq 16.5–17.8 GB/s, layer 23–30 GB/s; new 8t seq 26–30 GB/s, layer **32–36 GB/s**; 1t new 16.9–18.6 GB/s. Streaming-read ceiling measured on the same 157.5 MiB working set (`bench_q6k_mem_bw`, contiguous, thread spawn included): **32.1 GB/s at 8 threads, 24.5 GB/s at 1 thread**. New kernel = DRAM-bound.

**Estimates for Qwen4 geometry** (new medians over configs; old main-tree baseline in parentheses):

| experts/token | new sequential | new layer-batched | old f32 sequential | old f32 layer-batched |
|---|---|---|---|---|
| 105 | 8.8–10.1 ms | **7.5–7.9 ms** | 15.0–17.0 ms (main bench) | 9.1–11.6 ms |
| 320 | 26.8–30.8 ms | **22.7–24.1 ms** | 45.8–51.7 ms (main bench) | 27.8–35.3 ms |

Speedups: like-for-like **1.5–1.7×** (sequential, 8t, new 4 chunks vs old 8 chunks; 4t: 1.68× seq / 1.73× layer-batched); **1.7–2.3×** vs the 0.162 ms main-tree baseline; single-thread **3.3–3.4×**. The 2×+ number only applies once the old path is measured sequentially with the main-tree bench shape; if root already batches all missed experts and tunes old chunks=4, the kernel-only gain is ~1.2–1.5× in batched mode and ~1.7× for `nm=1–2`. Total includes `act` quantization per expert (0.49 µs, <0.6%); `x` quantization is 1.69–1.77 µs once per layer (negligible, amortized over missed experts).

**Dispatch overhead:** sequential vs layer-batched difference for new (8t, 4 chunks): 0.0873 − 0.0753 = ~12 µs/expert for two pool round-trips; earlier runs showed ~19 µs. For `nm = 1–2` missed experts/layer that is the main remaining overhead (a combined one-round-trip expert task could recover ~10–20 µs/expert, but it complicates the pool and root's overlap logic; not done).

---

## 4. Quality / parity

All tests run with the actual AVX2 path (runtime `is_x86_feature_detected!`).

### Kernel correctness
| check | result |
|---|---|
| AVX2 integer dot vs exact-integer scalar reference (random Q6_K rows, n = 256/512/2048, random Q8_K activations) | max rel **7.5e-7** |
| integer scalar dot vs existing f32 `q6k_dot_scalar` on Q8_K-dequantized activations (same inputs) | max rel **1.5e-6** |
| pooled AVX2 tasks vs row-by-row scalar Q8_K on full FFN | act max abs 1.4e-5, out max abs 5.7e-6 |
| real Qwen3-30B-A3B Q6_K `ffn_down_exps` rows (768-wide, 32 rows): AVX2 vs scalar | max rel **5.6e-6** |
| Q8_K quantizer: round-trip error per element; constant block `[1;256]` gives q=−127, bsums=−2032, d=−1/127 | within `max/254`; exact llama convention |

Integer accumulation is exact up to f32 conversion of each block sum and f32 block accumulation (the AVX2 kernel keeps the same integer sum as the scalar generic implementation; only lane order differs). Layout/offset, bsums −32 correction and scale-shuffle were validated by the above.

### Q8_K activation error (the real accuracy cost)
* **Gaussian-quantized synthetic FFN** (Q6_K-quantized N(0,0.02) weights, N(0,1) x; 512×2048 gate/up + 2048×512 down):
  * `act`: max abs 0.665, rel-L2 9.75e-3, max pointwise rel (entries ≥10% peak) 2.8e-2;
  * `out`: max abs 0.540, **rel-L2 1.83e-2**, max pointwise rel (≥10% peak) 1.32e-1;
  * source split on `out`: x quantization only → rel-L2 0.98e-2; act quantization only → 1.57e-2; both → 1.83e-2.
* **Real Q6_K down rows** (Qwen3-30B-A3B-Q4_K_M `blk.*.ffn_down_exps`, 768-wide, 32 rows, heavy-tailed `silu(g)*u` activation): aggregate **rel-L2 1.55e-2**, max abs **0.137** (old RMS 3.66), worst near-zero row 0.73 rel (abs diff 0.137); old f32 vs new Q8_K.
* **Bench data** (random-byte Q6_K rows, large magnitudes): `act` rel-L2 5.6e-3, `out` rel-L2 1.26e-2, max abs 93.2 on outputs of magnitude ~10³–10⁴.
* **Where the error comes from:** per-256-block Q8_K has one f32 scale (`max/127` step); with heavy-tailed activations (e.g. `silu(g)*u` over 512 values) one outlier sets the step for 256 values, giving ~0.5–2% relative error per dot. This is inherent to llama.cpp's Q8_K format and is *not* fixed by a more exact integer kernel. `x` alone (smoother, 8 blocks of 256) contributes ~1%; `act` contributes ~1.6%.

### Greedy-parity assessment
* The new CPU path matches **llama.cpp's own CPU-MoE arithmetic** (Q8_K activations + integer Q6_K×Q8_K + f32 per-block scale accumulation), so matching llama-CPU ids should improve, not degrade. Historical notes in this repo show llama CPU-only Qwen4 ids matched ours (`[11751,13,561,6511,314,9338,369,11751]`), and docs report Qwen4 CPU-only ids 8/8 vs llama, so the Q8_K-level perturbation is usually below the token margin.
* **Risk:** in the hybrid path, hit experts are computed by the GPU's f32/f16 Q6_K kernels while missed experts now use Q8_K (~1–2% per-expert perturbation). That mixed-precision sum is new and can flip near-ties (the repo has prior evidence of Q8_K activations flipping a token on a Muse prompt; a ~0.01–0.1 logit drift is plausible here). **Recommendation:** A/B ids + logits on the Qwen4 prompt suite with `Q8K=1` vs old f32 CPU-share (both paths are in the file) before defaulting; if any flip occurs, either keep f32 for CPU share or lower the miss count; a custom per-128-block Q8 scale would reduce the error ~30–50% but deviates from llama's format and needs its own kernel/validation.
* If exact f32 CPU-share parity is more important than speed, the old `GateUp`/`Down` variants and f32 kernels are untouched and tested (`q4k_avx2_matches_scalar`, `q6k_avx2_matches_scalar`, full lib suite at `d52386f`: 67 passed, 40 ignored, 0 failed; after `a627738`: `cpu_share::` 6 passed + 6 ignored, full lib not rerun).

---

## 5. Limitations / follow-ups

* **Q6_K only.** Q4_K experts still use the f32 path (unchanged). `muse_cpu.rs` already has an AVX2 Q4_K×Q8_K dot that could be ported to `Q8KBlock` if Qwen4 UD-Q6_K_XL turns out to mix Q4_K routed experts; docs say routed experts are Q6_K, and root's `moe_cpu_share` can simply fall back per-stage to the old variants otherwise.
* **No AVX-512 / AVX-VNNI:** CPU is Zen 3 (AVX2+FMA only), so only AVX2 + scalar fallback were implemented/validated. (A VNNI `vpdpbusd` path would need a different data layout and would not run on this box.)
* **Memory-bound ceiling:** ~32–36 GB/s; multi-row / fused kernels would not help at 8 threads. On a box with more DRAM bandwidth a 2-row kernel could matter.
* **Dispatch:** addressed in `a627738` with the fused `ExpertQ6KQ8` task + optional worker spin (§6). Per-layer pool time is now 0.043–0.071 ms at nm=1 and 0.59–0.65 ms at nm=8. What remains is root-side `read_host`/GPU wait/copy overhead (instrument it) and the CPU cost of spinning if enabled.
* **SiLU fusion:** not needed (f32 exp is a few ns vs ~170 ns/row memory); left as the same `silu(g)*u` as the old path.
* **End-to-end Qwen4 not measured here:** no Qwen4-35B-A3B-UD-Q6_K_XL GGUF is present under `S:\work\inf` / `S:\work`; real-weight validation used local `Qwen3-30B-A3B-Q4_K_M.gguf` Q6_K expert-down rows. Root should run the Qwen4 oracle/ids and stage profile after wiring.
* **API naming:** new variants are `GateUpQ6KQ8` / `DownQ6KQ8`; `Q8KAct`/`Q8KBlock`/`Q6K_Q8K_CHUNKS` are public in `cpu_share`. Nothing exported through `lib.rs` was needed.

---

## 6. Small-batch per-layer latency and the pool-latency question

Lead datapoint: real `moe_cpu_share` with 1-5 missed experts/layer (jobs split over 8 pool threads, two stages GateUp then Down) was ~0.5-1.5 ms/layer, suspected to be `CpuPool` channel wakeup / two-stage barriers rather than dot throughput. Measured here (`bench_q6k_small_batch`, 8 pool threads, h=2048/ff=512, 64-expert arena so each layer's experts are cold-ish; medians of 16 layers after 2 warmups; "cold" = 1 ms idle gap before each layer to simulate inter-layer GPU work; spin window `INF_CPU_SHARE_SPIN_US`):

| missed experts `nm` | old f32 two-stage (chunks=8) | new Q8_K two-stage (chunks=4) | **new fused `ExpertQ6KQ8`** | fused chunks (`q6k_fused_chunks(8,nm)`) |
|---|---|---|---|---|
| 1 | 0.11–0.15 ms (hot 0.115–0.150; cold 0.122–0.153) | 0.043–0.074 ms | **0.043–0.071 ms** | 8 |
| 2 | 0.22–0.27 ms | 0.12–0.20 ms | **0.094–0.175 ms** | 4 |
| 4 | 0.45–0.53 ms | 0.28–0.40 ms | **0.266–0.348 ms** | 2 |
| 8 | 0.92–0.99 ms | 0.61–0.68 ms | **0.586–0.648 ms** | 1 |

(Ranges span spin 0/500/1000/2000 µs and hot vs 1 ms gap; representative spin=0 gap=1 ms run: nm=1 old 0.153 / new2s 0.074 / fused 0.071; nm=2 0.272 / 0.204 / 0.175; nm=4 0.531 / 0.384 / 0.348; nm=8 0.990 / 0.680 / 0.637. Hot spin=0: fused 0.057 / 0.147 / 0.335 / 0.645.)

**Findings**

* **Pool wake latency on this box is ~10–50 µs, not 0.5–1.5 ms.** With spin=0, cold minus hot for the fused task is ~5–50 µs at nm=1–4 and ~0–10 µs at nm=8. With `INF_CPU_SHARE_SPIN_US=1000–2000`, cold ≈ hot (e.g. nm=1 fused 0.043 cold with spin=2000; two-stage new 0.049; old two-stage 0.117). Spin mostly helps the **two-stage** path, where stage 1 → stage 2 incurs a second wake (~20–40 µs); the fused task has only one wake per layer, so spin's remaining gain is ~10–25 µs.
* **Fused one-submit task is the main small-batch win:** compared with the old two-stage f32 path it cuts per-layer CPU time by ~2.5–3× at nm=1 (0.12–0.15 → 0.043–0.071), ~1.8× at nm=2, ~1.5–1.9× at nm=4, ~1.5× at nm=8; with spin enabled, old vs fused at nm=1 is ~0.117 vs 0.043 (2.7×). It also removes a host wait and `submit` from the layer path.
* **Therefore the 0.5–1.5 ms/layer seen in `moe_cpu_share` is not explained by the CPU pool alone**: pure pool time for 1–4 missed experts is 0.04–0.35 ms (new) / 0.11–0.53 ms (old), and pool wake is tens of µs. The extra budget must come from `read_host(&mhc_mix_dev)` (Vulkan map + readback of 8 KB), `wait_fence` for GPU part 1 (promotions/DMA + hit/shared GEMVs), `mact`/`mout` allocation/zeroing, the `mout -> cpu_o_host` mapped copy, and/or CPU contention between the 8 pool workers and the Vulkan driver/main thread while the GPU stage runs. **Instrument those four pieces separately before attributing it to the pool** (e.g. timestamps around `read_host`, around `submit`→`wait(n)`, around `wait_fence`, around the mapped copy).
* **CPU burn tradeoff of spinning:** 8 workers spinning for a 1 ms gap burn ~8 core-ms per layer (~320 core-ms/token at 40 layers); on 8C/16T that can steal cycles from the main thread/Vulkan driver. Because fused has only one wake per layer and wake is only ~10–50 µs, a small window (`INF_CPU_SHARE_SPIN_US=200–500`) captures most of the benefit at ~1.6–4 core-ms/layer; 1000–2000 µs only pays off if the inter-layer gap is consistently ~1 ms and the rest of the host is idle. Default remains 0 (old behavior) for safety.
* **Other small-batch tips:** pool threads 8 (not 16); fused chunks from `q6k_fused_chunks(threads, nm)` (don't use `threads` chunks for new path); `Q6K_Q8K_CHUNKS=4` for the two-stage fallback; `mact`/`mout` buffers can be allocated once outside the layer call (root currently allocates per call) and `x_host` could be read via a persistent mapped ring.

The fused task's correctness is covered by `q6k_q8k_fused_matches_scalar` (8 chunks, 8 threads, barrier + fit): act max abs 1.9e-5 (peak 59), out max abs 7.6e-6 (peak 27.6) vs scalar Q8_K reference.

---

## 7. Reproduce

```powershell
cd S:\work\inf\tools\ref\scan_work\q4_cpufast_wt
$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'
# build + fast tests (unit + Q8_K/Q6_K parity + cpu_share old tests)
cargo test --release -p inferdna2-engine -j 4 cpu_share:: -- --nocapture

# benchmarks (ignored)
$env:INF_CPU_SHARE_BENCH_EXPERTS='64'; $env:INF_CPU_SHARE_BENCH_ROUNDS='7'
$env:INF_CPU_SHARE_THREADS='8'; $env:INF_CPU_SHARE_BENCH_CHUNKS='4'
cargo test --release -p inferdna2-engine -j 4 bench_q6k_q8k_cpu_pool -- --ignored --nocapture
cargo test --release -p inferdna2-engine -j 4 bench_q6k_cpu_pool -- --ignored --nocapture      # old main-tree bench
cargo test --release -p inferdna2-engine -j 4 bench_q6k_q8k_1t -- --ignored --nocapture       # 1-thread
cargo test --release -p inferdna2-engine -j 4 bench_q6k_mem_bw -- --ignored --nocapture       # streaming ceiling
cargo test --release -p inferdna2-engine -j 4 bench_q6k_small_batch -- --ignored --nocapture  # nm=1,2,4,8 per-layer
# small-batch matrix: INF_CPU_SHARE_THREADS=8; INF_CPU_SHARE_SPIN_US=0|200|500|1000|2000; INF_CPU_SHARE_BENCH_GAP_US=1000

# real-weight parity (Qwen3-30B ffn_down_exps Q6_K; mmap only, no GPU)
cargo test --release -p inferdna2-engine -j 4 q6k_q8k_real_down_parity -- --ignored --nocapture

# whole engine lib (67 passed, 40 ignored, 0 failed; GPU tests ignored)
cargo test --release -p inferdna2-engine -j 4 --lib
```

Tests added in `cpu_share::tests`: `q8k_quantize_roundtrip`, `q6k_q8k_avx2_matches_scalar`, `q6k_q8k_ffn_matches_f32`, `q6k_q8k_fused_matches_scalar`, `bench_q6k_q8k_cpu_pool` (ignored), `bench_q6k_q8k_1t` (ignored), `bench_q6k_mem_bw` (ignored), `bench_q6k_small_batch` (ignored), `q6k_q8k_real_down_parity` (ignored). `cpu_share::` suite: 6 passed + 6 ignored.
