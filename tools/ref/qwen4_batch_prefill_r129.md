# Round 129 — batched Qwen4 prefill: batch-GEMM scaffold + measurements (batch-prefill agent)

**Outcome: partial / scaffold only — no batched prefill path wired; no e2e speedup.**
Phase 2 (shape-aware selection) landed as `batch_project` (see §7); full e2e
layer-major wiring is a **hard blocker** within the timebox (see §8).
Landed a validated batched dense-projection primitive on resident Qwen4 weights,
validated against per-token GEMV, and measured its real speed on the RX 6600M.
The measurement changes the plan: reusing existing `gemm_*` kernels as-is gives
only **~1.1× fair m=16 throughput** on dense projections (some faster, mHC down
much slower), so a Phase-1 dense-only path built naively would be far short of
35–42 s; see §4.

## 1. Files changed (ours; uncommitted)

- `crates/inferdna2-engine/src/qwen4_gpu.rs`
  - new consts `BATCH_M=16`, `BATCH_X_CAP=8192`, `BATCH_O_CAP=12288`
  - new fields `batch_x`, `batch_o` (host-visible f32, 16×8192 + 16×12288 =
    1.31 MiB total, allocated in `open`), `batch_gemm_sets` descriptor cache
  - `gemm_batch_kernel` / `gemm_batch_set` / **`pub fn batch_gemm(kind,
    &MatRef, x, m)`**: `C[m,out] = X[m,in] @ W^T`, `m<=16`, row-major, one
    existing `dispatch_gemm` call; supports Q4_K/Q5_K/Q6_K/Q8_0/IQ2_S/IQ3_XXS/
    IQ3_S/IQ4_XS (BF16/F32 rejected → per-row GEMV fallback in a future path)
  - ignored bench `qwen4_gpu::batch_gemm_bench::qwen4_batch_gemm_bench`
- `crates/inferdna2-engine/src/qwen4_cpu.rs`
  - only `#[cfg(test)] pub(crate) fn gpu_ref()` accessor for the bench
- Old token path / defaults / env switches: **unchanged** (`INF_QWEN4_BATCH`
  not added; no prefill behavior change; no state changes). `articles`:
  `tools/ref/scan_work/r129_{batch_gemm_bench,batch_gemm_bench_n32,engine_tests,release_build}.txt`.

## 2. Correctness of `batch_gemm` vs 16 per-row GEMVs (real Qwen4 weights)

Bench loads `Qwen4Cpu::open_gpu` (full GPU QSA/MoE ready), hunts first GDN
layer (l0) and first QSA layer (l3), plus l0–l2 mHC and l0 shared-expert mats;
random row input, compares each case's m=16 GEMM against 16 `gemv` calls:
`max_abs ≤ 1.31e-5`, `max_rel ≤ 3.75e-6` (f32 accumulation-order only; GEMM vs
GEMV OOB/row guards correct — including mHC down `[8192→260]` Q8_0 and
`[256→8192]` mHC up). All cases passed.

## 3. Timings (GPU quiet; `gpu_lock.py 900`; RX 6600M; m=16 rows)

Two references:
- **Per-row submits** (16 separate `gemv` calls; what a naive per-token loop
  with per-call submit does): 88.37 ms total → batch 16.95 ms (**5.21×**), but
  this overstates the gain because the token path fuses projections into one
  layer submit.
- **Fair** (16 row-GEMVs packed in **two submits of 8** via `dense_batch`,
  X/O slot limit, vs `batch_gemm` m=16 in **one** submit):
  **18.41 ms → 16.61 ms, only 1.11× total** (default `INF_GEMM64` on).

Per-projection fair results (default n64; `INF_GEMM64=0` n32 in parentheses):
| projection | shape/type | 16×GEMV(2×8) | batchGEMM | speedup |
|---|---|---:|---:|---:|
| l0 GDN qkv_gate | 2048→12288 Q4_K | 1152 µs | 603 µs | **1.91×** (1.48× n32) |
| l0 GDN ssm_out | 4096→2048 Q6_K | 1360 µs | 1289 µs | 1.05× (1.35× n32) |
| l3 QSA wq | 2048→8192 IQ4_XS | 1705 µs | 712 µs | **2.39×** (2.00× n32) |
| l3 QSA wo | 4096→2048 Q5_K | 897 µs | 1722 µs | **0.52×** (1.44× n32) |
| l0/l1/l2 mHC down | 8192→260 Q8_0 | ≈450–530 µs | ≈980–2400 µs | **0.2–0.5×** (0.4–0.5× n32) |
| l0/l1/l2 mHC up | 256→8192 Q8_0 | ≈385–880 µs | ≈230–640 µs | 1.6–3.5× (noisy) |
| shared gate/up/down | Q8_0 | — | — | per-row total 1.9–2.6 ms vs batch 0.16–0.95 ms |
n32 (`INF_GEMM64=0`) fair total: 10.01→10.61 ms (**0.94×**).

## 4. Interpretation / why e2e batching was not wired

- **mHC down `[8192→260]` is catastrophic for the existing GEMM tile**: with
  N=260 and M=16, `gemm_q8_0_n64` launches only `ceil(260/64)=5` workgroups
  (5 tokens? no, 16-token tile ×64 cols) on a 28-CU GPU, while the GEMV path
  spreads 260 rows over many waves → batch is 2–5× slower. This single
  projection appears twice per layer (attn+ffn) and kills naive dense batching.
- Q5_K `wo` prefers n32 (`INF_GEMM64=0`): 0.52× → 1.44×; Q4_K qkv and IQ4_XS
  wq gain ~1.5–2.4×. BF16 projections (GDN beta_alpha, QSA wk/wv/idx_q/idx_k)
  have no GEMM support and would need per-row GEMV or a dequant/GEMM.
- **Per-projection hybrid** would be needed even for dense-only: batch
  qkv/ssm/wq/wo/IQ and mHC-up where faster; keep mHC-down (and maybe others)
  per-row. Rough ceiling from fair numbers: ~2 ms/token saved at 2058/4096
  (~8% → ~48 s at 2058), not the assessment's 35–42 s dense-only target.
- Full layer-major wiring still needs (not attempted): batch mHC shaders
  (norm/lo/mixed/combine) or per-row loops; batched PLE; per-row QSA
  (prep/select/attend/wo) with explicit residual I/O; per-row MoE
  (`record_moe_gpu`) or grouped MoE; snapshot/rollback cut points; env switch.
  Assessment §2.1–2.8 remains the roadmap; this bench says **fix/tune GEMM
  tiles first** (split-K for small-N mHC-down, n32 selection by shape, BF16
  handling) before investing in the layer-major rewrite, otherwise payoff is
  small.

## 5. Tests / build

- `cargo test --release -p inferdna2-engine`: **61 passed, 20 ignored**
  (was 19 ignored; our ignored bench adds 1), 0 failed.
- `cargo build --release`: green.
- `cargo test --release --workspace` at report time failed only in
  `inferdna2-serve/src/json_grammar.rs:3617` (concurrent task-11 agent mid-edit:
  `expected '{', found ';'`), unrelated to engine changes.
- No GPU lock left held; no processes killed; bench runs under `gpu_lock.py`.

## 6. Recommendation

1. Keep `batch_gemm` as the seed; add shape-aware kernel choice (mHC-down
   split-K or keep GEMV; Q5_K n32; Q4_K/IQ n64) and re-bench fair m=16; target
   ≥2× aggregate dense projection before layer-major wiring.
2. When wiring, do it behind `INF_QWEN4_BATCH` default off, starting with
   GDN-only + per-row QSA/PLE/MoE on a short prompt, compare ids exactly.

## 7. Phase-2 update — shape-aware `batch_project` (round 129, later)

Added and validated `Qwen4Gpu::batch_project(kind, mat, x, m)` +
`BatchProjectPolicy::{BatchGemm, PackedGemv}`:

- **BatchGemm** when existing GEMM wins; **Q5_K forced to n32** tiles
  (`gemm_q5k`, local n32 dispatch/sets) — `wo` Q5_K went 0.52× → **1.50×**.
- **PackedGemv** for `mHC down [8192→260]` Q8_0 (5 WGs at N=260 loses) and for
  BF16/F32 (no GEMM kernel): rows packed 8 per submit via X/O slots +
  `run_jobs` (2 submits per 16 rows), all outputs returned row-major.
- Covers **all** dense/shared projections incl. BF16 beta_alpha / QSA wk/wv/
  idx_q/idx_k (via packed GEMV) and mHC up (batch Q8 GEMM).

Fair m=16 bench (16 row-GEMVs in 2 submits vs one batch), real Qwen4 weights,
16 dense cases (GDN qkv/ssm_out, QSA wq/wo, 3 layers mHC down/up ×2, shared):

| strategy | total | vs 16xGEMV(2x8) |
|---|---:|---:|
| 16xGEMV packed (2 submits) | 9.40 ms | 1.00× |
| pure `batch_gemm` | 10.15 ms | 0.93× |
| **hybrid `batch_project`** | **6.92 ms** | **1.36×** |

Per-case hybrid: qkv_gate 1184→542 µs (2.19×), ssm_out 661→659 (1.00×),
wq 1535→730 (2.10×), wo 896→597 (1.50× with n32), mHC down kept packed GEMV
(~450–520 µs), mHC up 366→244 µs (1.50×), etc. (log
`r129_batch_project_bench.log`). Correctness: batch_project outputs checked
against per-row GEMVs in the bench; max_abs unchanged ≤1.31e-5.

Scale-up estimate from these 16-row cases: hybrid dense saving ≈ qkv/ssm
0.6 ms per 16 rows per GDN layer ×30 = 1.14 ms/tok; wq/wo 1.0 ms/16 ×10 =
0.64 ms/tok; mHC-up 0.12–0.17 ms/16 ×60 GDN stages ≈ 0.5–0.6 ms/tok →
**~2.3 ms/tok (~9%)**, i.e. 2058 ≈ **47–48 s** at zero integration overhead,
not 35–42 s.

## 8. Hard blocker for e2e layer-major wiring (timebox)

The remaining path needs explicit per-row residual handoff and non-batched
inner ops for the pieces that still have no batched primitive:

- **QSA layers (10/40):** no batched prep/select/attend yet; per-row
  `qsa_layer_gpu` + residual write/combine/readback needs ~1 submit+wait per
  row (160/chunk), ~0.15–0.3 ms each → **~1.5–3 ms/tok** overhead.
- **Routed MoE (every layer):** `record_moe_gpu` is per-token, device-side and
  uses fixed `router_dev`/`mhc_mix_dev`/`moe_out_dev` buffers. Per-row fallback
  in a layer-major chunk needs host writes (router + ffn mixed = 9 KB), a
  submit+wait, and readback (8 KB) per token per layer = 480 syncs/chunk →
  **~3–6 ms/tok** overhead, more than the ~2.3 ms/tok dense gain. Making it
  asynchronous requires per-row copies of those buffers + MoE meta slots and a
  regrouped scheduler (i.e. the grouped-MoE work in assessment §2.2/2.3).
- **mHC/PLE:** batch mHC shaders (norm/lo/mixed/combine) and PLE key/value/conv
  batching are not written; PLE layer is only 1/40 and can stay per-row with
  one extra residual read/write per chunk, but mHC must be batched or the dense
  gain disappears.
- **Snapshots/remainder/final head:** straightforward once state/residual
  handoff exists (snapshot path stays token-by-token).

Net: wiring a hybrid GDN-only path in the timebox likely runs **slower** than
the token path because per-row MoE/QSA syncs exceed the dense saving; full
speedup needs batched MoE grouping + batched QSA/mHC (multi-day kernel work).
We therefore stopped at the validated shape-aware projection primitive and are
reporting the blocker rather than leaving an unverified/regressing
`INF_QWEN4_BATCH` path in `qwen4_cpu.rs`. Old token path remains default and
untouched.
