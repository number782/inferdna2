# Round 131 — Qwen4 batch next slice (QSA projections + batched mHC): NEGATIVE, r130 retained

**Outcome: no Qwen4 source changes retained.** The two attempted extensions
(QSA projection batching, and true batched mHC with new shaders) produced
greedy-identical outputs but were **slower than the round-130 GDN-only batch
path** at 2058. `qwen4_gpu.rs`/`qwen4_cpu.rs` are restored to `a7ab820` (r130);
`INF_QWEN4_BATCH` stays **default OFF** (`=1` enables). New `mhc_*_batch.comp`
shaders are archived under `scan_work/r131_mhc_shaders/` (not in `shaders/`).

## Final confirmation of the retained r130 path (quiet window, same binary)

| prompt | ctx | token (env 0) | batch (env 1) | Δ | output |
|---|---:|---:|---:|---:|---|
| 2058 | 4096 | **51,023.0 ms** (40.3 tok/s) | **47,351.0 ms** (43.5 tok/s) | **−7.2 %** | `" The capital"` = `" The capital"` |
| 2058 (r130 original window) | 4096 | 50,600.1 ms | 46,631.7 ms | −7.8 % | same |

Decode unchanged (29.1–29.3 ms); no regression vs r130. Logs
`r130_rev2058_{off,on}.{out,err}`.

## Variants measured (all greedy-identical outputs)

| variant | 32 ids (batch/token) | 2058 token | 2058 batch | vs token | vs r130 batch 47.35 s |
|---|---:|---:|---:|---:|---:|
| **r130 GDN-only (retained)** | 1,062.7 / 1,127.7 ms | 51,023.0 ms | **47,351.0 ms** | **−7.2 %** | — |
| QSA projections batched only | 1,076.7 / 1,144.6 ms | 51,057.0 ms | 50,018.0 ms | −2.0 % | **+2.67 s worse** |
| QSA + true batched mHC (+ new shaders) | 1,106.8 / 1,132.6 ms | 50,767.4 ms | 49,582.8 ms | −2.3 % | **+2.23 s worse** |

- 32-id runs were taken during a loaded window (token 1,127–1,145 ms vs quiet
  ~1,128); ordering is consistent (QSA/mHC variants ~1.08–1.11 s vs r130
  1.063 s). 2058 runs: QSA-only pair off 51,057 / on 50,018; mHC pair off
  50,767.4 / on 49,582.8; retained r130 pair off 51,023 / on 47,351 (all quiet
  or near-quiet windows).
- 4096 ctx 8192 with QSA+mHC ran in an **asymmetric loaded window** (token
  160,431.8 ms @25.5 tok/s vs batch 110,710.6 ms @37.0 tok/s; output `" is
  Paris"` equal) — not a valid comparison; r130 4096 quiet was 103,975.5 →
  96,628.3 ms (−7.1 %). Not used to claim a win.
- Short-prompt sweep of the default-on prototype (before revert): 8 ids batch
  436.2 vs token 384.9 ms (**+13.3 % slower**); 16 ids 628.1 vs 643.8 ms
  (−2.4 %); 5 ids ineligible (`ids < 16`) → token path 264.0 ms. Any future
  default-on needs a ≥16–24-token threshold.

## Why the new variants lost (measured, not just hypothesis)

1. **QSA projection batching is dominated by staging/copy overhead, not GEMM.**
   On this model all 10 QSA layers have `idx_q=BF16, idx_k=BF16, wk=BF16,
   wv=BF16`; only `wq` (IQ4_XS/Q4_K/Q5_K, 2048→8192) and `wo`
   (Q4_K/Q5_K/Q6_K, 4096→2048) can use batch GEMM (BF16 policy = PackedGemv =
   host-sync per row). Batching those two required: batched `wq` output into
   **host-visible `batch_o`** (BAR memory), 16 row copies to per-row staging,
   5×16 copies into device-local `o_buf` O slots for `qsa_prep`, per-row mixed
   copies for BF16 GEMVs, per-row `qsa_attn` copies, plus extra
   transfer↔compute barriers per row. The saved wq/wo GEMV work is smaller than
   the added copy/barrier cost: QSA batching alone erased ~3.4 s of r130's
   4.0–4.6 s gain (batch 47.35 → 50.02 s).
2. **Batched mHC did not pay off with generic GEMM tiles.** A true batched mHC
   path was implemented (4 new shaders: `mhc_norm_batch` per-stream RMSNorm
   over flat residuals, `mhc_lo_batch` SiLU/inject split, `mhc_mixed_batch`
   gated stream mean into `batch_x`, `mhc_combine_batch` for attn/MoE combines;
   flat `batch_res_flat[16]`; batched Q8_0 down [8192→260] + up [256→8192] via
   `gemm_q8k0_n64`; per-row beta_alpha, conv/delta/gnorm, router, routed+shared
   MoE). It produced identical greedy outputs and recovered only ~0.4 s vs
   QSA-only (50.02 → 49.58 s), still 2.2 s behind r130. Causes: down [8192→260]
   has grid x = ceil(260/32) = **9 workgroups** (low occupancy; r130's
   per-row GEMV spreads 260 rows across WGs); remaining per-row transfers
   (mixed 8 KB → `mhc_mix_dev` for beta/router/shared; qkv 48 KB → `gdn_qkvz`;
   gn 16 KB → `batch_x`; `moe_out` 8 KB per row → `batch_moe`) and flat
   residual/combine dispatch add overhead; the extra weight-reuse saving is
   smaller than expected because mHC weights (4.5 MB/read, 80 reads/token)
   are partly served from cache in the per-row path.
3. **QSA/mHC are not the cheap win**; r130's GDN-only `attn_qkv_gate` +
   `ssm_out` batching remains the best validated slice. If revisited: keep
   large intermediates in **device-local** buffers (not host-visible
   `batch_o`), add a dedicated multi-row mHC-down kernel (process several
   output rows × tokens per WG to reuse weights at good occupancy), and avoid
   per-row copies by teaching `qsa_prep`/`mhc` shaders row-strided offsets.

## Files / artifacts

- Worktree: `crates/inferdna2-engine/src/qwen4_gpu.rs` and `qwen4_cpu.rs`
  identical to `a7ab820` (`git diff` clean); no new files under `shaders/`
  from this task. `INF_QWEN4_BATCH` default OFF, `=1` r130 path unchanged.
- Archived experiments: `scan_work/r131_qwen4_gpu_qsa.rs` (QSA-batch version),
  `scan_work/r131_qwen4_gpu_mhc.rs` (QSA + batched mHC version),
  `scan_work/r131_mhc_shaders/{mhc_norm_batch,mhc_lo_batch,mhc_mixed_batch,mhc_combine_batch}.comp`,
  patch scripts `r131_qsa_patch.py`, `r131_qsa2_patch.py`, `r131_mhc_patch.py`.
- Logs: `r130_final2058_*`, `r130_qsaonly2058_*`, `r130_mhc2058_*`,
  `r130_mhc4096_*`, `r130_w8_*`, `r130_w16_*`, `r130_mhc32d_*`,
  `r130_rev2058_*`, `r130_final4096b_*` (r130), `r131_default{5,32}.log`,
  `r131_build*.log`, `r131_tests.log`.

## Tests / build after revert

- `cargo test --release --workspace`: **exit 0** (log `r131_tests.log`) —
  engine 62 passed + 25 ignored, gguf 10, model 3, serve 65, tokenizer 11
  (+ other crates 0); counts include concurrent teammates' WIP in the shared
  worktree. `cargo build --release`: exit 0 (`r131_build_revert.log`).
- No qwen4 changes left in the tree; other agents' files untouched by this
  task. No unrelated processes killed; own GPU lock released.

## Next (if batch work resumes)

1. r130 path remains the baseline: 2058 47.35 s / 4096 96.6 s, default off.
2. Only way to beat it: phase-major batch with **device-local** staging and
   dedicated multi-row kernels (mHC down; BF16 QSA projections if worth it);
   avoid host-visible `batch_o` for intermediates and avoid per-row mixed/
   qkv/gn/routed copies via row-strided shader inputs.
3. Shared-expert/router batching and PLE batching remain untested (likely
   small); grouped routed MoE is still the main path to 12–20 s.
