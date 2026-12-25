# Round 130 — end-to-end batched Qwen4 prefill (`batch-e2e`)

**Status: WORKING partial e2e path, net −7.1…−7.8 % prefill at 2058/4096;
default OFF (`INF_QWEN4_BATCH=1` enables).** Not committed; working tree only.

## What runs

`INF_QWEN4_BATCH=1` switches `Qwen4Cpu::prefill` / `prefill_with_snapshots`
(only when snapshots are safe) to a layer-major batch path, B=16:

- `Qwen4Gpu` gains `batch_res[16]` (one device residual per row), `batch_res_host`
  staging, and batch helpers `batch_write_residuals`, `batch_copy_in/out`,
  `batch_pre_transfer/post_transfer`, `batch_copy_slice`, `record_batch_proj`,
  `batch_proj_supported`.
- For each chunk of up to 16 tokens (remainder m<B allowed), `qwen4_cpu`
  computes the per-row initial residuals (token embeddings replicated over the
  4 mHC streams), writes `batch_res`, appends the chunk tokens to history, then
  runs **one ring command buffer per layer** with all rows inside:
  - **GDN layers (30):** batched **`attn_qkv_gate`** and **`ssm_out`** GEMMs
    (via `record_batch_proj` using the existing round-129 `batch_x`/`batch_o`
    scratch), with per-row mHC read, `beta_alpha` BF16 GEMV, `q35_conv`,
    `q4_delta_gnorm`, router GEMV, routed MoE (`record_moe_gpu`), combines, and
    residual copies.
  - **QSA layers (10):** per-row mHC read, 5 projections, `record_qsa_attn`,
    wo, combine, FFN mHC, router, routed MoE, combine (same as token path but
    layer-major; QSA/attention/MoE are not batched).
  - **PLE layer (1):** per-row `ple_batch_row` (host `ple_embedding`, existing
    `ple_pipe`), residual swapped via `mhc_res`; PLE history advances in token
    order.
- **State:** GDN conv/delta, QSA K/V+pool, PLE conv history, expert cache, and
  `tokens` advance in token order (row order within each layer; all rows of
  layer l before layer l+1). `finish_head` runs for the last row of the final
  chunk only; that row skips its MoE combine and leaves pre-MoE residual +
  `moe_out_dev`/`mhc_inj` pending for `finish_head`'s combine, exactly like the
  token path's last token.
- **Snapshots:** eligible path handles `snap_after` by clamping chunks to
  snapshot boundaries; after each such chunk it waits deferred work and calls
  `snapshot_state` at the boundary (so token history and GPU state match the
  token loop). Snapshot/restore remains correct; CLI `run`/serve exercised it
  in every A/B run below.
- **Eligibility:** `gpu_moe_on()`, `gpu_qsa_on()` after `prepare_qsa`,
  `ple_ready()`, exactly one PLE layer, `!trace`, prompt fits `max_ctx`.
  Otherwise `INF_QWEN4_BATCH=1` silently uses the token path.
- **Default off:** `INF_QWEN4_BATCH` unset/empty → token path unchanged;
  `INF_QWEN4_BATCH=0` forces token path; `=1` enables. (`INF_QWEN4_BATCH_DEBUG=1`
  logs the eligibility check; one `[qwen4-batch] layer-major batch prefill
  enabled` line prints on first use.)

## Measured A/B (Qwen4-35B-A3B GSQ-RCO IQ3_XXS, ctx 4096 unless noted, `--temp 0 --max-new 2`)

Same command both sides; env only differs in `INF_QWEN4_BATCH`. Wall includes
model load (~8 s).

| prompt | ctx | token prefill | batch prefill | prefill Δ | wall (token→batch) | output |
|---|---:|---:|---:|---:|---:|---|
| 32 ids (r130_ids32) | 4128 | 1,127.7 ms | 1,062.7 ms | **−5.8 %** | 12.01→12.00 s | `" Paris."` = `" Paris."` |
| 2058 (prefill2058) | 4096 | 50,600.1 ms (40.7 tok/s) | 46,631.7 ms (44.1 tok/s) | **−7.8 %** | 62.15→58.02 s (−6.6 %) | `" The capital"` = `" The capital"` |
| 4096 (prefill4096) | 8192 | 103,975.5 ms (39.4 tok/s) | 96,628.3 ms (42.4 tok/s) | **−7.1 %** | 116.03→108.03 s (−6.9 %) | `" is Paris"` = `" is Paris"` |

- 2058 gate-free repeats: batch 46.63–46.71 s vs token 50.60–51.47 s (one
  loaded run had token 53.49 s → −12.8 %; the clean final pair above is
  −7.8 %).
- Decode unaffected: 28.9–29.0 ms (2058), 29.5→29.0 ms (4096), 30.0–30.4 ms
  (32).
- 4096 requires `--ctx` > prompt (4096 fails with `prompt (4096 tokens) does
  not fit in --ctx 4096`); final pair used `--ctx 8192`, same for both sides.
- Eligibility log for final batch runs: warmup `qsa_on=false` (before
  `set_max_ctx`, same as token path), then `qsa_on=true batch_ready=true`, then
  `[qwen4-batch] layer-major batch prefill enabled`.
- Logs: `r130_shortfinal_{off,on}.{err,out}`, `r130_final2058_{off,on}.*`,
  `r130_final4096b_{off,on}.*`; runner `r130_batch_ab.py`.

## Negative result: batching mHC is slower at this granularity (reverted)

Attempted batched mHC read (`batch_mhc_read`: batched down/up Q8_0 GEMMs,
per-row norm/`mhc_lo`/`mhc_mixed`, `batch_xn`/`batch_lo` scratch). After fixing
an initial residual-reload bug it was **numerically correct** (32/2058 output
identical) but much slower:

- 32 ids: token 1,134.9 ms → mHC-batch 1,278.4 ms (+12.6 %)
- 2058: token 53,489.8 ms → mHC-batch 62,366.8 ms (**+15.7 %**; wall
  64.07→74.11 s)

Cause: the mHC read is mostly tiny per-row elementwise work (`mhc_norm`,
`mhc_lo`, `mhc_mixed`) plus 32 KB row copies between host-visible batch scratch
and the single-token working buffers; 16 rows × several transfer↔compute
barriers per read, 2 reads per GDN layer, outweigh the down/up GEMM savings
(the down GEMM has only 5 n64 workgroups, and up is small). Reverted; the
working path keeps per-row mHC reads inside one command buffer. `batch_xn`/
`batch_lo` fields remain allocated but unused (available for a future true
batched norm/lo/mixed shader).

## Not batched yet (remaining dense work / gaps)

- mHC down/up attn+ffn (all 40 layers ×2), QSA 5 projections + wo (10 layers),
  router F32 (40), shared-expert gate/up/down (40), `beta_alpha` BF16 (30).
  GDN qkv_gate+ssm_out are the only batched dense projections; routed MoE and
  QSA attention remain per row/sequential.
- PLE is per row with host `ple_embedding` + `ple_pipe` syncs (2 extra
  transfer submits per row for one layer).
- No grouped MoE / async per-row MoE; expert cache churn across 16 rows is
  sequential per layer (correct, cache state advances normally).
- B fixed at 16; remainder chunk m<B uses same path; `batch_res`/scratch reused
  each chunk; reset clears GPU state as before (batch scratch not stateful).
- Because only GDN projections are batched, the gain is ~7–8 %; batching QSA
  projections + a true batched mHC kernel + router/shared expert is the next
  slice (est. +10–20 % more).

## Tests / build

- `cargo test --release --workspace`: exit 0 (log `r130_tests.log`): engine
  **61 passed + 23 ignored**, gguf 10, model 3, serve **55**, tokenizer 7
  (**136 passed / 23 ignored**; engine ignored count includes concurrent
  femto-wire benches; our change adds no ignored test). No new unit tests in
  this task; validation is via live A/B + existing suite.
- `cargo build --release`: exit 0 (log `r130_build.log`; occasional
  `failed to remove target\release\inferdna2.exe (os error 5)` when another
  agent's run held the exe; retry succeeds).
- Files: `crates/inferdna2-engine/src/qwen4_gpu.rs` (+~580 lines),
  `crates/inferdna2-engine/src/qwen4_cpu.rs` (+~199 lines); runner
  `tools/ref/scan_work/r130_batch_ab.py`; logs `r130_*` in
  `tools/ref/scan_work/`.
- No docs/commit (lead handles). No unrelated processes killed; GPU runs held
  `tools/ref/scan_work/gpu.lock` (own PID) and only killed own timed-out
  children; no lock left held by this task.
