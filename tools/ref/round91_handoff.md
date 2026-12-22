# Round 91 handoff — Qwen4 device residual + GPU combine/norm cache + fused QSA wo + fused head

Goal `goal-4a40d722-1fd8-4e37-855b-7b98daea3a9f` (phase 2, round 2/8 used; round 90
was the first working round). All work is GPU-side; ids 8/8 match llama CPU-only.

## What landed (all in `qwen4_gpu.rs` / `qwen4_cpu.rs`)
- **Device-resident residual**: `mhc_res` is now device-local; `res_host`
  (host-visible) is the per-token staging buffer. `write_residual(&res)` copies
  host -> `mhc_res` (cmd_copy_buffer + TRANSFER->COMPUTE barrier); `read_residual`
  copies back (only used by tests/debug now; head no longer reads it).
  `PleGpu::set_norm_q`/`set_conv` bind `mhc_res` directly; `ple_pipe(&emb)` no
  longer uploads/downloads residual (hidden `PleGpu.hid` removed).
  **Trap**: leaving `mhc_res` host-visible (so GPU reads/writes went over PCIe)
  regressed warm to 313 ms prompt / 57.7 ms decode; device-local brought it to
  269/47.9 before the wo/head fusions.
- **HC/head norm cache**: `hc_norm_gpu` packs all `hc_attn_norm`/`hc_ffn_norm`
  (from GGUF via `load_tensor_f32`) + `output_hc_norm` at open; per-(layer,mix)
  `mhc_norm_sets` and `mhc_head_norm_set`; `mhc_stage(cmd, mats, norm_set, dev_out)`
  no longer uploads residual or gamma. `mhc_normw` / `mhc_norm_set` removed.
- **GPU `mhc_combine` + fusion**: `comb_blk` (host-visible 2048 f32),
  `mhc_combine_set` [res, comb_blk, mhc_inj], `mhc_combine_wo_set` [res, wo_out,
  mhc_inj]. `upload_comb_blk`, `dispatch_combine`, `combine_block` (standalone,
  only at PLE boundary).
  - `gdn_mix_pipe(l, mhc_mats, comb_block: Option<&[f32]>, eps) -> Vec<f32>`
    (no inject returned): optional leading combine -> attn mHC into
    `mhc_mix_dev` -> GDN (dedicated dev sets) -> `gdn_out` host read.
  - `qsa_mix_pipe(l, qsa_mats, mhc_mats, comb_block) -> Vec<Vec<f32>>`:
    optional combine -> attn mHC -> 5 projections into O slots 0..4; returns
    the 5 vectors (no inject).
  - `mhc_ffn_pipe(l, comb_block: Option<&[f32]>, wo: Option<(MatRef,&[f32])>) ->
    (mixed, router_logits)`: either combine(attn block) or QSA `wo` GEMV
    (`wo_in` host 4096 f32 = n_head*hd = 2*hidden -> device `wo_out`) -> combine
    -> ffn mHC -> router, one submit. **Trap**: first `wo_in` was sized `hidden`
    -> error `wo attn len 4096 != 2048`; QSA attention output is 4096.
  - Step: `pending_block` holds previous layer's MoE output; attn call takes it
    as `comb_block` (except the PLE layer, where PLE branch calls
    `gpu.combine_block(&b)` then `gpu.ple_pipe(&emb)` and attn gets None); ffn
    call passes `Some(&block)` (GDN `gdn_out` or QSA attention pre-wo). Host
    `mhc_combine` only in CPU path; `res` host is not updated on GPU path.
- **Fused head**: `finish_head(last_block) -> logits[vocab]`: one submit =
  combine(last MoE) -> head `mhc_norm` (cached) -> head down GEMV -> `mhc_lo`
  (lo_rank 256; reads 4 garbage inject rows into `mhc_inj`, unused) -> head up
  GEMV -> `mhc_mixed` (host-visible `mhc_mix`) -> lm_head GEMV (X=`mhc_mix`,
  O=`o_buf`); host reads vocab f32. Removed `mhc_head_mix_gpu`; step tail:
  `let last = pending_block.take().unwrap_or(vec![0;hidden]); gpu.finish_head(&last)`.
  CPU path keeps `mhc_head_mix_par` + `matvec_rows_par(out_w)`.
- **Profiling**: `INF_QWEN4_PROF=1` prints one `[qwen4-prof]` line per token
  (ple/attn/ffn_mix/moe/comb/head ms). Warm traced step 52.1 ms: **attn 26.7,
  moe 12.8, ffn_mix 9.0, head 2.25, ple 1.1, comb 0.0**. (Untraced bench step
  46.1 ms; prof env adds ~6 ms, probably scheduling.)

## Numbers (same window; no GW2)
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` x2 | 498.2 / 421.2 ms (99.6 / 84.2 ms/tok) | **55.3 / 55.6 ms/step** | 0.94 / 0.87 s |
| bench run0 | 409.7 ms (81.9 ms/tok) | 67.4 ms/tok (outlier; earlier runs 56-58) | — |
| warm bench run1-3 | 259.9-260.3 ms = **52.0-52.1 ms/tok** (19.2 t/s) | **46.1-46.2 ms/step** (21.7 t/s) | **~0.629 s** |
| serve | req0 0.917 s cold; req1 0.648 s warm | | |

- Round-91 vs 90: warm prompt 271 -> 260 ms; warm decode 48.0 -> 46.15 ms; cold
  decode 57.3-57.8 -> 55.3-55.6; serve 0.936/0.675 -> 0.917/0.648 s.
- vs llama GPU (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, prompt 433-444
  ms/tok, decode 140.3 ms/step; warm 1.27 s, prompt 64.4-65.8, decode 140.1-140.3):
  cold prompt 4.3-5.4x, warm prompt 1.24-1.27x, decode 2.5-3.0x, cold total
  3.4-3.7x, warm total ~2.0x faster.
- vs llama CPU-only (prompt 66.3-68.5 ms/tok, decode 102.9-108.3, wall
  1.10-1.13 s): cold prompt 1.22-1.50x slower; cold decode 1.85-1.96x / cold
  total 1.15-1.30x faster; warm prompt 1.27-1.32x / decode 2.23-2.35x / total
  1.75-1.80x faster.

## Correctness / tests
- Ids `[11751,13,561,6511,314,9338,369,11751]`; logits 17.591293 / 16.203793 /
  16.121712 / 15.904131 / 15.318510 — 8/8 match llama CPU-only (Vulkan differs
  only at step-8 near-tie `524`).
- `cargo test --release --workspace`: engine 43 + 7 ignored, gguf 7, model 1,
  serve 6, tokenizer 2; exit 0. GPU oracle 12.09 s; CPU oracle 45.48 s.
- Serve multi-request 0.917/0.648 s, text ` Paris. The capital of France is Paris`.
  One leftover serve process was killed manually after the query script.
- `bench` exit code `[exit code: 1]` appears in combined PowerShell pipelines
  occasionally (native stderr / pipeline artifact); direct runs report exit 0.

## Artifacts
- `r91_build{2..6}.err`, `r91_check*.err`, `r91_gpu1.py`, `r91_gpu2.py`,
  `r91_resdev.py`, `r91_cpu1.py`, `r91_wo.py`, `r91_head.py`, `r91_cputail.py`,
  `r91_run*.{out,err}`, `r91_wo_run*.{out,err}`, `r91_cold{1,2}.{out,err}`,
  `r91_bench.err`, `r91_prof{,2,3}.err`, `r91_workspace.txt`,
  `r91_gpu_oracle.txt`, `r91_cpu_oracle.txt`, `r91_serve.{err,out}`,
  `r91_serve_query.py`, `r91_docs.py`, `round91_handoff.md`.

## Next (goal active)
1. **Host QSA attention/indexer math** (~26.7 ms attn includes 10 QSA layers;
   host `qsa_attention_pre` norms/RoPE/indexer scores/top-k/pool/sparse
   attention + `wo` now fused). Options: move indexer scoring (`qsa_score`
   kernel exists) + sparse attention to GPU; or micro-optimise host QSA
   (SIMD/parallel); or split QSA `wo`/mHC.
2. **MTP (blk.40) / prompt batching** — not started; needs batched verify or
   draft head forward. Publisher claims 1.1-1.3x; assess feasibility with the
   stateful GDN/QSA loop.
3. **Cold prompt misses**: bimodal 420 vs ~495-512 ms (expert cache copies);
   try generic multi-token pre-warm, copy/prefetch overlap, or cache policy.
4. PLE-in-submit (fuse `ple_pipe` into layer-1 attn submit); MoE weighted sum +
   shared gate on GPU (`moe_reduce_residual`/new kernel) to drop 72 KiB D2H and
   host reduction; head `mhc_mixed` could write to device `mhc_mix_dev` if
   head GEMV X=dev (currently host-visible mhc_mix).
5. Further profiling: attn 26.7 ms (30 GDN + 10 QSA); measure per-type layer
   split by temporary counters if optimizing QSA.
