# Round 92 handoff — Qwen4 all-device MoE/attention blocks + fused GDN attn/FFN; decode 41.7 ms (24 t/s)

Goal `goal-4a40d722-1fd8-4e37-855b-7b98daea3a9f` (phase 2, round 3/8 used). Warm decode
46.15 -> 41.7 ms/step, warm prompt 260 -> 235 ms; cold prompt ~384-464 ms, cold
decode ~51 ms/step. Ids 8/8 match llama CPU-only; workspace tests green.

## What landed (qwen4_gpu.rs / qwen4_cpu.rs, two new shaders)
- **Device-resident blocks**: new device buffers `gdn_blk_dev` (GDN `ssm_out`),
  `wo_out` (QSA `wo`), `moe_out_dev` (MoE result). Combine sources are now
  descriptor sets `mhc_combine_gdn_set`, `mhc_combine_wo_set`,
  `mhc_combine_moe_set`; the old host-visible `comb_blk`, `upload_comb_blk`,
  `combine_block`, and `mhc_combine_set` are gone. No attention-block or
  MoE-output D2H, no block uploads.
- **FFN mixed stays on device**: `mhc_ffn_pipe(l, wo, comb_gdn)` writes
  `mhc_mix_dev`; router GEMV reads it via `mhc_router_dev_set`, MoE gate/up
  read it via `moe_gate_set`. Returns only router logits; host `mhc_mix` is now
  used only by the fused head.
- **MoE all-device** (`moe(l, ids, ws, hidden, ff) -> Result<()>`):
  - expert gate|up are same quant type and contiguous in the cache slot
    (`gate_b == ag`, verified all 40 layers), so one `[2*ff, hidden]` GEMV per
    expert writes `[gate|up]` into O slot k (8 dispatches instead of 16);
  - `silu_mul_multi.comp`: one dispatch `[ff/64, 9, 1]` handles experts
    (O slot k, gate/up at k*12288 and +ff) + shared (O slots 16/17) -> X slots;
  - downs unchanged (X slot k -> O slot k; shared -> O slot 8);
  - `moe_reduce_mix.comp` (4 bindings, local 256, push 44): weighted sum +
    shared-expert `sigmoid(dot(x, shexp_gate_inp))` -> `moe_out_dev`; shared
    gate vectors packed in `shexp_gate_gpu` at open. No host reduction / x
    upload / shared gate.
  - 21 calls per layer vs 29; MoE stays ~12.0 ms/token (compute-bound; combining
    gate/up saved only ~0.2 ms).
- **Fused GDN attn+FFN submit**: `gdn_mix_pipe(l, mhc_attn_mats, comb_moe, eps,
  ffn_mats: Option<(MatRef, MatRef)>) -> Result<Option<Vec<f32>>>`: after the
  GDN block it does combine -> FFN mHC -> router in the same command buffer,
  returning router logits. GDN layers have no host work between attn and FFN,
  so step calls it with `Some(gpu.mhc_mats(l,false))` and reuses the returned
  logits in the FFN phase; 30 fewer submits/token. QSA layers keep
  `qsa_mix_pipe` -> host attention -> `mhc_ffn_pipe(wo)`.
  `gpu_router_logits: Option<Vec<f32>>` carries the GDN result in `step`.
- **PLE**: `ple_pipe(emb, comb_moe)` fuses the leading combine(moe) into the
  PLE submit (no standalone combine at the PLE boundary).
- **Head**: `finish_head()` takes no block; it combines from `moe_out_dev`.
- **Debug**: `INF_QWEN4_EXP_TYPES=1` prints expert/gdn types; MoE trace
  (`INF_QWEN4_GPU_TRACE=1`) now shows copy/build/wait/total. MoE build ~0.0 ms,
  wait ~0.3 ms/layer -> GPU work-bound, not dispatch-bound. `INF_QWEN4_PROF`
  adds gdn/qsa split (note for GDN layers `gdn=` now includes FFN mHC+router).

## Traps / bugs fixed
- Router logits were read before `submit_wait` in the first fused GDN path ->
  NaN logits -> `--dump-logits` panic in `partial_cmp().unwrap()`. Read after
  wait; fixed.
- New shader push constants must be a bare block (`layout(push_constant) uniform
  PC { ... };`, no instance name); `pc.hidden` failed glslang compile.
- `moe_reduce_mix` push must go through `push_u32s(&pc)` (`&[u8]` expected).
- `wo_in` is 4096 f32 (n_head*hd = 2*hidden), not hidden (round 91 fix kept).
- `gate|up` contiguity checked at runtime (`e.gate_ty == e.up_ty && e.ag == e.gate_b`);
  returns an error rather than silently misreading if a model differs.

## Profile (warm, `INF_QWEN4_PROF=1`; traced step ~47.1 ms vs 41.7 ms untraced)
`attn 29.5` (= gdn_ffn 25.8 for 30 GDN layers incl. FFN+router; qsa_proj 2.95;
qsa_host 0.7 for 10 QSA layers), `ffn_mix 2.1` (QSA wo+combine+FFN+router),
`moe 12.0`, `head 2.2`, `ple 1.0`, `comb 0`.

## Numbers (same window; no GW2)
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` x3 | 384.1 / 388.1 / 464.1 ms (76.8 / 77.6 / 92.8 ms/tok) | 51.3 / 61.9* / 51.0 ms/step | 0.79 / 0.88 / 0.87 s |
| bench run0 | 383.6 ms (76.7 ms/tok) | 51.5 ms/tok | — |
| warm bench run1-4 | 234.6-235.8 ms = **46.9-47.2 ms/tok** (21.2-21.3 t/s) | **41.7-42.0 ms/step** (23.8-24.0 t/s) | **~0.575-0.580 s** |
| serve | req0 0.849 s cold; req1 0.576 s warm | | |
*one cold gen outlier 61.9 ms/step (gen 494.8 ms); typical cold decode 51 ms.

- Round-92 vs 91: warm prompt 260 -> 235 ms (-9.6%); warm decode 46.15 ->
  41.75 ms (-9.5%); warm total 0.629 -> 0.577 s (-8.3%); cold prompt 421-498
  -> 384-464 ms; cold decode 55.4 -> 51.2 ms; serve 0.917/0.648 -> 0.849/0.576 s.
- **vs llama GPU** (`-ngl 99` / user `-ngl 42 -ot`: cold 3.19-3.25 s, 433-444
  ms/tok prompt, 140.3 ms/step; warm 1.27 s, 64.4-65.8 ms/tok, 140.1-140.3):
  cold prompt **4.7-5.8x**, warm prompt **1.37-1.40x**, decode **3.34-3.36x**,
  cold total **3.6-4.1x**, warm total **2.19-2.21x** faster.
- **vs best llama CPU-only** (prompt 66.3-68.5 ms/tok, decode 102.9-108.3
  ms/step, wall 1.10-1.13 s): cold prompt 1.12-1.40x slower; cold decode
  **2.0-2.1x** (outlier 1.66x), cold total **1.25-1.43x** faster; warm prompt
  **1.40-1.46x**, warm decode **2.45-2.60x**, warm total **1.90-1.97x** faster.

## Correctness / tests
- ids `[11751,13,561,6511,314,9338,369,11751]`; logits `17.591297, 16.203796,
  16.121716, 15.904131, 15.318514` (small +4e-6 drift from combined gate/up
  reduction order; rank/ids identical, 8/8 match llama CPU-only).
- `cargo test --release --workspace`: engine 43 + 7 ignored, gguf 7, model 1,
  serve 6, tokenizer 2; exit 0. GPU oracle 11.97 s; CPU oracle 45.38 s.
- serve req0 0.849 s / req1 0.576 s, text ` Paris. The capital of France is Paris`.
- One leftover serve process killed manually after the script; verify none.

## Artifacts
- `r92_prof.py`, `r92_gpu1.py`, `r92_gpu2.py`, `r92_gpu3.py`, `r92_cpu.py`,
  `r92_exptypes.py`, `r92_gateup.py`, `r92_gdnffn.py`, `r92_gdnffn2.py`,
  `r93_trace*.py`, `r92_build{2..5}.err`, `r92_check*.err`,
  `r92_run.*`, `r92_gu_run.*`, `r92_gffn_run*.*`, `r92_gffn_bench.err`,
  `r92_gffn_prof.err`, `r92_cold{1..3}.*`, `r92_final_bench.err`,
  `r92_exptypes.err`, `r93_gdntypes.err`, `r93_trace2.err`,
  `r92_workspace.txt`, `r92_gpu_oracle.txt`, `r92_cpu_oracle.txt`,
  `r92_serve.*`, `r92_serve_query.py`, `r92_docs.py`, `round92_handoff.md`.
- New shaders: `shaders/silu_mul_multi.comp`, `shaders/moe_reduce_mix.comp`;
  kernels `silu_mul_multi`, `moe_reduce_mix` in `inferdna2-kernels`.

## Next (goal active; ~3/8 rounds used)
1. **Kernel efficiency is now the main lever**: effective dense+expert stream
   ~1.5 GB/token in 41.7 ms (~36 GB/s). mHC Q8_0 (80 reads x 4.2 MB = 336 MB),
   GDN Q4_K/Q5_K/IQ4_XS (~390 MB), QSA BF16/others, MoE IQ (~320 MB) are
   compute/dequant-bound in the generic GEMV kernels. Options: faster Q8_0/Q4_K
   GEMV (subgroup/int8 dot; check `shader_integer_dot_product`), grouped IQ MoE
   kernels (existing `moe_gate_up_iq`/`moe_down_iq` cover only IQ2_S/IQ3_XXS/
   IQ4_XS), or use the existing `moe_group_*` path patterns.
2. **MTP (blk.40) / prompt batching** — still not implemented. Assess honestly:
   a draft head forward is straightforward (tensors exist), but without a
   batched/parallel verifier over stateful GDN/QSA layers it cannot give a
   speedup (sequential verify = same target steps + draft overhead). A batched
   verify needs multi-token GDN/QSA/mHC/MoE state update kernels or per-token
   unrolling in one submit. If not feasible in remaining rounds, document the
   analysis and leave as future work.
3. Cold prompt: 384-464 ms vs warm 235 ms; expert-cache misses (copy ~8 MB/layer
   for first use) + first-touch; maybe generic multi-token pre-warm or cache
   policy. Cold gen outlier 61.9 ms/step observed once.
4. PLE 1.0 ms could be reduced (6 GEMVs + norms; emb table lookup host).
