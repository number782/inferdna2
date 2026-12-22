# Round 94 handoff — MTP / prompt-batching feasibility assessment; PLE-BF16 and r4 probes rejected

Goal `goal-4a40d722-1fd8-4e37-855b-7b98daea3a9f` (phase 2, round 5/8 used; then
completed). **No decode-path code changes this round**: the engine is identical to
`562e4bc` (round 93). Warm decode 40.6–41.0 ms/step, warm prompt 228–231 ms,
cold prompt 380–457 ms; ids 8/8; workspace green.

## 1. MTP (blk.40) / GPU prompt batching — assessed, not implemented
Full analysis in `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`. Summary:
- The GGUF has a complete MTP layer (`blk.40`, 29 tensors, parsed from metadata):
  QSA projections (attn_q 2048×8192 Q4_K, k/v 2048×512, output 4096×2048 Q4_K,
  q/k norms, BF16 indexer q/k), MoE with 256 Q4_K experts + Q4_K shared expert,
  mHC attn/ffn Q4_K (8192×260 down, 256×8192 up), and `nextn.*`:
  `eh_proj` Q4_K 4096×2048, `enorm` [2048], `hnorm` [8192] (one RMS over
  hc*hidden on Qwen4), `hc_head_norm` [8192], `hc_head_down` 8192×256,
  `hc_head_up` 256×8192.
- Reference math in `S:\tandem.cpp\src\models\qwen4exp.cpp` (`graph_mtp`):
  h_norm + e_norm -> concat 4096 -> eh_proj per hc stream -> full QSA layer
  (with its own attention/indexer state) -> head mix -> shared lm_head.
- **Draft cost** ~3.2–3.7 ms/token (Q4_K MTP layer ~1.1–1.4 ms + lm_head ~2.0
  ms + nextn/head-mix). **Verification is the blocker**: sequential target steps
  cost the same 40.8 ms/token, so MTP without batched verify is slower.
- Batched verify (k=3–4) needs: batched GEMV→GEMM for all target weight types
  (Q4_K/Q5_K/Q6_K/IQ4_XS/IQ2_S/IQ3_S/IQ3_XXS/IQ1_M/IQ2_XXS/IQ2_XS/Q8_0/BF16/F32),
  per-token state updates for GDN conv/delta (128×128 state), QSA KV/indexer
  pool, mHC residual/combine, MoE routing (grouped expert GEMMs), **state
  snapshot/rollback** for rejected drafts, the 41st-layer MTP engine, and
  CLI/Runner integration + parity tests. Estimate 3–5 focused rounds.
- Expected gain: with acceptance 2.8 (tandem's 2.78–2.81 for this architecture
  with the ggml-org head; llama.cpp #33626 claims 1.1–1.3×) and batched verify
  at 1.6–2.3× one step (~65–95 ms for 4 tokens), about **1.2–1.35× decode**
  (optimistic 1.5×), greedy-only. Llama's MTP path is invalid on this IQ3_XXS
  model (wrong tokens), so no valid MTP baseline exists here.
- **Prompt batching** needs the same batched-forward infrastructure (no
  rollback); for the 5-token demo prompt the batchable projection share is
  ~30–40% of a step, so maybe ~0.1–0.2 s of prefill at best; long prompts would
  benefit much more. Not attempted.
- Decision: recorded as future work with a concrete plan; not implemented in
  this phase. No code added for MTP/prefill.

## 2. Probes this round (both rejected)
- **BF16 PLE key/value matrices** (`init_ple` uploaded `key`/`value` as BF16 and
  used `gemv_bf16` instead of f32 `gemv_f32`): logits unchanged to 6 decimals
  and warm prompt 228.2–229.1 / decode 40.9–41.0 ms; profile PLE stayed
  0.93–0.98 ms -> no gain; reverted (`qwen4_gpu.rs` back to f32 PLE path).
  PLE time is not dominated by those f32 GEMMs.
- **Q4_K r4 vs one-row** (`INF_GEMV_R4=0`): 41.2 ms vs 41.1 ms warm decode ->
  r4 does not move the needle now; building r4 variants for Q5_K/Q6_K/IQ would
  not pay off. Quant GEMV is dequant/conversion-bound (~30–40 GB/s vs BF16
  head ~200 GB/s); the real lever there is a different numeric scheme (int8
  dot with quantized activations), which would change logits/parity.

## 3. Final baseline (re-confirmed with the reverted, HEAD-identical binary)
- `bench` runs 1-2: prompt 230.0–231.5 ms (46.0–46.3 ms/tok), decode
  40.8–40.9 ms/step (24.4–24.5 t/s); run0 prompt 400.2 ms (80.0 ms/tok).
- Round-93 final numbers still stand: warm prompt 227.9–229.8 ms (45.6–46.0
  ms/tok), decode 40.6–41.0 ms/step (24.4–24.6 t/s), total ~0.558–0.566 s;
  cold prompt 457.3/398.7/380.5 ms, decode 51.4/50.5/55.0 ms/step, total
  0.87/0.80/0.82 s; serve 0.847/0.561 s.
- vs llama GPU: cold prompt 4.7–5.8×, warm prompt 1.40–1.43×, decode
  3.42–3.45×, cold total 3.7–4.1×, warm total 2.24–2.28× faster.
- vs best llama CPU-only: cold prompt 1.11–1.38× slower; cold decode
  1.87–2.14× / total 1.27–1.41× faster; warm prompt 1.44–1.50×, decode
  2.51–2.67×, total 1.95–2.03× faster.
- Ids `[11751,13,561,6511,314,9338,369,11751]`; logits 17.591295 / 16.203794 /
  16.121710 / 15.904131 / 15.318512 (8/8 match llama CPU-only).
- Workspace green in round 93 (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2; GPU oracle 11.91 s; CPU oracle 46.32 s). Binary rebuilt after the
  PLE revert; code equals HEAD `562e4bc`; `cargo build --release` exit 0.

## 4. Artifacts
- `r94_gguf40.py` (GGUF metadata parser -> blk.40 tensor list),
  `r94_ple.py`, `r94_ple_run.*`, `r94_ple_bench.err`, `r94_ple_prof.err`,
  `r94_r4off.err`, `r94_r4on.err`, `r94_build.err`, `r94_confirm_bench.err`,
  `r94_docs.py`, `round94_handoff.md`.
- New doc: `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`.
- No new code/shader/kernel committed this round; working tree clean vs
  `562e4bc` except docs/scripts.

## 5. Phase-2 outcome (rounds 90–94)
- GPU-vs-GPU baseline documented (`-ngl 99` and user `-ngl 42 -ot` equivalent;
  no valid MTP).
- Decode path fully GPU-fused: single-submit MoE, fused attn mHC/GDN/QSA,
  device residual/attention blocks/MoE output, GPU combine/norm cache, fused
  QSA wo + head, lazy host dequant, all-device MoE reduce + shared gate, fused
  GDN attn+FFN, small-in_dim GEMV lane utilization.
- Warm decode 55.4 → 40.8 ms/step (−26%), warm prompt 312 → 228 ms (−27%),
  cold decode 66.4 → ~51 ms/step, cold prompt 474 → 380–457 ms, serve 1.02 s→
  0.847 s cold / 0.68→0.56 s warm. Ours is faster than llama GPU on every
  metric and faster than best llama CPU-only on decode/total/warm-prompt.
- Remaining future work: batched forward (MTP/prompt batching), int8-dot quant
  kernels, cold-prompt expert-cache misses.
