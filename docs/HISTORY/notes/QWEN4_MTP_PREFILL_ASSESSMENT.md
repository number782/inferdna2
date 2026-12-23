> **ARCHIVED note (historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# Qwen4 GPU prompt batching and MTP speculative decode — feasibility assessment

Status (round 94): **assessed, not implemented.** Both features need a batched
multi-token forward over the stateful Qwen4 stack; the sequential engine stays.
This note records the concrete evidence, what would be required, the expected
payoff, and why it was left as future work within this phase. No code was added
for MTP or prompt batching; the decode engine and parity claims are unchanged.

## 1. What the model gives us (MTP / blk.40)

`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` has 911 tensors and
`blk.40.*` is a complete extra layer plus next-token head (`29` tensors; parsed
from the GGUF metadata):

| tensor | type | dims (ne0, ne1, ...) | role |
|---|---|---|---|
| `blk.40.attn_q/k/v/output.weight` | Q4_K | 2048×8192, 2048×512, 2048×512, 4096×2048 | MTP layer QSA projections (16/2 heads × 256; QKV/output Q4_K, unlike main QSA BF16/IQ4_XS mixes) |
| `blk.40.attn_q_norm/k_norm.weight` | F32 | 256 | Q/K norm |
| `blk.40.indexer.q_proj/k_proj.weight` | BF16 | 2048×512, 2048×128 | lightning indexer |
| `blk.40.indexer.q_norm/k_norm.weight` | F32 | 128 | indexer norms |
| `blk.40.ffn_gate/up/down_exps.weight` | Q4_K | 2048×512×256, 2048×512×256, 512×2048×256 | 256 routed experts, top-8, ff=512 |
| `blk.40.ffn_gate/up/down_shexp.weight` | Q4_K | 2048×512, 2048×512, 512×2048 | shared expert (ff=512) |
| `blk.40.ffn_gate_inp.weight`, `ffn_gate_inp_shexp.weight` | F32 | 2048×256, 2048 | router + shared gate vector |
| `blk.40.hc_attn_*`, `hc_ffn_*` | Q4_K/F32 | down_inject 8192×260, up 256×8192, norms 8192 | mHC read (same shapes as main layers) |
| `blk.40.nextn.eh_proj.weight` | Q4_K | 4096×2048 | concat `[e_norm; h_norm]` per hc stream → 2048 |
| `blk.40.nextn.enorm.weight` | F32 | 2048 | RMSNorm of next-token embedding |
| `blk.40.nextn.hnorm.weight` | F32 | 8192 | RMSNorm of trunk residual (**one RMS over all hc*hidden** on Qwen4, per tandem's note) |
| `blk.40.nextn.hc_head_norm.weight` | F32 | 8192 | output head mix gamma (`[hidden, hc]` reshaped) |
| `blk.40.nextn.hc_head_down.weight` | Q4_K | 8192×256 | head mix down (8192 → 256) |
| `blk.40.nextn.hc_head_up.weight` | Q4_K | 256×8192 | head mix up (256 → 8192) |

Reference math (`S:\tandem.cpp\src\models\qwen4exp.cpp`, MTP branch of
`graph_mtp`; our engine has no MTP wiring):

1. `h_norm = RMSNorm(h, nextn.hnorm)` over `hc*hidden=8192`; reshape
   `[2048, hc]`. `e_norm = RMSNorm(embed(next_tok), nextn.enorm)` (`[2048]`,
   repeated over hc streams).
2. `res_hc = eh_proj(concat(e_norm, h_norm))` per hc stream: input 4096 →
   output 2048; res_hc is `[2048, 4]` (one residual stream per hc).
3. Run one full QSA layer (mHC attn read+combine, sparse attention + indexer,
   mHC FFN read + MoE/combine) using `blk.40.*`; its attention has its own
   KV/indexer state (separate from the 40 target layers).
4. `h_nextn = final residual` (`[hc*hidden]` flat) feeds the next draft step.
5. Head mix over `h_nextn`: `hc_head_norm` grouped RMS → `hc_head_down` →
   SiLU → `hc_head_up` → sigmoid-gated mean (same shape family as
   `mhc_head_mix`); then the shared `output.weight` (`248320 x 2048`, Q6_K)
   gives draft logits. Tandem's draft variant can also score a subset of rows
   (`output_draft`), not needed for a plain greedy draft.

Tensor presence alone means the draft head is implementable; the blocker is
verification (below). Also note the llama.cpp MTP path (`--spec-type
draft-mtp`) produced **wrong tokens** on this IQ3_XXS conversion (both `-ngl 0`
and `-ngl 42`), so there is no valid llama MTP baseline here; tandem's notes
report acceptance length **2.78–2.81** for Qwen4-35B-A3B with the ggml-org MTP
head (2.66–2.68 with per-stream hnorm), i.e. ~1 token accepted per draft slot
on average, and llama.cpp PR #33626 claims 1.1–1.3x decode. Acceptance on this
GSQ-RCO conversion is not measured.

## 2. Cost of the draft head vs. cost of verifying

Measured target decode: **40.6–41.0 ms/step warm** (24.4–24.6 t/s), ~0.84 ms per
GDN layer and ~0.85 ms per QSA layer incl. FFN+router (profile in M6 §2.97:
gdn_ffn 25.2 ms/30, qsa 3.5 ms/10, moe 11.8 ms/40, head 2.24 ms).

- **MTP draft step** ≈ one QSA layer (`blk.40`, but Q4_K experts: 8 experts ×
  ~1.8 MB + shared ≈ ~15 MB/layer, vs ~8 MB for main IQ layers) + output head:
  ~1.1–1.4 ms layer + **~2.0 ms lm_head** + ~0.1 ms nextn projections +
  indexer/head mix ≈ **3.2–3.7 ms per drafted token**. This must be paid for
  each draft slot (k drafts ≈ 10–11 ms per round for k=3).
- **Verification cost is the problem.** The target is autoregressive with
  stateful GDN (16 groups × 32 value heads × 128 state, conv history) and QSA
  (per-layer KV cache + indexer key pool) plus mHC residual streams and routing.
  Running each drafted token through the target one at a time costs the same
  **40.8 ms per token** as normal decode; even with 100% acceptance, the draft
  overhead makes it **slower** (k target steps + k draft steps + rollback).
  To win, k draft tokens must be verified in one batched forward cheaper than
  k sequential steps:
  - with k=3 and acceptance 2.8, per round = verify + 3 drafts (~10 ms) and
    next draft; to beat 40.8 ms/token, verify for 4 tokens must cost
    < 4×40.8 − 10 ≈ **153 ms** (< 38 ms/token); a realistic batched verify
    (projections as GEMM, sequential GDN/QSA state updates, per-token MoE) is
    maybe 1.6–2.3× one step → **65–95 ms** → ~(2.8×40.8)/(85+10) ≈
    **1.2–1.35× decode**, optimistic 1.5×. That matches llama.cpp's claimed
    1.1–1.3×.
- **Why it cannot be done with the current engine** (needs a multi-token
  forward, not just a new layer):
  1. Batched GEMV→GEMM for every layer weight type used by the target:
     Q4_K, Q5_K, Q6_K, IQ4_XS, IQ2_S/IQ3_S/IQ3_XXS/IQ1_M/IQ2_XXS/IQ2_XS,
     Q8_0 (mHC), BF16 (QSA wk/wv/idx), F32 (router). `gemm_*` kernels exist
     for only a subset (Q4_K/Q6_K/some IQ/BF16); Q5_K/IQ4_XS/IQ2/IQ3_S/Q8_0
     would need new tiled kernels or a generic fallback. The decode path is
     hand-tuned for 1 token (O/X slot layout, one-row GEMV sets).
  2. Stateful per-token kernels: GDN conv+delta+gnorm must step the 128×128
     state per token in order (can be unrolled inside one workgroup/dispatch
     for k tokens); QSA attention/indexer over k new cells and the chosen
     top-k pool must advance per token; mHC residual/combine and MoE routing
     are per token (MoE can share experts across the k tokens via existing
     `moe_group_*` patterns, but expert cache lookup/copies are host-driven
     per token today).
  3. **Rollback**: on the first rejected draft token, GDN state, conv history,
     QSA k/v/pool/cell counters, and the MTP layer's own state must revert to
     the accepted prefix. Today recurrent state lives in GPU buffers (GDN
     `gdn_conv_state`/`gdn_delta_state`; QSA k_hist/v_hist/pool on host) and
     there is no snapshot/restore path; this would add a state-copy (a few MB
     per layer) or an index/epoch scheme per verify round.
  4. MTP layer engine: a 41st layer path (QSA + MoE + nextn head), its own
     KV/indexer state, and `eh_proj`/`hnorm`/`enorm`/`hc_head_*` kernels or
     host glue; plus the draft/verify/accept policy in Runner/Session/CLI
     (`--spec mtp` etc.) and correctness tests against non-speculative decode.
  5. Greedy-only parity: sampling/temperature, prefix-cache/snapshots and the
     stateful-sequence tests all assume one-token decode.

  Estimated effort: 3–5 focused rounds (batched kernels + state rollback + MTP
  layer + engine/CLI + validation), plus acceptance measurement on this
  specific IQ3_XXS GSQ-RCO conversion (the GGUF's MTP tensors are Q4_K, so the
  draft's quality may differ from tandem's report). Risk of breaking the 8/8
  parity or the stateful-sequence behavior while chasing a 1.2–1.5× decode
  gain is high relative to the remaining budget.

## 3. Prompt batching

Prefill today runs one token per step through the same stateful loop (5-token
prompt: 381–457 ms cold, ~228 ms warm; 76–92 ms/token cold vs 45.6–46.0
ms/token warm; the gap is expert-cache misses, not batching).

A batched prefill would need the same multi-token kernels as verification
(batched projections + per-token GDN/QSA state updates + per-token MoE), with
no rollback requirement but with a variable-length chunk and position/rope
handling for k cells; for the 5-token demo prompt the projection share is only
~? (each step ~0.84 ms GDN+mHC + 0.3 ms MoE + ~0.2 ms QSA; batchable projection
part maybe 30–40% of a step), so batching 5 tokens might save ~0.1–0.2 s of the
0.23–0.46 s prefill at best; for long prompts (hundreds/thousands of tokens) it
would matter much more. It is the same infrastructure effort as MTP verify
without the draft/rollback pieces; not attempted in the remaining rounds.

## 4. Alternatives evaluated and rejected this phase

- **MTP draft without batched verify** (run MTP head, then sequential target
  steps): strictly slower unless acceptance is 100% and draft is free; rejected.
- **Prompt-lookup / n-gram drafter**: same verification problem; additionally
  Qwen4's prompt is short and the text is not repetitive; rejected.
- **Speculative `--spec-type draft-mtp` from llama**: invalid on this model
  (wrong tokens), cannot be used as a baseline or as a draft source.
- **f16 mHC upcast** (round 93): +680 MB VRAM, slower and lossy; rejected.
- **BF16 PLE key/value matrices** (round 94): measured no gain (PLE stayed
  ~0.98 ms; warm prompt 228–229 ms, decode 40.9–41.0 ms) and it perturbs PLE
  numerics; reverted. PLE time is not dominated by the f32 GEMMs.
- **Q4_K r4 vs one-row** (round 94): `INF_GEMV_R4=0` gave 41.2 ms vs 41.1 ms,
  i.e. r4 is not a meaningful limiter; writing r4 variants for Q5_K/Q6_K/IQ
  would not pay off. Quant kernels are dequant/conversion-bound (~30–40 GB/s
  vs BF16 head ~200 GB/s); a real win there needs a different numeric scheme
  (int8 dot with quantized activations, changes logits) rather than more rows
  per wave.
- **QSA host attention/indexer on GPU**: measured at only ~0.5–0.7 ms/token
  (10 layers) in `INF_QWEN4_PROF`; not worth a GPU attention/indexer rewrite.
  **QSA `wo` and the mHC/combine paths are already on GPU** (rounds 90–91).

## 5. If someone continues

1. Build a batched forward (k=4) for the 40 target layers: batched GEMM for
   all quant types (or a slower generic path to prove the pipeline), per-token
   GDN/QSA state updates, per-token MoE with grouped expert GEMMs, mHC/combine
   batched; validate greedy batched decode == sequential decode on the 8-token
   oracle (all 4 tokens match, logits within ~1e-4).
2. Add state snapshot/restore for GDN conv/delta and QSA k/v/pool, then the MTP
   layer (`blk.40`) + `nextn` head + draft loop; measure acceptance on this
   GSQ-RCO conversion.
3. Wire greedy-only `--spec mtp [--spec-k 2..4]` into `run`/`bench`/`serve`,
   compare against the 40.8 ms/step baseline and keep it opt-in if acceptance
   does not beat ~1.15×.
4. Reuse the same batched forward for prompt prefill chunks (5–64 tokens) and
   re-measure cold/warm prompt; the 5-token demo will see little gain, long
   prompts will.
