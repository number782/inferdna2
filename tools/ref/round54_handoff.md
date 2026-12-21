
# Round 54 handoff (qwen4exp PLE CPU reference)
## Done (round 54)
- qwen4exp.rs + engine exports: ple_rows (n=2..ngram; mixed = ctx[0]*m[0] ^ ...
  u64 wrapping; row = mixed % vocab[h] + offset[h]; h=(n-2)*per+g);
  ple_rows_for_tokens (missing predecessor reads EOS; EOS predecessor cuts
  older window; own EOS does not cut); PleWeights/PleShape + ple_layer (key
  [hc*hidden, emb_dim], value [hidden, emb_dim], grouped RMSNorm per stream with
  key/query/conv gamma [hc*hidden], s=dot/sqrt(hidden), gate=sigmoid(sign(s)*
  sqrt(max(|s|,1e-6))), gated value broadcast, depthwise causal conv kern 4
  dilation ngram 3 history (K-1)*dil=9 per channel oldest->newest updated in
  place, SiLU, hidden += gated + conv_out).
- Real tensors: ple_key BF16 [2048,8192] (in 2048, out 8192=hc*hidden),
  ple_value BF16 [2048,2048], ple_norm_{key,query,conv} F32 [8192],
  ple_conv1d BF16 [4,8192] (w[channel*kern+k]), table Q8_0 [128,160003584]
  shard2; rows ctx[0]=token, ctx[s]=predecessor s back post-EOS-cut.
- q4 plan wording: PLE CPU reference implemented; missing PLE GPU (Q8_0 table
  gather, BF16 key/value, norm/gate/conv kernels), QSA, GDN, grouped MoE, MTP.
## Validation
- tests: ple_rows_hash_matches_reference_formula, ple_rows_for_tokens_cut_on_eos,
  ple_layer_reference_hand_case all pass; engine qwen4exp 8 (4 CPU + 4 GPU),
  engine 13, gguf 7, model 1, serve 4, tokenizer 1; build clean.
- q4 plan exit 0 unchanged (912/912, 0 missing); dense 8-gen ids unchanged.
## Notes / next
- PLE is reference-only; no GPU path and no qwen4exp forward yet.
- Next PLE GPU: host `ple_rows` per token; fetch rows from Q8_0 table (20.75GB
  in shard2; CPU gather + dequant or lazy GPU staging; note table is Q8_0 so
  existing gemv_q8k0 could consume rows if gathered); key/value use gemv_bf16
  ([2048->8192], [2048->2048]); then elementwise kernels mirroring ple_layer
  (grouped norm already similar to mhc_norm; gate; conv needs history state).
- Then QSA indexer/key pool, GDN (fused qkv_gate IQ4_XS, beta_alpha BF16),
  grouped MoE, MTP blk.40 + hc_head.
- Other open: qwen35moe batched MoE verify/prefill; snapshot/memory tuning.
- Docs: M6 §2.58 (flags §2.59), m6_validation, README (rounds 1-54), ARCH,
  REQ, PLAN.
