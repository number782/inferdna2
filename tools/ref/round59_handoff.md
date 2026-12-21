
# Round 59 handoff (qwen4exp QSA key-pool state CPU reference)
## Done (round 59)
- qwen4exp.rs + exports:
  * rope_partial(v,pos,n_rot,theta): partial NeoX on first n_rot dims, half
    pairs (j,j+n_rot/2), theta^-2j/n_rot; n_rot=64 of idx_dim=128.
  * qsa_query_rows(q_raw,norm_q,n_heads,idx_dim,n_rot,theta,eps,pos): per-head
    RMSNorm (ms over idx_dim) * norm_q then rope_partial at pos.
  * QsaKeyPool::new(idx_dim,kpool,n_rot,theta,eps,norm_k); push_key(raw) ->
    Option<pool_idx>; n_pool/pool_cells/tail_cells(n_valid).
    Completed kpool block: mean raw members -> RMSNorm (idx_dim, norm_k) ->
    rope_partial at block start pos; pool_cells contiguous member cells;
    tail_cells = remaining cells + sentinel n_valid padded to kpool-1.
- Plan wording updated.
## Validation
- qsa_key_pool_pool_norm_rope_and_layout passes (hand values above).
- engine 19 (qwen4exp 14 = 5 GPU + 9 CPU), gguf 7, model 1, serve 4,
  tokenizer 1; build clean; q4 plan 912/912, 0 missing; dense 8-gen unchanged.
## Notes / next
- QSA CPU path nearly complete: score (round 10), selection (round 10), key
  pool/query rows (round 59); GPU `qsa_score` (round 57). Remaining QSA:
  selection/top-k GPU or host selection + mask buffer for sparse attention;
  QSA sparse attention kernel over selected cells (dense GQA q/k/v hd=256,
  q/k norms [256], BF16 k/v, full layers 3,7..39 + MTP 40; indexer cache
  raw|pooled per cell, kpool=4, top_k=2048, 4 idx heads x 128; tail cells).
- Then GDN GPU/engine (fused qkv+z projection, BF16 beta_alpha -> f32,
  q35_conv/q35_delta/q35_gnorm with sigmoid output gate variant), grouped MoE
  (shared Q8_0 + IQ experts), MTP blk.40 + hc_head, engine wiring with mHC/PLE.
- qwen35moe grouped prefill/batched verify still open (p2 prompt 4140.6 ms,
  gen 954.5 ms, 59.7 ms/step warm).
- Docs: M6 §2.63 (flags §2.64), m6_validation, README (rounds 1-59), ARCH,
  REQ, PLAN.
