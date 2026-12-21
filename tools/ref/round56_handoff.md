
# Round 56 handoff (qwen4exp QSA selection reference; qwen35moe baseline corrected)
## Done (round 56)
- qwen4exp.rs + engine exports: qsa_indexer_scores(q, keys, n_heads, idx_dim,
  visible): score[k] = (1/sqrt(idx_dim)) * sum_h ReLU(q_h . key[k]); masked
  -> -inf. Matches ggml CPU lightning indexer with weights 1/sqrt(idx_dim).
- qsa_select_cells(scores, pool_idxs, tail_idxs, kpool, top_k, n_kv):
  n_top_pool=min(n_pool, top_k/kpool); pools sorted score desc, index tie;
  live pool member cells (padded n_kv stays sentinel), invisible pool cells
  all sentinel; append kpool-1 tail cells; mask[n_kv] = 0 for live selected
  cells else -inf. Returns (sel_cells, mask, selected_pools).
- q4 plan wording updated.
## Validation
- tests qsa_indexer_scores_hand_case, qsa_select_cells_top_pools_tail_and_dead_slots
  pass; qwen4exp 11 (5 GPU + 6 CPU), engine 16, gguf 7, model 1, serve 4,
  tokenizer 1; build clean; q4 plan 912/912, 0 missing; dense 8-gen unchanged.
## qwen35moe baseline corrected
- p2 54-token prompt, 16-gen, default: prompt 4140.6 ms (13.0 t/s), gen
  954.5 ms (16.8 t/s, 59.7 ms/step), ids exact. Round-55 gen 1718.2 ms was
  with QWEN35MOE_CACHE_DEBUG=1; not default.
- INF_Q35MOE_CACHE_MB 4608/5120 clamped to 4096 MiB (4 GiB offset cap):
  87 slots/layer x 40 = 4078.1 MiB; pos0 239 ms 320/320 misses.
## Notes / next
- QSA reference only: key-pool state (raw|pooled keys per cell, pooled mean
  over kpool members, RMSNorm+RoPE at first member pos, member/tail mapping)
  and GPU sparse attention still to build. QSA selection inputs: q/k indexer
  BF16 [2048,512]/[2048,128], norms [128], top_k 2048, kpool 4.
- Also GDN (attn_qkv_gate IQ4_XS [2048,12288] = 8192 qkv + 4096 gate,
  ssm_beta_alpha BF16 [2048,64] = 32 beta + 32 alpha, ssm_conv1d [4,8192] F32,
  ssm_a/ssm_dt [32], ssm_norm [128], ssm_out Q5_K [4096,2048]); grouped MoE;
  MTP blk.40 + hc_head; engine wiring.
- qwen35moe: prompt 4.1 s dominates; warm decode 59.7 ms/step. Grouped prefill
  requires batched forward; design sketch: batched Q6_K GEMMs via dispatch_gemm
  + q35 count=m attention/GDN (dense qwen35 forward_batch pattern), router via
  gemm_f32 [m][256], host topk/grouping, per-token MoE kernels in one command
  buffer using mk_set buffer offsets (staging buffer per token) or grouped
  gemm_iq2s/iq3x/iq4xs + gather_rows/moe_group_accum (moe.rs patterns).
- Docs: M6 §2.60 (flags §2.61), m6_validation, README (rounds 1-56), ARCH,
  REQ, PLAN.
