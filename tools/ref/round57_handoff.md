
# Round 57 handoff (qwen4exp QSA GPU score kernel)
## Done (round 57)
- shaders/qsa_score.comp + kernel qsa_score (Q,K,MASK,O; push n_heads,idx_dim,
  n_keys,inv_sqrt_bits; local 32 wave32 per key; per-head lane-stride dot +
  subgroupAdd -> max(dot,0) sum; lane0 O=acc*inv_sqrt+mask).
- Plan wording updated.
## Validation
- qsa_score_gpu_matches_cpu_reference: 4 heads x 128 dims x 8 keys, visible
  i%3!=1; max diff 1.49e-7; masked -inf; QSA tests 0.12s.
- workspace: engine 17 (qwen4exp 12 = 5 GPU + 7 CPU), gguf 7, model 1, serve 4,
  tokenizer 1; build clean; q4 plan 912/912, 0 missing; dense 8-gen unchanged.
- qwen35moe no change; baseline round 56: prompt 4140.6 ms/13.0 t/s, gen
  954.5 ms/16.8 t/s (59.7 ms/step).
## Notes / next
- QSA remaining: top-k/selection GPU (qsa_score -> top n_top_pool pools + tail,
  dense mask), key-pool state (raw|pooled keys per cell; pooled = mean over
  kpool members -> RMSNorm index_k_norm -> RoPE at first member pos;
  pool_idxs/tail_idxs/pool_mask; kpool=4, top_k=2048, idx_dim=128, 4 heads),
  QSA sparse attention over selected cells (dense GQA q/k/v at hd=256, q/k norm
  256, BF16 k/v, full layers 3,7,...,39 + MTP 40).
- Then GDN (attn_qkv_gate IQ4_XS 12288 = 8192 qkv + 4096 gate; ssm_beta_alpha
  BF16 64 = 32 beta + 32 alpha; conv1d F32 [4,8192]; dt/a [32]; norm [128];
  ssm_out Q5_K), grouped MoE (Q8_0 shared + IQ experts), MTP blk.40 + hc_head;
  engine wiring of mHC/PLE/QSA/GDN/MoE.
- Also open: qwen35moe grouped prefill / batched MoE verify (design in round-56
  handoff); dense snapshots/MTP checkpoint memory (804 MiB) if time.
- Docs: M6 §2.61 (flags §2.62), m6_validation, README (rounds 1-57), ARCH,
  REQ, PLAN.
