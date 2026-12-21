
# Round 62 handoff (qwen4exp QSA attention CPU reference)
## Done (round 62)
- qwen4exp.rs + exports: QsaAttnWeights/QsaAttnShape + qsa_attention_step:
  * indexer q = idx_q.x -> qsa_query_rows (per-head RMSNorm idx_dim + partial
    NeoX RoPE at pos); raw key idx_k.x -> pool.push_key; scores
    qsa_indexer_scores over pool.pooled; sel/mask via qsa_select_cells
    (pool_cells + tail_cells(n_cells); sentinel n_cells skipped in attention).
  * current qg = wq.x [nh*2*hd] (per head q[hd] then gate[hd]); q/k per-head
    RMSNorm (q_norm/k_norm [hd]) + partial RoPE; gate=sigmoid(gate logits);
    kraw=wk.x, vraw=wv.x.
  * GQA: kh=h/(nh/nkv); scores over selected live cells using k_hist/k_norm
    for cells < n_prev and current k_n for n_prev; softmax; attn = sum p*v
    (v_hist + vraw); *= gate; out = wo . attn.
## Validation
- qsa_attention_step_hand_case passes (pos0 and pos1 cases above).
- engine 21 (qwen4exp 16 = 5 GPU + 11 CPU), gguf 7, model 1, serve 4,
  tokenizer 1; build clean; q4 plan 912/912, 0 missing; dense 8-gen unchanged.
## Notes / next (rounds 17-20)
- qwen4exp CPU refs now complete per layer type. GPU pieces done: BF16 GEMV/
  dequant, extra IQ GEMV, mHC pipeline, PLE pipeline + table gather, qsa_score.
  Missing for real forward: QSA attention/selection GPU, GDN GPU, grouped MoE
  GPU, MTP blk.40 + hc_head, and the engine wiring (35.5 GiB/2-shard model,
  20.75 GiB PLE table). Realistically not completable in remaining rounds;
  keep advancing bounded pieces or wrap up with honest status.
- qwen35moe: per-layer cache 98 slots/layer (u32 cap); p2 prompt 4076.3 ms,
  gen 945.7 ms; bigger wins need grouped prefill/batched verify or 64-bit
  offsets. Dense MTP: 1.41x/1.12x; MTP k4 8-gen parity on qwen35moe.
- Docs: M6 §2.66 (flags §2.67), m6_validation, README (rounds 1-62), ARCH,
  REQ, PLAN.
