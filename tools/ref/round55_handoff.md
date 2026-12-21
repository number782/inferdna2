
# Round 55 handoff (qwen4exp PLE GPU + table gather)
## Done (round 55)
- shaders/kernels: ple_gate (K,Q,G; 3 bindings; push hidden,hc,inv_sqrt; WG/
  stream dot + signed-sqrt sigmoid), ple_norm_gated (VALUE,GATE,GAMMA,OUT; 4
  bindings; push hidden,hc,eps; gated value grouped RMSNorm), ple_conv_add
  (NORM,HIST,W bf16 bytes,VALUE,GATE,HIDDEN; 6 bindings; push hidden,hc,kern,
  ngram,hist_len; kern4 dilation3, SiLU, history oldest->newest, residual add).
  Reused gemv_bf16 for key/value, mhc_norm for key/query grouped norms.
- Shader naming pitfall: push-constant members collide with SSBO instances
  (hidden/hist) -> hidden_dim/hist_len.
- ple_embedding: Q8_0 rows from GgufSet tensor_bytes (block row bytes; 136 B),
  optional per_layer_token_embd.scale. qwen4exp_ple_sample + CLI q4
  --ple-sample; path is first non-flag arg. Qwen4Config.ple_eos parsed.
## Validation
- ple_gpu_pipeline_matches_cpu_reference (real geometry hc=4 hidden=2048
  emb=2048 kern=4 ngram=3 hist=9; synthetic BF16 weights): max hidden diff
  2.74e-6, max history diff 6.23e-6; qwen4exp 9 tests 2.65s (debug).
- workspace: engine 14, gguf 7, model 1, serve 4, tokenizer 1; build clean.
- q4 --ple-sample exit 0: rows in [0,160003584); 16 rows -> 2048 f32, min
  -0.9883 max 1.0862 mean 0.0037 l2 14.123; plan 912/912, 0 missing.
- dense 8-gen ids unchanged.
## Measured qwen35moe p2 baseline (for next round)
- Cyber-Tiel 35B-A3B MTP, p2 54-token prompt, 16-gen, default ctx:
  prompt 4193.3 ms (12.9 t/s); gen 1718.2 ms (9.3 t/s; 107.4 ms/step); ids
  [561,3841,...] same; resident 2036.0 MiB; cache 4078.1 MiB (87 slots/layer x
  40 layers, 1.17 MiB/expert); pos0 239.0 ms (320/320 misses); pos1 230.8 ms;
  pos5 102.6 ms; pos10 76.7 ms (51% hit); pos15 71.6 ms; pos50 ~60 ms (79%).
- So prefill cost = early expert misses + sequential per-token projections;
  grouped prefill (unique experts, GEMM over tokens, batched MoE verify) is
  the high-value qwen35moe work; would also enable batched MTP verify.
## Notes / next
- qwen4exp still no forward engine. Remaining: QSA indexer/key pool, GDN block
  (qwen35-style GDN with qwen4exp tensors: attn_qkv_gate IQ4_XS [2048,12288],
  ssm_beta_alpha BF16 [2048,64], ssm_a ss m_dt F32, ssm_conv1d F32 [4,8192],
  ssm_norm F32 [128], ssm_out Q5_K [4096,2048]), grouped MoE (shared Q8_0 +
  experts IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/IQ2_S/Q4_K), MTP blk.40 + hc_head.
- PLE GPU pipeline needs engine wiring; table gather is host-side (20.75 GiB
  shard2; could use direct read/mmap per row).
- qwen35moe next: batched/grouped forward (likely adapt dense qwen35
  forward_batch + grouped MoE from moe.rs patterns: router GEMM, gather rows,
  gemm_iq* expert groups, scatter). Also snapshot/memory tuning.
- Docs: M6 §2.59 (flags §2.60), m6_validation, README (rounds 1-55), ARCH,
  REQ, PLAN.
