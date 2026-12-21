
# Round 64 handoff (qwen4exp GDN GPU pipeline)
## Done (round 64)
- shaders/q4_gnorm.comp + kernel q4_gnorm (IN,Z,W,OUT; push 20 norm_f32,eps,
  n_v_heads,hd,count; sigmoid(z) instead of silu).
- Test gdn_gpu_pipeline_matches_cpu_reference: dims hidden2/groups1/rank1/
  state128/conv2; f32 weights in one buffer with offsets qkv_gate@0,
  beta_alpha@1024, conv@1028, dt@1796, a@1797, norm@1798, ssm_out@1926;
  gemv_f32 qkv_gate + beta_alpha; q35_conv; q35_delta (alpha bound at ba+4,
  beta at ba+0); q4_gnorm (Z bound at qkvz + conv_ch*4); gemv_f32 ssm_out;
  barriers between. GPU vs CPU gdn_step: out 1.05e-9, conv 0.00, delta 3.49e-10.
## Validation
- engine 22 (qwen4exp 17 = 6 GPU + 11 CPU), gguf 7, model 1, serve 4,
  tokenizer 1; build clean; q4 plan 912/912, 0 missing; dense 8-gen unchanged.
## Notes / next (rounds 19-20)
- qwen4exp GPU now: BF16 GEMV/dequant, extra IQ GEMV, mHC pipeline, PLE
  pipeline + table gather, qsa_score, GDN step (f32 test). Missing: QSA GPU
  attention/selection, real-weight GDN wiring (IQ4_XS attn_qkv_gate via
  gemv_iq+table, BF16 ssm_beta_alpha -> f32, Q5_K ssm_out via gemv_q5k),
  grouped MoE GPU (shared Q8_0 + IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/IQ2_S/Q4_K
  experts), MTP blk.40 + hc_head, forward engine wiring on 35.6 GiB/2-shard
  model with 20.75 GiB PLE table.
- qwen35moe: per-layer cache 98 slots/layer; verify snapshot 62.8 MiB;
  MTP parity. Big wins left: batched verify/grouped prefill or 64-bit cache
  offsets. Dense MTP 1.41x/1.12x.
- Docs: M6 §2.68 (flags §2.69), m6_validation, README (rounds 1-64), ARCH,
  REQ, PLAN.
