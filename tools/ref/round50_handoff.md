
# Round 50 handoff (qwen4exp foundation)
## Done (round 50)
- inferdna2-model: private Meta trait over Gguf/GgufSet; from_gguf_set;
  Qwen4Config (mHC, PLE incl. U64 ple_layer_multipliers, QSA indexer, GDN
  geometry, compress_ratios, recurrent_layers, nextn). Unit test synthetic
  qwen4exp metadata (n_layers 40, 30 recurrent/11 full incl MTP, PLE [1]).
- engine qwen4exp.rs + lib export: bf16_to_f32/f32_to_bf16; mhc_mix (grouped
  rmsnorm per stream w/ folded gamma; fused down_inject 1/hc; silu; up gate;
  sigmoid mean) and mhc_combine (2*sigmoid(inject) scatter add); qwen4exp_plan
  (role validation, quant histogram, PLE table, expert formats, missing GPU
  ops); tests: bf16 roundtrip, mhc hand case, GPU bf16 gemv+deq (skips if no
  Vulkan).
- shaders dequant_row_bf16.comp, gemv_bf16.comp; kernels deq_bf16/gemv_bf16;
  dispatch_gemv BF16; qwen35 deq_row_to BF16.
- CLI q4/q4plan/qwen4exp command + help.
## Validation
- q4 plan on Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (2 shards): 41 blocks (40+1 MTP);
  912/912 roles present; 35560.0 MiB; BF16:78 F32:335 IQ1_M:2 IQ2_S:22 IQ2_XS:9
  IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20 Q4_K:31 Q5_K:37 Q6_K:10 Q8_0:281;
  PLE table [128,160003584] Q8_0 20752.4 MiB shard2; expert formats IQ1_M:2
  IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3.
- cargo build --release clean; cargo test --workspace passes: engine 8 (5+3
  qwen4exp), model 1, gguf 4, serve 4, tokenizer 1.
- dense --spec off 8-gen ids unchanged; dense MTP p2 16-gen prompt 1012.5 ms,
  gen 366.9 ms (43.6 t/s), 16/16 accepted, ids exact.
## Notes / next
- qwen4exp forward still not implemented. Recommended order:
  1) PLE n-gram hash + conv + per-layer gather (U64 multipliers parsed; PLE
     table 160M rows Q8_0 in shard2; head_offsets/vocab sizes known).
  2) mHC GPU kernels (mix/combine; hc_* weights Q8_0/F32/Q4_K).
  3) GDN block (qwen35-style conv/delta/gnorm with qwen4exp tensors: fused
     attn_qkv_gate [2048,12288], ssm_beta_alpha BF16 [2048,64], ssm_out Q6_K/Q4_K).
  4) Full attention + QSA indexer/key pool (BF16 q/k/v, indexer BF16 q/k proj
     + norms, compress_ratios; top_k 2048; key-pool state).
  5) MoE: experts IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/IQ2_S/Q4_K; need decoders
     for IQ1_M/IQ2_XXS/IQ2_XS in kernels (CPU inf-gguf lacks IQ1_M/IQ2_XXS/
     IQ2_XS dequant too).
  6) MTP block 40 + hc_head mixer.
- Could validate early stages against qwen4exp.cpp/hparams formulas and later
  against tandem binary if loading 35.5GB in WSL becomes feasible.
- Other open: qwen35moe batched MoE verify/prefill (MTP parity -> speedup);
  qwen35moe snapshot/memory tuning.
- Docs: M6 §2.54 (flags §2.55), m6_validation, README (rounds 1-50), ARCH, REQ,
  PLAN.
