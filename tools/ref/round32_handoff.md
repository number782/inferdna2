# Round 32 handoff (qwen35moe Vulkan engine; MTP/expert-cache pending)
## Done (round 32)
- inferdna2-engine/src/qwen35moe.rs Qwen35MoeEngine; Runner::Qwen35Moe;
  Session routes arch qwen35moe (spec rejected for qwen35 family; prefix reuse
  off; kv=f16 display). ModelConfig accepts qwen35moe (main layers 40 = 41-1;
  ffn from expert_shared_feed_forward_length; is_moe).
- Shaders: IQ2_S ty=1 branch in moe_gate_up_silu_iq.comp; reuse
  moe_down_accum_iq (ty=2 IQ3_XXS, ty=4 IQ4_XS) + moe_reduce_residual;
  new q35_shexp_add.comp (sigmoid gate for shared expert); q35 attention/GDN
  shaders reused with n_kv=2 (GQA 16/2).
- Engine bring-up: Gguf moved into engine (mmap; no 13GiB copy), resident
  non-expert weights 2036MiB VRAM, per layer the 8 selected experts copied from
  mmap -> host staging -> ~9.4MiB VRAM slot (goff/uoff/doff + IQ tables at
  tab_word); 2 queue submits/layer (attn+router readback; expert copy+MoE+
  shared); token-by-token; f32 KV 10 full layers; conv/delta state 30 layers.
  QWEN35MOE_DBG=1 stage debug kept.
- Validation (greedy; llama b13413):
  * raw "The capital of France is" 16-gen:
    " Paris.\nThe capital of France is Paris.\nThe capital of France is"
    ids [11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]
    == llama; prompt 5 tok 982.8 ms (5.1 t/s); 16 gen 2159.7 ms (7.4 t/s,
    135.0 ms/tok); load: resident 2036.0 MiB; mmap data 12.7 GiB in 1.8s.
  * p2 55 tok -> " The quick brown fox jumps over the lazy"
    ids [561,3841,13477,37550,33075,888,279,15217] == llama; prompt 7533.6ms
    (7.3 t/s); 8 gen 876.3ms (9.1 t/s, 109.5 ms/tok).
  * chat mode: qwen35moe template fails another startswith site -> built-in
    ChatML fallback (warning); 4-gen "Hi! How can"; 117.7 ms/tok.
  * --spec prompt rejected: "speculative decoding is not supported for qwen35 yet".
- Docs: M6 2.36 (flags 2.37), validation round32, README, ARCH, REQ, PLAN.
- cargo build --release clean; tests pass.
## Next
1. qwen35moe performance: expert LRU cache (per-layer slots; hot experts stay),
   transfer scan/overlap, CPU-share for IQ2_S/IQ3_XXS/IQ4_XS (AVX2; or skip),
   grouped prefill, reduce 2 submits/layer (router readback batching).
2. MTP blk.40 (Q3_K experts, Q8_0 attn/shared, nextn.eh_proj/enorm/hnorm/
   shared_head_norm) and spec draft path; Qwen3.5-4B dense MTP too (DFlash?).
3. qwen4exp + split-GGUF (2 shards, Q8_0 per_layer_token_embd 21.7GiB, IQ1_M/
   IQ2_XXS/IQ2_XS/IQ3_S, hyper-connections 4/256, attention indexer 4x128
   top_k 2048, PLE).
4. Optional: spec rejection sampling/draft-length calibration; ERNIE/IQ
   CPU-share AVX2; ERNIE/qwen35 prompt-prefix rollback; old open gaps.
## Notes
- Expert down types: layers 34,38,39 IQ4_XS; others IQ3_XXS; gate/up IQ2_S.
- MTP blk.40 expert types Q3_K (not supported in current kernels).
- p2 llama invocation: use -p (PowerShell trimmed) or expect UTF-16 output on
  redirect; -f file produced odd output in one run.
