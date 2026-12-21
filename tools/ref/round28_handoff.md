# Round 28 handoff (qwen35 CPU reference validated; Q6_K dequant fixed; next Vulkan qwen35)
## Done (round 28)
- crates/inf-cli/src/bin/qwen35_ref.rs: CPU reference forward for qwen35 dense
  (Qwen3.5-4B): ~16GiB f32 weights, ~0.4s/token; Gated DeltaNet (conv4, L2 q/k,
  sigmoid beta, softplus(alpha+dt)*ssm_a decay, delta state [32][128][128],
  gated RMSNorm, ssm_out), full attention every 4th layer (joint q+gate per
  head 512, q/k RMSNorm, partial NEOX RoPE 64 dims theta1e7 on pairs (j,j+32),
  GQA 16/4x256, sigmoid gate, attn_output), silu FFN, tied LM head; skips MTP
  blk.32. Debug envs: QWEN35_REF_TOP, QWEN35_REF_LAYERS, QWEN35_REF_L0.
- Validated vs llama b13413 on Qwen3.5-4B: prompt "The capital of France is"
  8-gen exact: " Paris.\nA. True\nB", ids [11751,13,198,32,13,2912,198,33];
  top logprobs within 0.02-0.05; layer0 embedding/attn_norm match llama-debug.
- Fixed inf-gguf dequant_q6_k: sc must advance 8 per n128 half (was using
  sc[0..7] for values 128..255). Added test q6_k_second_half_uses_its_own_scales.
  GPU Q6_K kernels unaffected. Q5_K/Q8_0/F32 dequant validated via exact match.
- Docs: M6_RESULTS 2.32 (2.33 flags), m6_validation round28, README, ARCH,
  REQ, PLAN. Tests: inf-gguf 3 pass; engine/serve/tokenizer pass; build clean.
## Notes for Vulkan port
- qwen35 dense dims: 32 main layers (blk.0..31) + MTP blk.32; H=2560, F=9216,
  16 q/4 kv x256, full attn layers 3,7,...,31; linear others. rope n_rot=64,
  sections [11,11,10,0] but text-only all axes=pos -> standard partial NEOX
  (theta^{-2j/64}, pair j,j+32). Full attn q+gate: attn_q out 8192 = per head
  [q(256), gate(256)]; k/v 1024; q/k RMSNorm weights [256]; sigmoid(gate)*attn
  then attn_output 4096->2560.
  Linear layer: attn_qkv 8192 (q 2048,k 2048,v 4096), attn_gate z 4096,
  alpha/beta 2560->32 each, ssm_a[32] negative, ssm_dt[32], conv1d [4,8192]
  (channel-major c*4+k, state [3] per channel, current at k=3; silu), q/k L2
  norm per 128 head (eps 1e-6), delta state 32x128x128, decay exp(gate),
  beta=(v-dot(S^k))*b, S+=k⊗delta, out=dot(S^T q)*1/sqrt(128); gated RMSNorm
  with ssm_norm[128]*silu(z); ssm_out 4096->2560.
  FFN: post_attention_norm -> gate/up (2560->9216) silu*up -> down 9216->2560.
- Reference runtime: 0.4s/token decode; prompt 5 tokens; loading 5.6s.
## Open / next
1. Vulkan engine path for qwen35 dense (new kernels: full attention decode/
   prefill with head_dim 256, q/k RMSNorm + partial NEOX RoPE, sigmoid gate,
   grouped prefill; Gated DeltaNet conv + delta recurrence + gated norm; state
   buffers [layers][32][128][128] = 2MB/layer; MTP block).
2. Then qwen35moe (IQ2_S gate/up MoE + IQ3_XXS down + shared Q6_K + Q3_K/Q8_0
   MTP block, 41 blocks).
3. ERNIE/IQ CPU-share remains disabled (scalar slow); qwen4exp/split-GGUF later.
