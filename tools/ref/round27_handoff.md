# Round 27 handoff (IQ4_XS bug fixed; ERNIE parity restored; next qwen35 hybrid)
## Done (round 27)
- Fixed IQ4_XS scales_l bug in shaders/moe_down_accum_iq.comp (decode) and
  shaders/gemm_iq4xs_n64.comp (grouped prefill): per-byte scales_l[ib/2]
  (was whole-word shift -> only byte0 used). CPU iq4xs_dot per-byte.
- ERNIE p2 raw 16-gen now matches llama b13413 exactly:
  "I need to analyze this text. The user provided a long string of",
  ids [23,23,93958,1338,318,23962,501,2286,93937,526,2147,3618,274,1326,1530,315].
  numeric (" 7 , 8 , 9") and code (" Output: 5\nThe code") prompts match
  llama -ngl 99. Token vs grouped path agree.
- Correction: round-23 first-president exact match was with the buggy formula;
  after fix inf -> " George Washington, and he served from 1789"; llama -ngl 99
  -> " George Washington, who served from 1"; llama -ngl 0 -> " George
  Washington.\n的真命题。". Branch-sensitive; not claimed.
- CPU IQ subsets all match fixed baseline; ERNIE CPU-share remains disabled
  (scalar ~12 ms/expert vs 0.76 ms upload; supported()=Q4_K/Q6_K only).
- Docs: M6_RESULTS 2.31 (2.32 flags), m6_validation round27, README, ARCH,
  REQ, PLAN. Build/tests clean.
## Open
- ERNIE CPU-share: AVX2 IQ kernels needed (~<1ms/expert); ERNIE p2 16-gen
  after fix 1070.6 ms (14.9 t/s, 66.9 ms/tok) at cache4000 ctx4096 f16.
- qwen35 dense hybrid (Qwen3.5-4B 3.15GB) then qwen35moe (IQ2_S MoE, shared
  expert, MTP); qwen4exp/split-GGUF later.
## Next
1. qwen35 dense engine: config/arch validation, tokenizer ready; Gated DeltaNet
   (conv4, state 128, 16 k/32 v heads, QK L2 norm, sigmoid beta, softplus+ssm_a
   gate, gated RMSNorm), full attention every 4th (16q/4kv x256, q/k norm,
   partial RoPE 64/4 sections, sigmoid attn gate), Q5_K/Q6_K FFN, MTP block.
2. Then qwen35moe: 256 experts top-8 FFN512 IQ2_S gate/up + IQ3_XXS down,
   shared Q6_K expert, Q3_K/Q8_0 MTP layer, Gated DeltaNet.
