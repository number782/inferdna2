# Round 26 handoff (IQ diagnosis done; tokenizer + scoping; next: qwen35 hybrid)
## Done
- QWEN35_PRETOKENIZER + pre=qwen35|qwen4 in inf-tokenizer; matched llama-tokenize
  on Qwen3.5-4B, Cyber-Tiel qwen35moe, Qwen4 shard1 (contractions/unicode/code).
- inf gguf byte sizes IQ2_XXS 66, IQ2_XS 74, IQ1_S 50, IQ1_M 56; --verbose
  inspects Qwen4 shards/qwen35/qwen35moe.
- CPU IQ kernel diagnosis: loop-only + iq3_xxs + iq3_s+iq3_xxs ids match;
  IQ4_XS needed GPU down-kernel formula (whole-word scales_l >> 4*(sub&1)).
  supported() still Q4_K/Q6_K; INF_CPU_SHARE_TYPES diagnostic; ERNIE off
  (scalar ~12 ms/expert vs 0.76 ms upload).
- Architecture scoping (see M6_RESULTS 2.30):
  * qwen35 dense 3.15GB: 33 blocks incl MTP blk.32; hidden 2560, FFN 9216,
    16q/4kv x256, partial RoPE (64 dims, 4 sections, theta 1e7), full attn
    layers 3,7,...,31, Gated DeltaNet elsewhere (inner 4096, 16 k / 32 v heads
    x128, conv4, state128, dt_rank32; attn_qkv 8192, attn_gate 4096, ssm_out
    4096->2560, ssm_norm 128), Q5_K/Q6_K FFN, MTP nextn.*.
  * qwen35moe 12.97GB: 41 blocks (40+MTP), hidden 2048, 16q/2kv x256, full attn
    3,7,...,39, 256 experts top-8 FFN512 IQ2_S gate/up + IQ3_XXS down (MTP layer
    Q3_K), shared Q6_K with gate_inp_shexp, MTP blk.40.
  * qwen4exp 2 shards: shard1 912 tensors + metadata; shard2 one Q8_0 PLE
    [128,160003584] 21.76GB; hyper-connections 4/256, indexer 4x128 top_k 2048,
    PLE; IQ1_M/IQ2_XXS/IQ2_XS/... ~35GB. Needs split loader + many ops.
- Docs: M6_RESULTS 2.30/2.31, m6_validation round 26, README, ARCH, REQ, PLAN.
## Open
- IQ4_XS GPU down formula vs gemv_iq/ggml reference: verify ERNIE vs llama with
  identical token ids before changing; ERNIE CPU-share needs AVX2 IQ (~<1ms/expert).
## Next
1. qwen35 dense engine bring-up (config/validation, Gated DeltaNet conv/state/
   recurrence shaders, full-attention head_dim 256 + partial RoPE, Q5_K/Q6_K
   dense FFN, MTP head; tokenizer ready). Then qwen35moe (IQ2_S MoE + shared
   expert + Q3_K/Q8_0).
2. qwen4exp/split-GGUF later (split loader, IQ1_M/IQ2_XXS/IQ2_XS, hyper-
   connections, indexer, PLE).
