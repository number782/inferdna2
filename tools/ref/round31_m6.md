### 2.35 Round 31: qwen35 Vulkan hybrid engine (Gated DeltaNet + full attention, token-by-token)

**What landed.** A real Vulkan path for the `qwen35` dense hybrid, default for
Qwen3.5-4B (CPU forward kept as `INF_QWEN35_CPU=1` fallback):
- New shaders: `q35_qprep` (joint Q+gate split per head, q RMSNorm 256, partial
  NEOX RoPE 64 dims, sigmoid gate), `q35_kprep` (k RMSNorm + partial RoPE, writes
  f32 KV cache), `q35_vstore` (V copy), `q35_attn` (GQA 16/4 x256, two-pass
  softmax over f32 KV, gate multiply), `q35_conv` (causal conv1d k=4 + SiLU over
  8192 channels with per-channel state), `q35_delta` (per V head: q/k L2 norm,
  sigmoid beta, softplus(alpha+dt)*ssm_a decay, delta rule over 32x128x128 state,
  out=S^Tq/sqrt(128)), `q35_gnorm` (gated RMSNorm). Registered in `FwdKernels`.
- `Qwen35Engine` (`crates/inferdna2-engine/src/qwen35.rs`): uploads the whole
  GGUF data section once (3141.3 MiB, 441 tensors), f32 KV cache only for the 8
  full-attention layers, conv state 32x8192x3, delta state 32x32x128x128
  (~67 MiB), scratch buffers, descriptor sets; reuses RMsNorm/GEMV(Q4_K, Q5_K,
  Q6_K, Q8_0, F32)/SiLU/residual/embedding-deq-row kernels for the rest. Token
  by token (prompt tokens run through the same decode step); no grouped prefill
  yet; MTP block skipped. Kernel assumptions validated: head_dim 256,
  ssm state/head 128, `full_attention_interval` 4, GQA mapping h/(n_head/n_kv).
- `Runner::Qwen35`; `Session::open` picks `Qwen35Engine` by default for arch
  `qwen35` (CPU fallback if `INF_QWEN35_CPU=1` or `INF_QWEN35_GPU=0`), forces
  prompt-prefix reuse off (no KV/SSM rollback yet), rejects `--spec` for qwen35.
  `inferdna2 run` logs `qwen35 Vulkan backend (token-by-token path; no grouped
  prefill/MTP yet)`.

**Validation (Qwen3.5-4B-UD-Q5_K_XL, greedy).**
- Raw prompt `"The capital of France is"`, 8-gen: text `" Paris.\\nA. True\\nB"`,
  ids `[11751,13,198,32,13,2912,198,33]` — exact vs llama.cpp b13413 (and same
  as the CPU forward). Prompt 5 tokens 157.3 ms (31.8 tok/s); gen 8 tokens
  240.4 ms (33.3 tok/s, 30.1 ms/tok) — ~80x faster than the CPU fallback
  (~2.4 s/tok).
- Prompt top-5 logits GPU: `18.197533 / 16.026127 / 15.686335 / 15.473404 /
  15.377312` (` Paris/located/a/known/the`) — identical to the validated CPU
  reference to 3 decimals and same order as llama logprobs.
- CPU vs Vulkan token-for-token: 12-gen ids both
  `[11751,13,198,32,13,2912,198,33,13,3439,198,15666]`; second prompt
  `"The first president of the United States was"` 8-gen both
  `[9565,6312,13,198,32,13,2912,198]`.
- 24-gen vs llama: first 11 tokens match; at token 11 the branch differs
  (`Answer` vs llama `\\nThinking...`). The CPU reference takes the same
  `Answer` branch, so this is model/branch sensitivity (f32 CPU/Vulkan vs
  llama), not a Vulkan-vs-CPU discrepancy; not claimed exact beyond the tested
  8-gen and prompt logits.
- Chat mode (default template, 17-token prompt), 8-gen: `"The capital of France
  is **Paris**."`; prompt 529.4 ms (32.1 tok/s), gen 239.9 ms (33.3 tok/s).

**Limitations:** token-by-token prefill (long prompts cost ~30 ms/token);
two-pass attention over the full f32 KV cache (no paged/GQA-optimized decode
kernel yet); prompt-prefix cache disabled; `--spec` rejected; MTP `blk.32`
skipped; kernel specialized to head_dim 256 / state 128; qwen35moe still
unsupported.

**Next:** qwen35moe (41 blocks incl MTP; 256 experts top-8 FFN512 IQ2_S gate/up
+ IQ3_XXS down, shared Q6_K expert with gate_inp_shexp; reuse GDN/full-attn
kernels, add IQ2_S MoE + MTP/Q3_K/Q8_0 layer), then grouped prefill/attention
optimization; qwen4exp/split-GGUF later.

'''
