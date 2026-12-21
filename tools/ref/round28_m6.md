### 2.32 Round 28: qwen35 CPU reference + Q6_K dequant fix (hybrid architecture bring-up)

**qwen35 CPU reference (`crates/inf-cli/src/bin/qwen35_ref.rs`).**
- Standalone correctness oracle for the Qwen3.5 dense hybrid architecture:
  dequantizes all main-layer weights to f32 once (~16 GiB RAM; ~6 s), then runs
  the full 32-layer forward on CPU (~0.4 s/token): RMSNorm + residual, Gated
  DeltaNet layers (`ssm` conv4 + silu, L2-normalized q/k, sigmoid beta,
  softplus+ssm_a decay gate, delta-rule state `[32][128][128]`, gated RMSNorm,
  `ssm_out`), full-attention layers every 4th block (`attn_q` joint Q+gate per
  head 512 = q256+gate256, q/k RMSNorm, partial NEOX RoPE on first 64 dims,
  GQA 16/4 x256, sigmoid gate, `attn_output`), silu FFN, tied LM head. MTP
  block `blk.32` is skipped (main 32 layers only).
- This gives a validated, inspectable implementation of the qwen35 math to
  port into the Vulkan engine; it is a reference tool, not the production path.
- Debug hooks kept for future kernel work: `QWEN35_REF_TOP` (top-8 logits),
  `QWEN35_REF_LAYERS` (per-layer norms/first values), `QWEN35_REF_L0` (layer-0
  intermediates).

**Validation vs llama.cpp b13413 (Qwen3.5-4B-UD-Q5_K_XL, greedy, raw prompt).**
- Prompt `"The capital of France is"`, 8 tokens: reference text
  `" Paris.\\nA. True\\nB"` ids
  `[11751,13,198,32,13,2912,198,33]` — exact match with llama `-ngl 99`.
- Top logprobs at the prompt: ref / llama — ` Paris` -0.645 / -0.629,
  ` located` -2.817 / -2.828, ` a` -3.157 / -3.169, ` known` -3.370 / -3.408,
  ` the` -3.466 / -3.479, ` ______` -3.762 / -3.776, ` in` -3.838 / -3.851,
  `\\n` -3.814 / -3.864 (CPU f32 vs GPU/llama accumulation order).
- Layer-0 checks via `llama-debug` under WSL (prompt `"The"`): raw input
  embedding first/last values ref `[0.001254,0.001254,-0.038862]` /
  `[0.017163,0.004450,0.011442]` vs llama `[0.0013,0.0013,-0.0389]` /
  `[0.0172,0.0044,0.0114]`; `attn_norm-0` ref
  `[0.185328,0.154079,-4.325703,0.142...]` vs llama
  `[0.1853,0.1541,-4.3257,...]`.

**Bug found and fixed: `inf-gguf` Q6_K dequant read wrong scales for the second
128-value half.** `dequant_q6_k` handled both `n128` halves but indexed
`sc[is+...]` without advancing `sc` by 8 per half (ggml: `sc += 8` inside the
`n128` loop). Every 256-value block's second half (values 128..255) therefore
used the first half's scales (`sc[0..7]` instead of `sc[8..15]`); raw token
embeddings had the last 128 dims scaled/sign-flipped, which made the whole
forward diverge (garbled top tokens). Fixed with `scb = &sc[n128*8..]`; added
unit test `q6_k_second_half_uses_its_own_scales` (synthetic block with
scales 1 vs 2 expects -32 vs -64). This path is the CPU dequantize_row used by
the reference tool and any CPU consumer; GPU kernels were unaffected (and
already matched llama on ERNIE). After the fix Q5_K/Q8_0/F32 dequant and the
hybrid math all validate against llama.

**Next:** port qwen35 dense to the Vulkan engine using the reference as oracle:
arch config/validation, full-attention kernels (head_dim 256, GQA 16/4,
q/k RMSNorm + 64-dim partial RoPE, sigmoid output gate, grouped prefill), Gated
DeltaNet (conv, L2 norm, delta recurrence/state, gated norm), then MTP head;
then qwen35moe (IQ2_S MoE + shared expert + Q3_K/Q8_0 MTP block). qwen4exp/
split-GGUF remains later.

'''
