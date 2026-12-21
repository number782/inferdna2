# Round 29 handoff
## Project renamed to inferdna2
- CLI binary: target/release/inferdna2.exe (help/usage/log prefix/server ids all
  inferdna2; old inf.exe removed).
- Crates: inferdna2-{gguf,model,tokenizer,vulkan,kernels,engine,serve,cli}.
  NOTE: directory crates/inf-gguf keeps its historical path (Windows denied the
  dir rename); its Cargo package is inferdna2-gguf. All other crate dirs are
  crates/inferdna2-*.
- qwen35 reference tool: target/release/inferdna2-qwen35-ref.exe
  (crates/inferdna2-cli/src/bin/qwen35_ref.rs, explicit [[bin]]).
- Legacy INF_* env vars kept (INF_CPU_SHARE_*, INF_MOE_*, INF_SPEC_DEBUG, ...).
- Docs README/ARCH/REQ/PLAN/M6/validation updated; smoke tests passed:
  inferdna2 tok Qwen3.5 ids; Q4_K_M --cpu-share 4 8-gen ids unchanged in 450 ms;
  inferdna2-qwen35-ref -> " Paris" id 11751; cargo build/test clean.
- Workspace dir itself still S:\work\inf (not moved); user can rename the folder.
## Next (architecture)
1. Vulkan qwen35 dense engine: config/validation for arch qwen35; full attention
   every 4th layer (16q/4kv x256, joint q+gate per head, q/k RMSNorm, partial
   NEOX RoPE 64 dims, sigmoid output gate, grouped prefill) + Gated DeltaNet
   (conv1d k=4, L2 q/k, beta, softplus(alpha+dt)*ssm_a decay, delta state
   [32][128][128] 2MB/layer, gated RMSNorm, ssm_out) + Q5_K/Q6_K/Q8_0 dense FFN
   + MTP block (blk.32 nextn). CPU oracle: inferdna2-qwen35-ref (exact 8-gen
   match vs llama on Qwen3.5-4B).
2. Then qwen35moe (Cyber-Tiel 35B A3B): 41 blocks (40+MTP), 256 experts top-8
   FFN512 IQ2_S gate/up + IQ3_XXS down, shared Q6_K expert with gate_inp_shexp,
   Q3_K/Q8_0 MTP layer, MTP nextn.*; reuse Qwen3/ERNIE MoE machinery.
3. Later: qwen4exp + split-GGUF (IQ1_M/IQ2_XXS etc), ERNIE/IQ CPU-share (AVX2),
   spec rejection sampling/draft calibration.
