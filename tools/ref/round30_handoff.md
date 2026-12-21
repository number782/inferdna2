# Round 30 handoff (qwen35 CPU backend integrated; next Vulkan hybrid engine)
## Done (round 30)
- inferdna2-engine/src/qwen35_cpu.rs: Qwen35Cpu (round-28 math moved from
  qwen35_ref bin into engine; f32 weights ~16GiB, ~5s load, ~2.4s/token =
  ~0.4s logits + ~2s forward; f32 conv/delta/KV state; set_pos replays history;
  MTP blk.32 skipped).
- inferdna2-model: arch qwen35 accepted; n_layers = block_count - nextn
  (32 for Qwen3.5-4B); common fields mapped.
- Runner::Qwen35Cpu arm; Session::open selects it for qwen35, sets kv=f16 for
  display, rejects --spec ("not supported with the qwen35 CPU backend yet"),
  verify_drafts errors, calibration/profile hooks no-ops.
- inferdna2 run S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf --prompt "The capital of
  France is" --raw --max-new 8 --ctx 128 --token-ids:
  " Paris.\nA. True\nB", ids [11751,13,198,32,13,2912,198,33] == llama.
  Logs: [qwen35-cpu] 32 main layers loaded in ~5s; prompt 5 tok 12.2s;
  8 gen 19.3s (2.4s/tok).
- inferdna2-qwen35-ref now thin wrapper over Qwen35Cpu; debug envs
  QWEN35_REF_TOP/LAYERS/L0, QWEN35_LOAD_VERBOSE kept.
- Docs: M6 2.34 (flags 2.35), validation round30, README, ARCH, REQ, PLAN.
- Correction: round-28 "~0.4 s/token" was lm-head logits only; full CPU
  forward is ~2.4 s/token. README/M6 updated.
## Next (architecture)
1. Vulkan qwen35 dense engine: new shaders + engine path using existing gemv/
   rmsnorm/silu/add/embed/deqrow kernels where possible:
   - full attention every 4th layer: joint q+gate per head (512 = q256+gate256),
     q/k RMSNorm [256], partial NEOX RoPE first 64 dims (theta^{-2j/64}), GQA
     16/4 x256, sigmoid gate on attn output, attn_output 4096->2560, KV f32/f16;
   - Gated DeltaNet: conv1d k=4 [8192] + silu + state (3/channel), L2 norm q/k
     (2048 each), sigmoid beta, softplus(alpha+dt)*ssm_a decay, delta state
     32x128x128 (2MB/layer), out=S^Tq/sqrt(128), gated RMSNorm (ssm_norm 128 *
     silu(z 4096)), ssm_out 4096->2560;
   - Q5_K/Q6_K/Q8_0 dense FFN; token-by-token prompt first (grouped prefill
     later); MTP blk.32 next.
   Oracle: Qwen35Cpu + llama-debug layer dumps; llama-debug under WSL at
   /mnt/s/tandem.cpp/build/bin/llama-debug is useful for tensor checks.
2. qwen35moe (Cyber-Tiel 35B A3B): 40 main + MTP blk.40, 256 experts top-8
   FFN512 IQ2_S gate/up + IQ3_XXS down, shared Q6_K expert w/ gate_inp_shexp,
   Q3_K/Q8_0 MTP block, MTP nextn.*; needs IQ2_S MoE kernels + hybrid block.
3. Later: qwen4exp/split-GGUF, ERNIE/IQ CPU-share (AVX2), spec rejection
   sampling/draft calibration.
## Notes
- crates/inf-gguf directory still historical name (package inferdna2-gguf).
- Legacy INF_* env vars kept; binary inferdna2.exe / inferdna2-qwen35-ref.exe.
- Qwen3.5-4B CPU fallback uses ~16GB host RAM; keep in mind when running
  benchmarks (GPU free).
- Also fixed Qwen3.5 chat-template rendering (startswith/endswith rewrite +
  qwen35 ChatML fallback): `inferdna2 tok Qwen3.5 --chat hi` -> 13 tokens;
  chat-mode `inferdna2 run --prompt hi --max-new 1` -> "Hello".
