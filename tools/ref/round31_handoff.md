# Round 31 handoff (qwen35 Vulkan hybrid engine running)
## Done (round 31)
- New q35 shaders: q35_qprep, q35_kprep, q35_vstore, q35_attn, q35_conv,
  q35_delta, q35_gnorm; registered in FwdKernels.
- crates/inferdna2-engine/src/qwen35.rs Qwen35Engine: whole data section upload
  (3141.3 MiB, 441 tensors), f32 KV cache only 8 full-attention layers, conv
  state 32*8192*3, delta state 32*32*128*128 (~67MiB), scratch; token-by-token
  prompt; MTP skipped; full attention every 4th; Gated DeltaNet otherwise.
- Runner::Qwen35; Session default for qwen35 -> Qwen35Engine; INF_QWEN35_CPU=1
  (or INF_QWEN35_GPU=0) -> Qwen35Cpu fallback; prefix reuse forced off; --spec
  rejected for qwen35.
- Validation Qwen3.5-4B (greedy):
  * raw "The capital of France is" 8-gen: " Paris.\nA. True\nB", ids
    [11751,13,198,32,13,2912,198,33] == llama == CPU.
    prompt 5 tok 157.3 ms (31.8 t/s); gen 8 tok 240.4 ms (33.3 t/s, 30.1 ms/tok);
    ~80x faster than CPU fallback (~2.4 s/tok).
  * prompt top-5 logits Vulkan = CPU ref to 3 decimals: 18.1975/16.0261/15.6863/
    15.4734/15.3773 (Paris/located/a/known/the).
  * CPU == Vulkan: 12-gen ids [11751,13,198,32,13,2912,198,33,13,3439,198,15666];
    "The first president..." 8-gen [9565,6312,13,198,32,13,2912,198].
  * 24-gen vs llama: first 11 match; token 11 CPU and Vulkan both "Answer", llama
    "\nThinking..." -> branch sensitivity vs llama, not GPU-vs-CPU; exact claim
    only 8-gen + prompt logits.
  * chat mode 8-gen: "The capital of France is **Paris**."; prompt 529.4 ms.
- Docs: M6 2.35 (flags 2.36), validation round31, README, ARCH, REQ, PLAN.
- Build clean; tests pass.
## Limitations / next
1. token-by-token prompt (~30 ms/token); two-pass attention over full f32 KV;
   no grouped prefill; prefix cache reuse disabled; --spec rejected; MTP blk.32
   skipped; head_dim 256 / state 128 assumed.
2. qwen35moe (Cyber-Tiel): 40 main + MTP blk.40; 256 experts top-8 FFN512 IQ2_S
   gate/up + IQ3_XXS down; shared Q6_K expert w/ gate_inp_shexp; attn
   Q6_K/Q8_0; MTP layer Q3_K/Q8_0 + nextn.*; reuse q35 GDN/full-attn shaders +
   MoE IQ2_S kernels (new: moe gate_up/down for IQ2_S, router, shared expert).
3. Then qwen35 grouped prefill + faster attention; qwen4exp/split-GGUF later;
   ERNIE/IQ CPU-share AVX2; spec rejection sampling/draft calibration.
## Notes
- crates/inf-gguf directory historical name; binary inferdna2.exe; env INF_* legacy.
- Qwen35Engine::set_pos no-op (Session forces reuse=0); reset zeroes conv/delta
  state via zero_f32; KV not cleared (overwritten by pos).
