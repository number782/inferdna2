### 2.34 Round 30: qwen35 dense CPU backend wired into inferdna2 (`run`/`chat`/`bench`/`serve`)

**What landed.** The round-28 qwen35 reference forward is now a real engine backend
instead of a standalone tool:
- `crates/inferdna2-engine/src/qwen35_cpu.rs`: `Qwen35Cpu` (same validated
  Gated DeltaNet + full-attention + FFN + tied-head math; weights dequantized to
  f32 once; f32 conv/delta/KV state; ~16 GiB RAM for 4B, ~5 s load;
  ~2.4 s/token: ~0.4 s LM-head logits + ~2 s 32-layer forward). Exposes
  `new/prefill/decode_token/logits/reset/pos/set_pos`; `set_pos` replays kept
  history; `compute_logits` uses the tied token_embd.
- `inferdna2-model`: `ModelConfig::from_gguf` accepts `qwen35` (main layers =
  `block_count - nextn_predict_layers`; common fields mapped; qwen35-specific
  SSM params are read by `Qwen35Cpu`).
- `Runner::Qwen35Cpu` arm covers config/kv/max_ctx/chunk/prefill/decode/logits/
  reset/pos/set_pos/stats/profile hooks; `verify_drafts` returns an error and
  `Session::open` rejects `--spec` on this backend cleanly. `Session` sets
  `kv=f16` for display; `--kv` is ignored (state is f32).
- `inferdna2 run --raw --max-new 8` on Qwen3.5-4B: text `" Paris.\nA. True\nB"`,
  ids `[11751,13,198,32,13,2912,198,33]` — still exact vs llama.cpp; generated
  in ~19 s (~2.4 s/token) after ~12 s prompt (5 tokens) and ~5 s load.
- `inferdna2-qwen35-ref` is now a thin wrapper over `Qwen35Cpu` (single source
  of truth); debug hooks `QWEN35_REF_TOP/LAYERS/L0`, `QWEN35_LOAD_VERBOSE` kept.
- **Correction to round 28/29 wording:** the reference is ~2.4 s/token, not
  ~0.4 s/token; 0.4 s was only the lm-head logits matmul. Load ~5 s, prompt
  5 tokens ~12 s, 8 generated tokens ~19 s (~37 s total).
- This is a CPU fallback/step toward the Vulkan hybrid engine: no GPU kernels
  for Gated DeltaNet or head_dim-256/partial-RoPE/gated full attention yet, MTP
  `blk.32` is skipped, and qwen35moe is not supported yet. `inferdna2 chat`,
  `bench`, `serve` use the same Session/Runner path and therefore work slowly
  on Qwen3.5-4B; speculative decoding is rejected for qwen35 CPU.

**Next:** implement the Vulkan `qwen35` hybrid engine (new GDN/conv/delta/gated-
norm + full-attention kernels, KV f32/f16, token-by-token first then grouped
prefill), validate against `Qwen35Cpu`/llama layer by layer; then qwen35moe
(IQ2_S gate/up MoE + IQ3_XXS down, shared Q6_K expert, Q3_K/Q8_0 MTP block).
qwen4exp/split-GGUF remains later.

'''
