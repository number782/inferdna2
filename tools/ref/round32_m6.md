### 2.36 Round 32: qwen35moe (35B-A3B, IQ2_S/IQ3_XXS/IQ4_XS experts, shared expert) on Vulkan

**What landed.** `Qwen35MoeEngine` (`crates/inferdna2-engine/src/qwen35moe.rs`),
`Runner::Qwen35Moe`, selected by `Session::open` for arch `qwen35moe`
(Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf; MTP `blk.40` skipped):
- 40 main layers: 30 Gated DeltaNet + 10 full-attention (`full_attention_interval`
  4), reusing the round-31 q35 attention/GDN shaders (`q35_qprep/kprep/vstore/
  attn/conv/delta/gnorm`; GQA is 16 Q / **2** KV heads × 256 here, the shaders
  take `n_kv` from push constants). Hidden 2048, full layers `attn_q` 8192
  (joint q+gate), `attn_k/v` 512, `attn_output` 4096→2048.
- Every layer is MoE: 256 routed experts top-8, expert FFN 512 (`ffn_gate_exps`/
  `ffn_up_exps` IQ2_S, `ffn_down_exps` IQ3_XXS on 37 layers / **IQ4_XS** on
  layers 34/38/39), router `ffn_gate_inp.weight` F32 [2048,256] + softmax top-8
  renormalized; plus always-on shared expert 512 (`ffn_gate/up/down_shexp` Q6_K
  / Q8_0) scaled by `sigmoid(ffn_gate_inp_shexp · xn)` (`q35_shexp_add`).
- New kernel: IQ2_S branch (`ty=1`, 82 B/block) in `moe_gate_up_silu_iq.comp`;
  IQ3_XXS/IQ4_XS down reuses `moe_down_accum_iq.comp` (`ty=2`/`4`);
  `moe_reduce_residual.comp` sums the 8 expert outputs; new
  `q35_shexp_add.comp` (sigmoid-gated shared-expert add).
- `ModelConfig`: accepts `qwen35moe` (main layers = `block_count - nextn` = 40;
  `ffn` falls back to `expert_shared_feed_forward_length` when there is no dense
  `feed_forward_length`; expert/shared counts parsed).
- Bring-up engine design: whole GGUF is **mmap'd** (no 13 GiB copy; `Gguf` moved
  into the engine), resident non-expert tensors packed into a 2036 MiB VRAM
  buffer, and per layer the 8 selected experts are copied from the mmap into a
  host staging buffer and uploaded to a ~9.4 MiB VRAM slot buffer (one
  `cmd_copy_buffer` + IQ tables at the end of the buffer). No cross-token
  expert cache, overlap, CPU-share, or grouped prefill yet; prompt tokens run
  token-by-token; two queue submits per layer (attention+router readback, then
  expert copy+FFN+shared). `QWEN35MOE_DBG=1` prints stage diagnostics.
- Chat template: qwen35moe's GGUF template hits another `startswith` call site
  (line 256) that is not rewritten; `render_chat` falls back to built-in ChatML
  for `qwen35` pre-tokenizer (warning logged once per encode). `tok --chat`
  13 tokens; chat 4-gen `"Hi! How can"`; `--spec` rejected for qwen35 family.

**Validation (greedy; llama.cpp b13413 `-ngl 99 --temp 0`).**
- Raw `"The capital of France is"`, 16-gen: text `" Paris.\\nThe capital of
  France is Paris.\\nThe capital of France is"`, ids
  `[11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]` —
  exact match vs llama. Prompt 5 tokens 982.8 ms (5.1 tok/s); 16 gen tokens
  2159.7 ms (7.4 tok/s, 135.0 ms/token); model load: resident 2036.0 MiB in
  VRAM, mmap data 12.7 GiB in 1.8 s.
- p2 raw (55 tokens): output `" The quick brown fox jumps over the lazy"` (ids
  `[561,3841,13477,37550,33075,888,279,15217]`), matches llama on the same
  prompt; prompt 7533.6 ms (7.3 tok/s), 8 gen 876.3 ms (9.1 tok/s, 109.5 ms/tok).
- Chat mode (built-in ChatML fallback), 4-gen: `"Hi! How can"`; prompt 2104 ms,
  gen 470.9 ms (117.7 ms/tok).
- `--spec prompt`: `error: speculative decoding is not supported for qwen35 yet`.

**Honest limits:** no expert cache / transfer overlap / CPU-share (each token
uploads ~330 MiB of selected experts: 37×8.19 + 3×9.38 MiB); two submits/layer
and a host router readback per layer; token-by-token prompt; f32 KV only for
the 10 full layers; prompt-prefix cache disabled; MTP `blk.40` skipped (so no
MTP draft yet); qwen4exp/split-GGUF still pending. Next: expert LRU cache +
overlap (or grouped prefill) for qwen35moe, MTP block/draft, then qwen4exp +
multi-shard loader.

'''
