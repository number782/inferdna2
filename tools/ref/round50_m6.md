### 2.54 Round 50: qwen4exp foundation beyond the split loader (config/plan, BF16 compute, mHC reference)

**Goal.** Start qwen4exp inference beyond round 41's split-GGUF loader: parse the
full architecture, validate the 912-tensor role layout on the real 2-shard
model, add the BF16 compute primitives the model needs (token_embd, attn k/v,
indexer, PLE, hc head are BF16), and port the mHC hyper-connection math as a
tested reference. Full forward (GDN, QSA sparse attention/key pool, PLE n-gram
hash+conv, MoE, MTP) is still not implemented; the plan prints the gaps.

**What landed.**
- **ModelConfig for qwen4exp** (`inferdna2-model`): metadata source trait shared
  by `Gguf` and `GgufSet` (`from_gguf` / new `from_gguf_set`); `Qwen4Config`
  with full_attention_interval, mHC count/low_rank, GDN geometry
  (ssm groups/rank/state/conv/inner), indexer heads/key_len/top_k,
  `compress_ratios` (I32 x41), `recurrent_layers` (Bool x41), PLE layers,
  ngram/heads/conv/head_dim, **64-bit n-gram hash multipliers** (the file stores
  them as U64), head offsets/vocab sizes (U64), nextn layers. `n_layers = 40`
  (`block_count 41 - nextn 1`), heads 16/2 x256, specialists 256/top-8, MoE FFN
  512 + shared 512, vocab 248320. Unit test with synthetic metadata arrays.
- **`inferdna2 q4 <model>` / `q4exp_plan`** (`qwen4exp.rs` + CLI): validates all
  required roles per block (mHC attn/FFN modules, MoE+shared expert, GDN tensors
  on recurrent blocks, QKV/q-k norms + indexer on full-attention blocks, PLE
  tensors on PLE layers, MTP block `blk.40` incl. `nextn.hc_head_*`, global
  output_hc head + PLE table) and reports quant histograms / missing ops.
  On the real 2-shard Qwen4-35B-A3B GSQ model: **912 required roles present, 0
  missing**; 912 tensors, 35560.0 MiB; quant histogram BF16:78 F32:335 IQ1_M:2
  IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20 Q4_K:31 Q5_K:37
  Q6_K:10 Q8_0:281; PLE table `per_layer_token_embd` dims [128, 160003584] Q8_0
  (20752.4 MiB, shard 2); expert formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11
  IQ3_S:66 IQ3_XXS:10 Q4_K:3.
- **BF16 compute** (`shaders/dequant_row_bf16.comp`, `gemv_bf16.comp`; kernels
  `deq_bf16`/`gemv_bf16`): BF16 row dequant (round-to-nearest-even conversion in
  host helper `f32_to_bf16`/`bf16_to_f32`) and wave32-per-row BF16 GEMV wired
  into `dispatch_gemv` and `qwen35::deq_row_to`. Unit test runs both kernels on
  the GPU and matches CPU reference (`bf16_gpu_gemv_and_dequant_match_cpu`,
  skips cleanly if no Vulkan device).
- **mHC reference math** (`mhc_mix` / `mhc_combine` in `qwen4exp.rs`, exported):
  grouped RMSNorm per stream (gamma folded to 1+w by the converter), fused
  `hc_*_down_inject` projection `[lo_rank+hc, hc*hidden]` with default non-folded
  1/hc, SiLU, `hc_*_up` gate, sigmoid-gated mean over streams for the mixed
  sublayer input, and `2*sigmoid(inject)` scatter-add combine. Unit test covers
  a hand-computed hc=2 case (mix, inject, combine).
- Dense/qwen35 paths unaffected by BF16 additions; dense 8-gen ids unchanged;
  dense MTP p2 16-gen still 366.9 ms / 43.6 t/s, 16/16 accepted, ids exact.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **8**
  (was 5; +3 qwen4exp: bf16 roundtrip, mHC reference, GPU BF16 kernels), model
  **1** (new qwen4exp metadata test), gguf 4, serve 4, tokenizer 1.
- `inferdna2 q4 <qwen4exp shard1>` exit 0 with the plan above; `--help` lists it.
- Dense regression: 8-gen ids `[11751,13,198,32,13,2912,198,33]` unchanged;
  MTP p2 16-gen ids unchanged.

**Honest status / next.** qwen4exp still has no forward pass; this round adds
config, tensor-plan validation, BF16 primitives and mHC reference math. The
plan lists remaining work: mHC GPU mix/combine kernels, PLE n-gram hash+conv
(U64 multipliers now parsed), QSA indexer + key-pool sparse attention, GDN/MoE
(and decode kernels for IQ1_M/IQ2_XXS/IQ2_XS), MTP block. Also still open:
batched MoE target verify/prefill for qwen35moe (MTP parity → speedup).

'''
