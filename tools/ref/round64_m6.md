### 2.68 Round 64: qwen4exp GDN GPU pipeline (`q4_gnorm` + `q35_conv`/`q35_delta`/`gemv_f32`) validated vs CPU `gdn_step`

**Goal.** Put qwen4exp's Gated DeltaNet on the GPU using existing qwen35
conv/delta kernels plus the one numerical difference (sigmoid output gate),
and validate the whole step against the round-58 CPU reference including the
recurrent state.

**What landed.**
- **`shaders/q4_gnorm.comp` / `q4_gnorm` kernel**: qwen35 `q35_gnorm` with
  `sigmoid(z)` instead of `SiLU(z)`, same bindings (IN, Z, W, OUT), same 20-byte
  push (`norm_f32`, eps bits, n_v_heads, hd, count), 128 threads per V head.
- **GDN GPU step assembled in a test** from existing pieces:
  `gemv_f32` for the fused `attn_qkv_gate` [qkv 8192 | z 4096] and fused
  `ssm_beta_alpha` [beta 32 | alpha 32] (f32 weight buffer with f32 offsets);
  `q35_conv` (kernel-4 history conv + SiLU on the qkv part); `q35_delta` with
  alpha bound at `ba_buf + 4` and beta at `ba_buf + 0` (qwen35 delta already
  computes `sigmoid(beta)` and `softplus(alpha+dt)*a`); `q4_gnorm` with Z bound
  at the z part of the qkv_gate output; `gemv_f32` for `ssm_out`.
- `inferdna2 q4` plan wording updated: GDN GPU pipeline implemented; remaining
  GDN engine wiring for the real IQ4_XS/BF16 projections, QSA GPU attention/
  selection, grouped MoE GPU, MTP, wiring.

**Test** (engine qwen4exp **17** = 6 GPU + 11 CPU; engine total **22**):
- `gdn_gpu_pipeline_matches_cpu_reference`: dims hidden=2, groups=1, rank=1,
  state=128, conv=2 (key_dim 128, value_dim 128, conv_ch 384, qkv_out 512) —
  q35_delta/q35_gnorm require state/hd=128. Deterministic f32 weights for all
  seven tensors; x=[1,-0.5]; GPU pipeline vs CPU `gdn_step`:
  **max out diff 1.05e-9, conv history 0.00, delta state 3.49e-10** (tolerance
  1e-4·(1+|v|)); state buffers compared elementwise (conv 384, delta 16384).

**Validation.**
- `cargo build --release` clean (new shader compiles/validates);
  `cargo test --workspace` passes: engine **22**, gguf 7, model 1, serve 4,
  tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe unchanged this round; round-63 verify snapshot trimming stands
  (62.8 MiB vs 85.9 MiB; MTP k4 ids exact incl. rollback), per-layer cache
  98 slots/layer.

**Honest status / next.** GDN now has CPU reference + GPU step validation
(f32 weights in the test; real model weights are IQ4_XS `attn_qkv_gate`,
BF16 `ssm_beta_alpha`, Q5_K `ssm_out`, so engine wiring needs dequant/table
plumbing). Still no qwen4exp forward engine: remaining QSA GPU attention/
selection, grouped MoE GPU, MTP `blk.40` + hc_head, wiring all layers on the
35.5 GiB split model. qwen35moe: cache/snapshot improvements done; bigger wins
need batched verify/grouped prefill or 64-bit cache offsets.

'''
