
# Round 53 handoff (qwen4exp mHC GPU pipeline)
## Done (round 53)
- shaders mhc_norm.comp (per-stream RMSNorm + folded per-stream gamma; WG per
  stream, local 256, shared tree reduce), mhc_lo.comp (SiLU(P/hc), inject
  P[rank+s]/hc), mhc_mixed.comp (mean_s xn*sigmoid(gate)), mhc_combine.comp
  (res += blk * 2*sigmoid(inj)); kernels mhc_norm/mhc_lo/mhc_mixed/mhc_combine
  (3 bindings; push 12/12/8/8).
- Test mhc_gpu_pipeline_matches_cpu_reference: hc=4, hidden=2048, rank=256;
  Q8_0-encoded synthetic down [260,8192]/up [8192,256] weights; uses
  dispatch_gemv with gemv_q8k0; **compute barriers between every stage**
  (missing barriers => ~2e-3 error); compares to CPU dequantize_row +
  mhc_mix/mhc_combine.
## Validation
- max mix diff 3.87e-7, max residual diff 2.38e-7; tolerance 1e-5*(1+|v|).
- engine 10 tests, gguf 7, model 1, serve 4, tokenizer 1; qwen4exp GPU tests
  5 pass in 0.43s; build clean; q4 plan 912/912, 0 missing; dense 8-gen ids
  unchanged.
## Notes / next
- Kernels are standalone (not yet wired into a qwen4exp engine). Algorithm:
  norm -> down gemv -> mhc_lo -> up gemv -> mhc_mixed -> block -> mhc_combine.
  For a full engine, allocate xn[hc*hidden], proj[rank+hc], lo[rank],
  inject[hc], gate[hc*hidden], mixed[hidden] per token; reuse gemv_q8k0 sets.
- PLE next: n-gram hash using parsed U64 multipliers, conv (4), per-layer table
  gather [128,160003584] Q8_0; head offsets/vocab sizes parsed.
- Then QSA indexer/key pool, GDN (fused qkv_gate, beta_alpha BF16), grouped MoE
  (Q8_0 shared + BF16/extra-IQ experts), MTP blk.40 + hc_head.
- Other open: qwen35moe batched MoE verify/prefill; snapshot/memory tuning.
- Docs: M6 §2.57 (flags §2.58), m6_validation, README (rounds 1-53), ARCH,
  REQ, PLAN.
