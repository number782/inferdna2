
# Round 65 handoff (final verification/status)
## Done (round 65)
- Re-verified current build and recorded evidence in docs/STRETCH_STATUS.md,
  M6 §2.69, m6_validation.txt.
- Dense p2 16-gen ctx256: baseline gen 516.1 ms (31.0 t/s) vs MTP k15 382.3 ms
  (41.9 t/s) = 1.35x, 16/16 accepted, ids exact.
- qwen35moe p2 16-gen: prompt 4132.8 ms (13.1 t/s), gen 918.4 ms (17.4 t/s,
  57.4 ms/step); cache 98 slots/layer = 4055.5 MiB; ids exact. MTP k4 8-gen
  ids exact, 10/7 accepted.
- q4 plan 912/912 roles, 0 missing, 35560 MiB; --ple-sample gathers 16 rows ->
  2048 f32 (min -0.988 max 1.086 l2 14.12).
- Tests: engine 22 (qwen4exp 17 = 6 GPU + 11 CPU), gguf 7, model 1, serve 4,
  tokenizer 1; build clean; no inferdna2 processes left.
## Open (see STRETCH_STATUS.md)
- qwen4exp forward engine: QSA GPU attention/selection; GDN real-weight wiring
  (IQ4_XS attn_qkv_gate via gemv_iq + tables, BF16 ssm_beta_alpha -> f32, Q5_K
  ssm_out); grouped MoE GPU (shared Q8_0 + IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/
  IQ2_S/Q4_K experts); MTP blk.40 + hc_head; inline mHC/PLE; KV/indexer pools.
- qwen35moe: batched MoE verify / grouped prefill or 64-bit cache offsets
  (>4 GiB cache); MTP parity -> speedup needs batched target verify.
- Dense: MTP verified; optional checkpoint memory tuning (~804 MiB lazy).
- Docs: M6 §2.69 (flags §2.70), m6_validation, README (rounds 1-65), ARCH,
  REQ, PLAN, STRETCH_STATUS.md, round65_handoff.md.
