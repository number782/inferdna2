
# Round 52 handoff (qwen4exp extra IQ GPU GEMV)
## Done (round 52)
- iq_tables.rs: extra_table_words() -> Vec<u32> 5666 words:
  EXTRA_KSIGNS=0 (32), EXTRA_KMASK=32 (2), EXTRA_IQ2XXS=34 (512),
  EXTRA_IQ2XS=546 (1024), EXTRA_IQ1S=1570 (4096); grids as two LE u32 per u64.
- shaders/gemv_iq_extra.comp + kernels::gemv_iq_extra (4 bindings W,X,O,T;
  Some(32), push 16: w_byte_off,in_dim,out_dim,ty where ty 0=IQ2_XXS,
  1=IQ2_XS, 2=IQ1_M). Lane mapping: grp=lane&7 (32-value group), b0=lane>>3,
  stride 4 superblocks; X vec4; W raw bytes; tables via T.
- qwen4exp.rs test iq_extra_gemv_matches_cpu_dequant (synthetic blocks same
  construction as round-51 oracle; CPU dequantize_row+dot; 1e-4 tolerance).
- q4 plan wording updated (single-token GPU GEMV for 3 extra IQ types; grouped
  MoE/mHC/PLE/QSA/GDN/MTP still missing).
## Validation
- engine qwen4exp tests 4 passed (0.23s; GPU tests executed); workspace:
  engine 9, gguf 7, model 1, serve 4, tokenizer 1.
- build clean; q4 plan exit 0 unchanged; dense 8-gen ids unchanged.
## Notes / next
- GEMV is per-row wave32; no grouped/batched MoE kernels for these types yet.
- Next qwen4exp: PLE n-gram hash+conv+gather (U64 multipliers parsed; huge PLE
  table Q8_0 [128,160003584] shard2), mHC GPU kernels (reference exists), QSA
  indexer/key pool, GDN, grouped MoE (IQ2_XXS/IQ2_XS/IQ1_M via gemv_iq_extra or
  grouped variants), MTP.
- Also open: qwen35moe batched MoE verify/prefill (MTP parity -> speedup);
  snapshot/memory tuning.
- Docs: M6 §2.56 (flags §2.57), m6_validation, README (rounds 1-52), ARCH, REQ,
  PLAN.
