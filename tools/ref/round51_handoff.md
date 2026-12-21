
# Round 51 handoff (qwen4exp IQ dequant primitives)
## Done (round 51)
- inf-gguf/src/iq_tables.rs: appended KMASK_IQ2XS [u8;8], IQ2XXS_GRID
  [u64;256], IQ2XS_GRID [u64;512], IQ1S_GRID [u64;2048] from ggml-common.h.
  KSIGNS_IQ2XS existing == ggml ksigns_iq2xs (verified).
- inf-gguf/src/lib.rs: dequant_iq2_xxs (66 B: d f16, 32 x u16; grid low bytes,
  signs from hi bits, 3-bit scale hi>>28), dequant_iq2_xs (74 B: +scales[8],
  grid q&511, sign q>>9, 4-bit scales lo/hi), dequant_iq1_m (56 B: qs[32],
  qh[16], scales[8]; scale union from top nibbles of 4 u16; 3-bit factors;
  8-value int8 grids; +/-0.125 deltas from qh bits 3/7); dispatch in
  dequantize_row.
- Oracle: tools/ref/r51_iq_oracle.cpp links tandem libggml-base.so
  (dequantize_row_iq2_xxs/iq2_xs/iq1_m); deterministic blocks (byte i =
  (i*37+11+salt)&0xff; iq2 d=1.0; iq1_m scales 0x33); r51_iq_golden.txt.
- inf-gguf/src/iq_golden_tests.rs (mod registered in lib.rs): 3 tests, 256
  values each, require max abs diff 0.0 and bit-exact count 256.
- qwen4exp plan wording updated (CPU reference dequant covers IQ1_M/IQ2_XXS/
  IQ2_XS; GPU decode kernels still missing).
## Validation
- cargo test -p inferdna2-gguf: 7 passed (3 new golden, bit-exact).
- cargo test --workspace: engine 8, gguf 7, model 1, serve 4, tokenizer 1.
- cargo build --release clean; inferdna2 q4 plan exit 0 unchanged (912/912,
  expert formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10
  Q4_K:3); dense 8-gen ids unchanged.
## Notes / next
- CPU/reference only; no qwen4exp forward yet. Next candidates:
  1) GPU decode kernels for IQ1_M/IQ2_XXS/IQ2_XS (tables now in inf-gguf;
     qwen4exp MoE needs them; could also be a generic iq2_xxs/iq2_xs/iq1_m
     GEMV similar to gemv_iq or dedicated like qwen35moe's IQ kernels).
  2) PLE n-gram hash+conv+gather CPU reference (U64 multipliers parsed;
     head_offsets/vocab sizes; PLE table Q8_0 [128,160003584] in shard2).
  3) mHC GPU kernels (mhc_mix/mhc_combine reference exists).
  4) QSA indexer/key-pool; GDN; MoE; MTP.
- Also open: qwen35moe batched/grouped MoE verify + prefill (MTP parity ->
  speedup); snapshot/memory tuning.
- Docs: M6 §2.55 (flags §2.56), m6_validation, README (rounds 1-51), ARCH, REQ,
  PLAN.
