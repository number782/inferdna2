### 2.56 Round 52: qwen4exp extra IQ GPU GEMV (`gemv_iq_extra`: IQ2_XXS / IQ2_XS / IQ1_M)

**Goal.** Follow round 51's CPU dequant + tables with GPU compute: a single
token GEMV kernel for the three qwen4exp expert formats that had no GPU path
(IQ2_XXS 11 expert sets, IQ2_XS 9, IQ1_M 2), so the MoE/MTP path can read them
without dequantizing weights.

**What landed.**
- **Packed extra tables** (`iq_tables::extra_table_words()`, 5666 u32 words):
  KSIGNS_IQ2XS @ word 0 (32 words), KMASK_IQ2XS @ 32, IQ2XXS_GRID @ 34
  (512 words), IQ2XS_GRID @ 546 (1024), IQ1S_GRID @ 1570 (4096); each 64-bit
  grid entry is two little-endian u32 words. The existing `table_words()`
  layout (2852 words) used by older IQ kernels is untouched.
- **`gemv_iq_extra.comp` / `gemv_iq_extra` kernel** (bindings W, X, O, T;
  wave32 per row; push 16 = `w_byte_off, in_dim, out_dim, ty`; `ty` 0/1/2 =
  IQ2_XXS/IQ2_XS/IQ1_M): lane `grp = lane&7` owns the 32-value group `grp` of
  every 4th 256-value super-block; X is vec4; W read as raw bytes; grid/sign
  bytes fetched from T. Mirrors the CPU dequant math: IQ2_XXS aux u32 pair +
  hi>>28 scale + 7-bit sign selectors; IQ2_XS u16 q (grid q&511, signs q>>9)
  with 4-bit lo/hi scales; IQ1_M packed f16 scale union, per-group 3-bit
  factors, four int8 grid rows with ±0.125 deltas.
- **GPU validation** (`qwen4exp::tests::iq_extra_gemv_matches_cpu_dequant`):
  synthetic W rows (in_dim 512 = 2 blocks, 3 output rows per type) and an f32
  X vector; GPU result compared to CPU `dequantize_row` + dot product; all
  3 types × 3 rows pass with tolerance 1e-4·(1+|expect|). Skips cleanly if
  Vulkan is unavailable.
- `inferdna2 q4` plan wording updated: single-token GPU GEMV for IQ1_M/IQ2_XXS/
  IQ2_XS implemented; grouped/batched MoE kernels, mHC/PLE/QSA/GDN/MTP still
  missing.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **9**
  (qwen4exp: bf16, mHC, bf16 GPU, new IQ GPU), gguf 7 (IQ CPU golden),
  model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0 unchanged: 912/912 roles, 0 missing; expert
  formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3.
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** Still no qwen4exp forward. Done for qwen4exp so far:
loader/config/plan, BF16 dequant+GEMV, mHC reference, IQ2_XXS/IQ2_XS/IQ1_M CPU
dequant (bit-exact vs ggml) + single-token GPU GEMV. Next: PLE n-gram hash+conv
+ gather, mHC GPU mix/combine, QSA indexer/key-pool, GDN + grouped MoE, MTP;
and qwen35moe batched MoE verify/prefill (MTP parity → speedup).

'''
