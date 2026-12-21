### 2.55 Round 51: qwen4exp IQ dequant primitives (IQ2_XXS / IQ2_XS / IQ1_M) bit-exact vs ggml

**Goal.** qwen4exp's MoE experts use IQ1_M (2 layer sets), IQ2_XXS (11), IQ2_XS
(9), IQ3_S (66), IQ3_XXS (10) etc. The engine had no CPU or GPU decoder for
IQ1_M/IQ2_XXS/IQ2_XS (and no grid tables). Add the reference decoders and
validate them against ggml's own `dequantize_row_iq*` on deterministic blocks.

**What landed.**
- **Grid tables** in `inf-gguf/src/iq_tables.rs`: `KMASK_IQ2XS`,
  `IQ2XXS_GRID[256]`, `IQ2XS_GRID[512]`, `IQ1S_GRID[2048]` extracted from
  `ggml-common.h`; verified existing `KSIGNS_IQ2XS` equals ggml `ksigns_iq2xs`
  byte-for-byte.
- **CPU dequant** in `inf-gguf/src/lib.rs` + `dequantize_row` dispatch:
  - `IQ2_XXS` (66 B / 256): f16 `d` + 32 u16 qs; per 32-value group four
    8-value grid bytes (low byte of each u16), sign selector bits in the second
    u32, 3-bit scale `(aux32[1]>>28)`.
  - `IQ2_XS` (74 B / 256): f16 `d` + 32 u16 qs + scales[8] (two 4-bit scales
    per 32-value group); grid index `qs&511`, sign selector `qs>>9`.
  - `IQ1_M` (56 B / 256): qs[32] + qh[16] + scales[8]; f16 super-scale
    assembled from the top nibbles of the four u16 scale words, two 3-bit
    group factors per 32-value group, four 8-value int8 grid rows with
    ±0.125 delta from qh bits 3/7.
- **Golden oracle**: `tools/ref/r51_iq_oracle.cpp` links tandem's
  `libggml-base.so` (`dequantize_row_iq2_xxs`, `dequantize_row_iq2_xs`,
  `dequantize_row_iq1_m`) and dumps 256 f32 per type on deterministic synthetic
  blocks (`r51_iq_golden.txt`). New `inf-gguf/src/iq_golden_tests.rs` embeds
  those vectors; each test requires **max abs diff 0.0 and all 256 values
  bit-exact**.
- `inferdna2 q4` plan wording updated: CPU reference dequant now covers
  IQ1_M/IQ2_XXS/IQ2_XS (+ existing K/IQ types); GPU decode kernels for those
  three are still missing (needed by the qwen4exp MoE GPU path).

**Validation.**
- `cargo test -p inferdna2-gguf`: **7 passed** (4 old + 3 new IQ golden tests;
  all bit-exact).
- Full `cargo test --workspace` passes: engine 8, gguf **7**, model 1, serve 4,
  tokenizer 1.
- `cargo build --release` clean; `inferdna2 q4 <qwen4exp shard1>` exit 0, plan
  unchanged (912/912 roles, 0 missing; expert formats IQ1_M:2 IQ2_S:22
  IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3).
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** These are CPU/reference decoders + tables, validated
bit-exact against ggml; qwen4exp still has no forward pass. Next for qwen4exp:
GPU decode kernels for IQ1_M/IQ2_XXS/IQ2_XS (or a generic IQ path using these
tables), PLE n-gram hash+conv, mHC GPU mix/combine, QSA indexer/key pool, GDN,
MoE, MTP. Other open items: batched MoE verify/prefill for qwen35moe.

'''
