### 2.57 Round 53: qwen4exp mHC read/combine GPU pipeline (validated vs CPU reference at real geometry)

**Goal.** Port the mHC hyper-connection math (CPU reference from round 50) to
the GPU using the real qwen4exp geometry (4 streams, hidden 2048, rank 256)
and the real weight formats (hc_*_norm F32 per-stream gamma [8192],
hc_*_down_inject Q8_0 [8192,260] including the 4 inject rows, hc_*_up Q8_0
[256,8192]).

**What landed.**
- **Four elementwise kernels** (`crates/inferdna2-kernels/src/lib.rs`):
  - `mhc_norm` (`shaders/mhc_norm.comp`, X/W/O, push hidden,hc,eps): one
    workgroup per stream, 256 threads; RMSNorm over hidden per stream with the
    folded per-stream gamma `w_norm[s*hidden+i]`.
  - `mhc_lo` (P/LO/INJ, push rank,hc,inv_hc): `lo[r] = SiLU(P[r]/hc)`,
    `inject[s] = P[rank+s]/hc` (one 1/hc scale applied to the fused down+inject
    projection, matching the reference non-folded convention).
  - `mhc_mixed` (XN/GATE/OUT, push hidden,hc): `mixed[i] = (1/hc) * sum_s
    xn[s*hidden+i] * sigmoid(gate[s*hidden+i])`.
  - `mhc_combine` (RES in-out/BLK/INJ, push hidden,hc, grid [ceil(hidden/256),
    hc]): `res[s*hidden+i] += block_out[i] * 2*sigmoid(inject[s])`.
- **Down/up projections reuse existing `gemv_q8k0`** with `dispatch_gemv` and
  `MatRef`: down `[260,8192] @ xn`, up `[8192,256] @ lo`; the caller inserts
  compute→compute pipeline barriers between stages (test includes them; without
  barriers the first version was off by ~2e-3).
- **GPU validation** (`qwen4exp::tests::mhc_gpu_pipeline_matches_cpu_reference`):
  synthetic deterministic x/w_norm/weights encoded to real Q8_0 blocks (test
  encoder: f16 scale + round-to-nearest i8), full 6-stage GPU pipeline vs CPU
  `dequantize_row(Q8_0)` + `mhc_mix` + `mhc_combine`. Result:
  **max mixed diff 3.87e-7, max residual diff 2.38e-7** (tolerance 1e-5·(1+|v|));
  test runs on the RX 6600M (~0.4 s with the other qwen4exp GPU tests) and
  skips without Vulkan.
- `inferdna2 q4` plan updated: mHC read/combine GPU kernels implemented; missing
  ops now PLE n-gram hash+conv+gather, QSA indexer/key-pool sparse attention,
  GDN, grouped/batched MoE, MTP block.

**Validation.**
- `cargo build --release` clean (4 new shaders compile/validate);
  `cargo test --workspace` passes: engine **10** (qwen4exp 5), gguf 7, model 1,
  serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; expert formats
  IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3.
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** No qwen4exp forward yet; mHC is now GPU-ready as
standalone kernels + Q8_0 GEMV. Next: PLE n-gram hash+conv+gather, QSA
indexer/key pool, GDN block, grouped MoE (using BF16/extra-IQ GEMV or new
grouped kernels), MTP block. Also open: batched MoE verify/prefill for
qwen35moe (MTP parity → speedup); snapshot/memory tuning.

'''
