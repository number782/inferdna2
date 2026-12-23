# Round 104 handoff — Qwen4 exact fusions (GDN delta+gnorm, gate+up+SwiGLU) + negatives

Follow-up to round 103 (`round103_handoff.md`, commit `ad257ec`). User said
"ok go for it" -> wrapped the remaining exact fusion levers. Still RX 6600M
(8 GB), desktop Chrome/Steam loaded; all A/B interleaved in the same window.
Both fusions are **bit-identical** but small (~0.1-0.3 ms/token total): the
remaining Qwen4 time is expert DMA (~6 ms), small-kernel row work (50-70 GB/s
effective) and a GDN path already near its DRAM floor, not launch/barrier
count.

## 1. What landed

### GDN delta + gnorm fusion (exact)
- `shaders/q4_delta_gnorm.comp` (new kernel `FwdKernels.q4_delta_gnorm`, local
  128, 7 bindings, 36 B push): Qwen4-only fusion of `q35_delta` + `q4_gnorm`
  in one V-head workgroup. Bindings W(aux), Y, ALPHA(aux+ssm_rank*4), BETA(aux),
  STATE, OUT=`gdn_gn`, Z=`gdn_qkvz` at conv_ch; push adds `norm_f32`; the delta
  workgroup writes `gn` directly (rmsnorm(delta_out)*ssm_norm*sigmoid(z)).
  `gdn_delta_gnorm_set`; used by both `gdn_mix_pipe` and `gdn_step_pipe`;
  `INF_QWEN4_GDN_OLD=1` restores `q35_delta`+`q4_gnorm`. Qwen35/Muse kernels
  untouched.
- **Pass-1 decayed-state store kept**: eliminating it (recompute
  `state*decay` in pass 2) drifted logits 1-2 ulp (17.591293 / 16.203794 /
  16.121710 vs exact 17.591295 / 16.203796 / 16.121712) with both a bitcast
  rounding and a plain variant (FMA contraction across the recomputed
  product). Rejected; store kept -> exact.

### Fused gate+up+SwiGLU (exact; 30/40 layers)
- `shaders/gemv_iq_gateup.comp` (generated from `gemv_iq.comp` by
  `tools/ref/gen_gateup.py`): routed IQ gate+up. 256-thread WG (8 waves);
  grid x = ceil(ff/8), z = n_exp; each wave computes gate row r and up row r
  from the fused `[2*ff, hidden]` cache matrix (up at +`gate_b`) sharing one x
  slice, applies SiLU(gate)*up and writes X slot e row r directly. Push 64 B:
  w0..w7, gate_b, in_dim, out_dim, ty, tab, o_base, o_stride, n_exp; 3
  bindings (W=cache, X=mhc_mix_dev, O=x_buf slot 0). IQ3_XXS uses
  `iq3xxs_pair(gate_row, up_row)`; other types use `iq_block_dot_x` with a
  preloaded `xs[8]` (same per-row math/reduction order).
- `shaders/gemv_q8_gateup.comp`: shared Q8_0 gate+up+SwiGLU; one wave32 per
  row, x slice reused for both rows, writes X slot 8. Push 16 B: g_off,
  u_off, in_dim, out_dim; set `shexp_gateup_set` (W=shared.buf,
  X=mhc_mix_dev, O=x_buf slot 8).
- `FwdKernels.gemv_iq_gateup` (3 bindings, 64 B) and `gemv_q8_gateup`
  (3 bindings, 16 B).
- `moe()` fused path when: batch on, <= 8 experts, gate type in `gemv_iq`
  family (IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL), shared gate/up are Q8_0,
  `INF_QWEN4_NO_GATEUP_FUSE` unset. That is **30/40 layers**: IQ3_S 18,
  IQ2_S 9, IQ3_XXS 3. Extra-IQ layers (IQ2_XXS 5, IQ2_XS 4, IQ1_M 1) keep the
  batch gate/up + shared + `silu_mul_multi` path. Fused layers run **5 kernels
  / 2 barriers** (routed fused, shared fused, routed down, shared down,
  reduce) vs 7 / 3; `calls` counter updated.

### Bench additions
- `muse_gemv_bench` Qwen4 shapes (N=100, `INF_MUSE_GPU_BENCH_BURST=20`): Q4_K
  qkv 12288x2048 0.056 ms/252.7 GB/s (IC-warm), Q5_K 0.111/155.4, IQ4_XS
  0.119/112.4; Q6_K out 2048x4096 0.029/236.0, Q5_K 0.044/130.9, Q4_K
  0.026/184.1; BF16 ba 64x2048 0.009/29.6; Q8_0 mhc down 260x8192 0.016/142.4,
  mhc up 8192x256 0.014/157.9.

## 2. Results

- **Exact**: ids `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 /
  16.203796 / 16.121712; 24-gen ids identical to old in every variant (all 30
  GDN layers fused; 32 IQ gate/up layers fused; 8 extra layers old).
- 48-gen A/B (ms/step):
  | comparison | fused | old |
  |---|---|---|
  | gate/up only | 38.3 / 38.2 / 38.1 | 38.3 / 38.3 / 38.4 |
  | GDN only | 38.7 / 38.3 | 38.8 / 38.8 |
  | both vs all-old | 38.2 / 38.5 / 38.2 | 38.5 / 38.4 / 38.3 |
  -> ~0.1-0.3 ms/token (within loaded-desktop noise; kernels/barriers removed
  but each was only ~0.1-0.2 ms in total). 8-gen 42.7 ms; prompt 155.2 ms.
- Tests: `cargo test --release --workspace` green: engine **45 passed + 10
  ignored**, gguf 7, model 1, serve 6, tokenizer 2.

## 3. Negatives / why gains are small

- **LFU expert cache** (`cache_freq`, ties by oldest): 6-gen trace misses
  identical to LRU (320, 202, 271, 153, 141, 133, 82, 127, 68, 50, 44 per
  token); 48-gen LFU 38.3/38.5 vs LRU 38.4/38.4 -> no gain; reverted to LRU.
  At 90 slots, steady misses (~1.2-1.3/layer) are mostly compulsory (new
  experts each token); 90 vs 64 was also neutral earlier (slot sweep 24->90
  only helps due to the early fill/prompt phase), so **split cache >4 GiB
  (~114-120 slots) is not worth it**.
- **Decay-write elimination**: 1-2 ulp drift (see above) -> rejected.
- **NODMA diagnostic** (`INF_QWEN4_MOE_NODMA=1`, stale cache, timing only):
  38.3 vs 32.3/32.4 ms -> **expert DMA ~6.0 ms/token**.
- Steady MoE trace: ~17 ms/token incl. trace overhead; all-hit layer ~0.2 ms,
  1-miss layer ~0.4-0.5 ms. Non-DMA MoE ~10.5 ms/token is small-kernel row
  work: per layer routed gate/up ~7.2 MB + down ~3.6 MB + shared ~3.3 MB at
  ~50-70 GB/s effective (short kernels cannot saturate DRAM), plus 2-3
  barriers/poll.
- GDN 12.6 ms/token is near its DRAM/copy floor: qkv+out+BA projections ~4.5
  ms, mHC down/up ~2.4 ms, delta state ~2 ms, rest sync. GDN fusion only
  removed layout/barrier overhead (~0.3 ms).

## 4. What would actually move Qwen4 further

1. **MoE effective bandwidth** (largest exact-ish target): small experts run
   at 50-70 GB/s vs 126 GB/s copy ceiling because per-row x loads/instruction
   count dominate. Fusing did not lift throughput much; a layout/kernel that
   loads x once per block across more rows (e.g. 4-row pair for IQ3_S with x
   in registers/LDS) or a 256-thread-WG row-major variant could help, but
   earlier 4-row attempts on Q5_K regressed; needs careful tuning.
2. **DMA overlap** (~1-1.5 ms): down copies (~33% of miss bytes) on transfer
   queue with `submit_async`/`wait_fence` while gate/up runs; needs 3 submits
   + fences, extra submit cost likely eats half.
3. **mHC fusion** (~1 ms): fuse `mhc_lo` into a specialized mhc-down Q8_0
   kernel and `mhc_mixed` into an mhc-up 4-row kernel (2 stages x 30 layers).
   Small kernels; expected ~0.5-1 ms.
4. **DLD with real quality evaluation** (6 -> 37 ms, ~4-5 ms gain) — still
   lossy (diverges at token 5 with renormalized top-6); opt-in only.
5. **Hardware XT** (256 GB/s read, same 8 GB cache/DMA) would speed GDN
   projections/dense and Muse head, but MoE is DMA/cache-bound on PCIe
   (~6 ms/token) and remains the dominant cost.

## 5. Debug/environment knobs added this round
- `INF_QWEN4_GDN_OLD=1`: old `q35_delta`+`q4_gnorm`.
- `INF_QWEN4_NO_GATEUP_FUSE=1`: old gate/up+shared+silu path.
- `INF_QWEN4_MOE_NODMA=1`: timing-only skip of expert cache copies (wrong logits).
- `INF_MUSE_GPU_BENCH_BURST=N`: burst bench mode (already in r103).
