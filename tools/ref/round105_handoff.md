# Round 105 handoff — 8-row routed-down batch, fixed shared-Q8 gate/up, deferred MoE submit

Follow-up to round 104 (`round104_handoff.md`, commit `5562f05`). User said
"ok go for it" -> went after the remaining exact MoE time. Still RX 6600M
(8 GB), desktop loaded; A/B interleaved in the same window. Net: ~2.3 ms/token
from this round's three changes, all **bit-identical**; 48-gen is now
~35-37 ms/step (sync 37.7-38.7 in the same window), prompt 144.7 ms.

## 1. What landed

### Microbench harness (`qwen4_moe_kernels_bench`, ignored)
In `muse_gpu.rs` bench module: builds Qwen4-like IQ3_S routed cache (8 experts
gate/up/down), shared Q8_0 gate/up/down, X/O slot buffers; runs groups in
burst=20 within one submit. Measured (ms/layer):
- old routed gate/up+silu 0.0884-0.0904 -> fused 0.061-0.064
- old shared gate/up (2 Q8_0 GEMVs) 0.0143-0.0157 -> fused 0.0175-0.0184
  (first r104 version was **0.0361** — it held `xs[8]` across both dots)
- routed down batch 0.0519-0.0547 -> down8 0.0348-0.0361
- shared down 0.0094-0.0111
- mHC stage: old down+lo 0.0160 vs fused down_lo 0.0164; old up+mixed 0.0151
  vs fused up_mixed 0.0164 (see negatives)

### `gemv_iq_down8.comp` (via `tools/ref/gen_down8.py` from `gemv_iq.comp`)
- Small in_dim (nblocks <= 2; Qwen4 ff=512) routed-IQ down batch: one wave =
  **8 rows** (two 16-lane halves x 4 rows); each lane loads its x slice (8
  vec4 per ib) once and reuses it for 4 rows via `iq_block_dot_x`; the 16-lane
  in-order reduction is kept -> bit-identical. Push 17 u32 (same layout as
  `gemv_iq_batch`); grid ceil(out/64) x n_exp.
- `FwdKernels.gemv_iq_down8` (3 bindings, 68 B); `moe_down8_iq_set`
  (W=cache, X=x_buf, O=o_buf); used in `moe()` for IQ down when ff <= 512;
  `INF_QWEN4_NO_DOWN8=1` falls back to the 2-row batch; extra-IQ down unchanged.
- 0.0547 -> 0.0361 ms/layer (-35%, 68 -> 103 GB/s); 48-gen A/B all
  39.7/39.1/39.2 vs down8-off 40.5/40.2/39.9 (~0.8-1.0 ms/token).

### Fused shared Q8 gate/up fixed
- `gemv_q8_gateup.comp`: removed the `xs[8]` array; per block load d0/d1 and
  accumulate each g's four x floats directly into local block sums s0/s1,
  then a0 += s0 (same per-row order as gemv_q8_0). 0.0361 -> 0.0175-0.0184
  ms/layer; old 2 GEMVs alone are 0.0147, but the fused kernel also removes
  the shared silu kernel + barrier on fused layers (30/40).

### Deferred MoE submit (exact; ~1.4 ms/token)
- MoE's output is only consumed on the device by the next pipe
  (combine -> mHC -> ...), so it needs no host wait.
- `Qwen4Gpu`: second command buffer `moe_cmd` (allocated with `cmd` from the
  same pool), `moe_fence`, `moe_pending: Cell<bool>`. `moe()` records into
  `moe_cmd`.
- Default (`INF_QWEN4_MOE_DEFER` unset, `INF_QWEN4_GPU_TRACE` off): `moe()`
  ends `moe_cmd`, `submit_async(compute, moe_cmd, moe_fence)`, sets pending,
  returns. The next pipe's own marker/fence wait (same compute queue,
  submission order) guarantees MoE completion before its results are used;
  the next `moe()` does `wait_fence(moe_fence)` to reset it before reusing
  `moe_cmd`/fence. Non-defer: `poll.finish(moe_cmd, moe_fence)`.
- Trace forces sync so `wait` remains meaningful; `INF_QWEN4_MOE_DEFER=0`
  forces sync for A/B.
- **Bug found/fixed**: `moe_gate_dispatch` recorded shared/extra-fallback
  gate/ups into `self.cmd`; it now takes a `cmd` parameter and records into
  `moe_cmd`. (Symptom: deterministic wrong logits whenever the MoE cmd buffer
  differed, especially old-path/all-old configs.)
- Exact: logits 17.591295/16.203796/16.121712, ids
  `[11751,13,561,6511,314,9338,369,11751]`, 24-gen ids identical; also exact
  with `INF_GPU_POLL=0` (plain fence path).
- 48-gen A/B (same window): **defer 35.1/36.5/37.3 vs sync 37.7/37.8/38.7
  ms/step** (~1.3-1.6 ms/token); prompt **144.7 ms** vs 157.5 ms.

## 2. Negatives (tried and reverted)

- **mHC fusion**: `mhc_down_lo.comp` (down GEMV + lo epilogue) and
  `mhc_up_mixed.comp` (up GEMV + gated stream mean) were added, verified exact
  end-to-end, then microbenched: 0.0164 vs 0.0160 (down+lo) and 0.0164 vs
  0.0151 (up+mixed) ms/stage -> slightly **slower**; the separate 1-3 us mHC
  kernels are nearly free and the epilogues add register pressure. Removed
  both kernels/sets/branch (`INF_QWEN4_MHC_OLD` no longer exists).
- **LFU cache** and **decay-write elimination** were already rejected in
  round 104 (reverted).

## 3. Tests / exactness
- `cargo test --release --workspace`: engine **45 passed + 11 ignored** (new
  qwen4_moe_kernels_bench ignored), gguf 7, model 1, serve 6, tokenizer 2.
- Qwen4 exact logits/ids (default, defer on); 24-gen ids
  `[11751,13,561,6511,314,9338,369,11751,13,561,6511,314,9338,369,11751,13,
  271,760,6511,314,9338,369,11751,13]`; `INF_GPU_POLL=0` exact; trace path
  works (280 moe lines for 7 tokens incl. prompt).

## 4. Current Qwen4 picture (48-gen, loaded desktop)
- defer + exact fusions + down8: ~35.1-37.3 ms/step; sync: 37.7-38.7.
- Relative deltas this round: down8 ~0.9 ms, defer ~1.4 ms, shared-Q8 fix
  ~0.5 ms; round-104 gate/up+GDN ~0.3 ms.
- MoE kernels ~0.126 ms/layer (5.0 ms/token): routed gate/up ~0.062 (7.2 MB,
  ~115 GB/s near copy ceiling), down8 ~0.036 (3.6 MB, ~100 GB/s), shared
  gate/up + down ~0.027 (3.3 MB, ~120 GB/s). Expert DMA ~6 ms/token. GDN
  ~12.6 ms, near its DRAM floor.
- Most submits per layer are forced by host reads: router logits for top-k
  (GDN/QSA/ffn pipes) and QSA projections; MoE was the one removable wait and
  is now deferred.

## 5. Next ideas (diminishing)
1. DLD with a real quality harness: top-6 loses ~4-5 ms (lossy; greedy
   diverges at token 5, loops; opt-in `INF_QWEN4_DLD`). Only multi-ms lever.
2. GPU-side top-k + expert cache management would remove the router-logit
   host read and allow GDN/ffn pipes to defer too — a larger redesign.
3. Extra-IQ (IQ2_XXS/IQ2_XS/IQ1_M; 10 layers) gate/up + down fused/down8
   variants: ~0.3-0.4 ms, moderate shader work.
4. MoE DMA overlap on transfer queue (~1 ms net at best, extra submits).
5. Dense/Muse side: hardware XT (256 GB/s) would speed GDN projections,
   shared experts and Muse head; MoE is DMA/small-kernel bound.
