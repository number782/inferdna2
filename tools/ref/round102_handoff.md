# Round 102 handoff — batched expert GEMV for Qwen4 MoE (grid z = expert) + DMA findings

Follow-up to round 101 (`round101_handoff.md`, commit `caf9906`). The user said
"do it" on the proposed next lever: batched expert GEMV. Implemented and
measured; it is bit-identical and faster, but only ~1% because expert DMA is
the real MoE limiter. Details below.

## 1. What landed

### Batch kernels (new)
- `shaders/gemv_iq_batch.comp` (transformed from `gemv_iq.comp` by
  `tools/ref/gen_iq_batch.py`): 256-thread WG / 8 waves, pair (IQ3_XXS),
  single-row (IQ2_S/IQ3_S/IQ4_XS/IQ4_NL) and small-in_dim paths; grid
  **z = expert**; push `w0..w7` byte offsets into the bound W buffer,
  `in_dim/out_dim/ty/tab`, `x_base/x_stride` (vec4 units), `o_base/o_stride`
  (float units), `n_exp` = 17 u32 (68 B); 3 bindings.
- `shaders/gemv_iq_extra_batch.comp` (from `gemv_iq_extra.comp`): IQ2_XXS /
  IQ2_XS / IQ1_M; same grid z; 16 u32 (64 B) push; 4 bindings (+extra table).
- Per-row math, lane mapping, accumulation order and table/reduction paths are
  unchanged -> bit-identical to the 1-expert kernels.
- `FwdKernels.gemv_iq_batch` / `gemv_iq_extra_batch`; `dispatch_gemv_iq_batch`
  / `dispatch_gemv_extra_batch` in `lib.rs` (same per-expert gx/gy rules as
  single-expert dispatch, z = n_exp); `iq_ty_code` is `pub(crate)`.

### Qwen4 integration (`qwen4_gpu.rs`)
- Four prebuilt batch sets at open: gate/iq and gate/extra (W=cache,
  X=`mhc_mix_dev`, O=`o_buf` at 0, +extra_tab), down/iq and down/extra
  (W=cache, X=`x_buf`, O=`o_buf` at 0, +extra_tab).
- `moe()`:
  - 8 routed gate/up -> **1** batch dispatch: in=hidden, out=2*ff, x shared
    (`x_base=0,x_stride=0`), `o_base=0,o_stride=O_SLOT`; per-expert W offsets
    `cache_base[l] + slot[k]*stride`.
  - 8 routed down -> **1** batch dispatch: in=ff, out=hidden,
    `x_base=0,x_stride=X_SLOT/4` (vec4), `o_base=0,o_stride=O_SLOT`;
    W offsets `+ e.ag + e.au`.
  - Shared Q8_0 gate/up (2) and down (1) unchanged; per-expert fallback for >8
    experts or non-IQ types.
  - `INF_QWEN4_NO_MOE_BATCH=1` restores the old per-expert path.
  - `INF_QWEN4_GPU_TRACE` now prints `gate_disp/down_disp/miss`; `calls`
    counter = g_disp + d_disp + 5.
- `muse_gemv_bench` cases added for Qwen4 shapes (gate/up 1024x2048
  IQ2_S/IQ3_S/IQ3_XXS; down 2048x512; Q8_0 512x2048 / 2048x512).

## 2. Results

- Correctness: Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]`, logits
  17.591295 / 16.203796 / 16.121712 **exact**; 24-gen ids identical batch vs
  no-batch: `[11751,13,561,6511,314,9338,369,11751,13,561,6511,314,9338,369,
  11751,13,271,760,6511,314,9338,369,11751,13]`.
- 48-gen A/B (same window): batch **42.2 / 42.0 ms/step**, no-batch 42.4 /
  42.6 -> **~0.4 ms/token (~1%)**. 24-gen: 43.1 vs 43.4 ms. 8-gen: 45.5 ms.
- Why only 1%: expert DMA is the MoE limiter. Slot sweep 16-gen
  (`INF_QWEN4_CACHE_SLOTS`): 90 slots = 44.9 ms, 24 = 52.4, 8 = 71.0, 1 = 93.6.
  ~49 ms for ~316 MB extra misses -> **~6.5 GB/s PCIe**, matching m0's 6.95
  GB/s host-arena copy. Trace steady misses ~1.25/layer -> ~50 MB/token ->
  **~7.6 ms/token DMA** at 90 slots. Trace prompt totals 320/202/271/153/141;
  steady generated tokens 82/127/68/50/44/54/43 misses across 40 layers.
  MoE is ~22 ms/token: ~7.6 DMA + ~14 small-kernel GPU work + per-layer
  barriers/submit. Launches are only ~1-2 us each, so 19 -> 7 launches saved
  just ~0.4 ms.
- Expert-shape bench (N=200; each point includes ~54 us submit_wait):
  gate/up 1024x2048 IQ2_S/IQ3_S/IQ3_XXS 0.070/0.071/0.067 ms; down 2048x512
  0.058-0.059 ms; Q8_0 512x2048 0.065 ms / 17.0 GB/s; Q8_0 2048x512 0.058 ms
  / 19.1 GB/s.
- Tests: `cargo test --release --workspace` green: engine **45 passed + 10
  ignored**, gguf 7, model 1, serve 6, tokenizer 2. Muse unchanged (only
  bench cases added; earlier r98b_verify results stand).

## 3. Next MoE levers (ordered by expected value)

1. **Split expert cache into two <4 GiB buffers** to break the u32
   `MatRef.off` cap: 90 slots -> ~120-125 on 8 GiB (usage now ~5.7 of 7.21 GiB
   budget). Steady 1.25 misses/layer -> ~0.7-0.8; save ~2-3 ms/token. Needs
   per-layer cache-buffer selection in `moe()` (two sets per batch family,
   fallback sets too) or a binding-offset scheme.
2. **Fused gate+up+SwiGLU**: per expert compute gate row r and up row r
   together, nonlinearity + write directly to X slot; removes O roundtrip,
   silu launch/barrier and halves gate/up rows (pair-style 2-row kernel; x
   loaded once). Est. 1-2 ms.
3. **Overlap down-expert DMA with gate/up compute** on the transfer queue:
   `submit_async`/`wait_fence` already exist (`m0` shows 98% compute/transfer
   overlap); split the MoE submit (gate/up+silu on compute while down copies
   run on transfer; then down+reduce). Est. 1-2 ms (extra submit cost ~50 us).
4. **GDN fusions** (13 ms/token): fold decayed-state write (pass1 no state
   store; pass2 recompute `state*decay`, bit-identical), fuse gnorm into
   delta (same WG/head; gnorm needs z from `gdn_qkvz` -> extra binding;
   qwen35 has its own gate variant so check q35 path), fuse mhc/router stages.
5. **Opt-in DLD top-6** (aidevgen): ~25% less MoE DMA+compute (~4-5 ms), lossy
   output, needs quality evaluation and a non-default knob.
6. **Shared-expert Q8_0 batching / small-kernel tuning**: shared gate/up are 2
   Q8_0 launches at 17 GB/s; batch/fuse them (and shared down 19 GB/s).

## 4. Swap / hardware note

RX 6600 XT (256 GB/s, 2x GPU read) does not change expert DMA (PCIe host
arena ~6.5 GB/s) or CPU/kernel launch; it speeds GDN/dense/Muse kernels. Qwen4
MoE stays dominated by DMA/cache. The MoE batch kernels are generic Vulkan and
will run unchanged.
