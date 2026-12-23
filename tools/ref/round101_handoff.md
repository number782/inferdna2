# Round 101 handoff — Q4_K 256-WG, Q5_K row-batching negative, Qwen4 GDN coalesced state + adaptive expert cache

Follow-up to round 100 (`round100_handoff.md`, commit `31bb9ef`). "Keep going"
round: more research-queue items plus Qwen4 profiling-driven work.

## 1. What landed

### Q4_K 256-thread WG (applied, bit-identical)
- `shaders/gemv_q4_k_r4.comp`: 256-thread WG = 8 wave32 subgroups x 4 rows =
  32 rows/WG (was one wave32 per 4 rows); `dispatch_gemv` grid
  `ceil(out_dim/32)`, 2D if >2048. Per-row math/lane mapping unchanged.
- Bench N=200 same window: Q4_K ffn gate/up 19968x6656 **0.678 -> 0.619
  ms/gemv**, **110.3 -> 121.1 GB/s** (+9.8%, near 125.8 GB/s copy ceiling);
  Q4_K wk 256x6656 0.127 -> 0.094 ms.
- Muse itself only uses Q4_K for wk/wv (tiny), so end-to-end gain is noise:
  `r98b_verify all`: short16 **221.3 ms/step** (CPU 410.3 -> **1.85x**),
  24-gen **221.0**, p2 **226.9**, lookup 14/14 2934.3 ms, DFlash k14 14/14
  2034.5 ms; all ids exact. Qwen4 re-verified exact.

### Q5_K 2/4-row (negative, reverted)
`llm.asm` reaches 204 GB/s on a desktop 6600 with 4 rows/wave + factored
terminal. On this 6600M (126 GB/s copy ceiling), just sharing x across rows
regresses:
- 4 rows/wave + 256-WG: ffn 0.887 -> 1.280 ms (71.4 GB/s), head 8.45 -> 12.58 ms
- 4 rows/wave local-32: 1.315 ms (69.5), head 14.60 ms (63.3)
- 2 rows/wave + 256-WG: 1.003 ms (91.1), head 9.02 ms (102.5)
- 1 row/wave (kept): 0.883-0.891 ms (102.5-103.5), head 8.35-8.44 ms
  (109.5-111.1).
VGPR/spill pressure from per-row d/dmin/scale/qh/qs state; 1-row x re-read is
L1-hidden here. Retry only with factored terminal + repacked layout, or after
the RX 6600 XT swap. `gemv_q5k.comp` is back to the original 1-row kernel.

### Bench additions (`muse_gemv_bench`, N=150)
| shape | ms/gemv | GB/s |
|---|---|---|
| Q8_0 12288x2048 | 0.202 | **132.5** (copy ceiling) |
| Q8_0 4096x2048 | 0.117 | 76.1 |
| BF16 2048x2048 | 0.272 | 30.9 |
| Q6_K 2048x4096 | 0.106 | 64.7 |
| Q6_K 2048x2048 | 0.114 | 30.2 |
| IQ4_XS 12288x2048 | 0.194 | 68.9 |
| IQ4_XS 2048x4096 | 0.116 | 38.5 |

Q8_0 large-in_dim is fine; Q6_K/IQ4_XS/BF16 small matrices are latency/loop
bound (candidate x-sharing rows, relevant to Qwen4 GDN/dense projections).

### Qwen4 GDN state transpose (applied, bit-identical; big win)
Profiling (`INF_QWEN4_PROF=1`) after round 100: decode 45-90 ms (prof), GDN
~25 ms, MoE ~20-33 ms, QSA proj ~2.8, head ~2.2, ffn_mix ~2.0.
- `q35_delta.comp` had thread j (state row) loop i with `state[j*hd+i]`:
  512 B stride across lanes at each i (uncoalesced). Changed state layout to
  `[layer][hv][i][j]`; thread j still loops i in the same order / same
  expression -> bit-identical outputs.
- `q35_delta_ck.comp`: same transposed state reads/writes; checkpoint layout
  stays `[hv][i/4][j][4]`.
- `q35_delta_restore.comp`: writes transposed state (reads checkpoint as before).
- `qwen4exp.rs` `gdn_gpu_pipeline_matches_cpu_reference`: compares logical
  `cpu[hv][j][i] == gpu[hv][i][j]`; passes.
- Results: GDN **25.0 -> ~13.0 ms**; Qwen4 decode **57.1 -> 45.6 ms** (8 gen;
  prompt **225 -> 169 ms**); 48-gen **42.5 ms/step**; ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
  16.121712 **exact**.
- Note: no Qwen35 model is present locally, so the Qwen35 verify path
  (`q35_delta_ck`/`q35_delta_restore`) is updated consistently but not
  live-run; Qwen4 exercises `q35_delta` (uncoalesced->coalesced) and the
  qwen4exp GPU-vs-CPU test exercises the state layout.

### Adaptive Qwen4 expert cache (applied; neutral on 8 GB)
- Cache slots now sized from `VK_EXT_memory_budget` at open: `free = budget -
  usage`, `avail = free - 512 MiB` reserve; max slots bounded by
  `CACHE_SLOTS_MAX=256` and by **4 GiB cache-data cap**: `MatRef.off` and
  kernel `w_byte_off` are u32, so >4 GiB cache offset wraps (the first auto
  attempt picked 109 slots = 4.8 GiB and produced NaN; a full-buffer staging
  upload of 4.8 GiB also failed).
- 8 GiB auto pick: **90 slots** (cache 4060 MiB; total VRAM ~5.7 GiB of 7.21
  budget); `INF_QWEN4_CACHE_SLOTS` overrides (clamped to u32-safe, warns);
  only the IQ table tail is uploaded (`upload_bytes_at`), alloc failure halves
  slots; ready 7.5 s (was 8.8 s with full 2.9 GiB zero upload).
- 90 vs 64 slots over 48 gen: **42.5 vs 42.6 ms** -> expert DMA is NOT the MoE
  bottleneck. MoE (~20 ms/token) is launch overhead of ~570 small GEMV
  launches (30 layers x 19: 8 gate+up fused, 8 down, 3 shared) at ~35 us each.
  Keep the adaptive cache (uses free VRAM, faster/more scalable on bigger
  cards, no regression), but the next win is **batched expert GEMV**.

## 2. Verification (round 101)

- `cargo test --release --workspace`: engine **45 passed + 10 ignored**, gguf 7,
  model 1, serve 6, tokenizer 2.
- `r98b_verify.py all` after Q4_K: short16 221.3 (CPU 410.3), 24-gen 221.0,
  p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms; ids exact.
- Qwen4: ids/logits exact (above), prompt 169.7 ms, 8-gen 45.9 ms/step,
  48-gen 42.5 ms/step.
- Bench: see table; `INF_MUSE_GPU_BENCH_SOA=1` still valid; Q4_K generic/r4
  bench measured in `muse_gemv_bench`.

## 3. Next levers

1. **Batched expert GEMV for Qwen4 MoE** (biggest current-card win): 19 -> ~5
   launches/layer by adding batch support (grid z = expert, per-expert weight
   offsets in push constants or a small device buffer; shared x for gate/up,
   per-expert X slot for down) to `gemv_iq` (IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS) and
   `gemv_iq_extra` (IQ2_XXS/IQ2_XS/IQ1_M; Qwen4 experts use these plus
   IQ2_S/IQ3_S/IQ3_XXS). Expected MoE ~20 -> ~5-8 ms; Qwen4 42.5 -> ~28-32 ms.
   Also consider fusing the shared-expert pair.
2. **Qwen4 remaining**: QSA host ~0.5 ms, qsa_proj ~2.8 ms (GPU GEMV; Q4_K
   helps), GDN ~13 ms now (projections + state; can fuse delta passes: pass1
   only read state (no decayed write), pass2 writes once -> 3x vs 4x state
   traffic; or split-head rows for more WGs), dense Q6_K/IQ4_XS kernels.
3. **Q5_K head**: 8.4 ms @110 GB/s (copy ceiling 126); 4-row only with
   factored terminal + repack or on XT.
4. **Muse still queued**: split-head `muse_attn` (long ctx), GPU batched
   prefill/DFlash verify/MTP (CPU prefill 15.8-18 tok/s), fused
   gate+up+SwiGLU, CPU spin-barrier pool, Qwen4 DLD/FR-Spec/MTP.
5. **RX 6600 XT swap**: rerun `INF_MUSE_GPU_BENCH_SOA=1`, extended bench,
   `r98b_verify all`, `r98b_long.py`, ring test; re-test Q5_K/Q4_K row
   layouts and 4-row IQ3 where the 126 GB/s ceiling moves ~2x.
