# Round 136 handoff — Qwen35 int8 GEMV/GEMM + femto 18 t/s

Date: 2026-12-26. Base `eabe7bc`. Full report: [round136_report.md](round136_report.md).
Main worktree has the merged, tested code + docs (root commit).

## Landed

### Qwen35 dense (tasks 37/39/40 + root merge)
- **Decode 24.5→18.2–18.5 ms/step** (54.0–55.2 t/s, −25 %):
  - `shaders/gemv_i8_{q5k,q4k,q6k,q8_0}.comp`: int8-dot GEMV, 16 rows per
    128-thread WG, per-16 x quant in swizzled LDS + exact f32 sums, packed
    weights decoded on the fly, `dotPacked4x8AccSatEXT`.
  - `shaders/q35_rmsnorm_add.comp`: fused residual add + RMSNorm (bitwise
    identical; removes 2 add kernels + 2 barriers/layer; `INF_Q35_ADDNORM=0`).
  - `q35_delta.comp` pass-1 store removal (bitwise identical; from fast).
  - Fallbacks: `INF_Q35_INT8=0` → f32 `gemv_q5k_r4`/`gemv_q6k_r2`/delta path
    23.4 ms; `INF_Q35_INT8_MASK` ablation; `INF_Q35_PROF`/`INF_Q35_ABLATE`/
    `INF_Q35_GEMV_R4` env-gated.
- **Prefill:** `gemm_i8_{q5k,q6k,q4k,q8_0}.comp` (q8 per-32 X + exact f32 sums,
  packed int8 weights, 16 tok ×128 rows/WG), `BATCH_MAX` 16→64.
  `INF_Q35_GEMM_FAST` default ON (`0` old f32), `INF_Q35_GEMM_ONLY` debug.
  pp5 115→43.3 ms; pp16 130→50.5 ms (**beats llama 81.8**); pp64 595→276 ms;
  pp512 4832→1763 ms (290 t/s).
- **Same-window llama b13413 Vulkan:** tg8 54.2–54.7 / tg16 55.7–56.1 /
  tg64 56.9 / tg128 57.1 t/s; pp 27.5/81.8/109.8/600 ms.
  → **tg8 ours beats/tie; tg16/64/128 trail 0.25–1.0 ms; pp16 beats; pp5/
  pp64/pp512 still trail 1.6×/2.5×/2.9×.**
- **Exactness:** default P1 8-gen and P2 16-gen exact. P1 16/64/128 flip at
  near-tie token 11 from int8 prefill; `INF_Q35_GEMM_FAST=0` gives exact P1
  64/128 at 18.3 ms/step. P2 64 flips at token 37 (int8 GEMV). `INF_Q35_INT8=0`
  exact baseline 23.4 ms. Full-off exact.
- Patches (vs eabe7bc): `r136_q35/r136_qwen35_fast.patch`,
  `r136_q35g/r136_qwen35_gemm.patch`, `r136_q35i/r136_qwen35_int8.patch`
  (main merge is authoritative; `r136_merge/` has resolution inputs).
  Reports: `r136_qwen35_report.md`, `r136_qwen35_gemm_report.md`,
  `r136_qwen35_int8_report.md`.

### femto (task-38, `femto-fast`) — ≥15 t/s MET at ctx64/128
- Patch `r136_femto/r136_femto_fast.patch` (4 files: `femto_gpu.rs`,
  `femto_ptq_gemv8.comp`, `femto_situ8.comp`, `femto_sum8.comp`).
- Fused 8-expert MoE (5 dispatches/visit vs 40+40 barriers, bit-identical),
  two-buffer resident pool split 2048 (`maxStorageBufferRange=2^32−1`),
  full preload all 3072 slices at open (5103 MiB; ctx≤128, free≥6144 MiB,
  ~1.2 s), pread upload, host-visible logits + persistent readback staging.
- Final quiet: Hello16 **829.5–831.6 ms** (18.0–18.1 CLI / 19.3–19.4 total
  t/s; 55.3 ms/step), prompt1 8-gen **387.3–388.2 ms** (18.0–18.1 / 20.7),
  64-gen **3528.0–3528.2 ms** (17.9 / 18.1–18.2); prompt 55/274/275 ms;
  preload 1174–1181 ms; all ids exact. Walls: Hello16 3.12→3.32 s, 64-gen
  7.84→6.13 s. ctx4096 auto fallback 1605 ms (9.3) / 4916 ms (12.8);
  `PRELOAD=loop` 13.3/15.5. `INF_FEMTO_GPU_PRELOAD`, `EXPERT_MB`, CPU opt-out.
- Report `r136_femto_report.md`.

## Next steps (ranked)
1. **Qwen35 decode (now within 0.25–1.0 ms of llama):** fuse residual add into
   int8 GEMV epilogue (4th binding/new sets), fuse silu-mul into gate/up or
   down, cut barriers/submits/host (~0.8 ms), GPU greedy argmax. Target <17.5 ms.
2. **Qwen35 prefill:** pre-quantize X once per GEMM (global q8 + scales/sums),
   coalesced flat-16B LDS weight staging, xq reuse across 2 rows, larger tile;
   target pp512 <600 ms. Consider precision bump for short prompts if P1 long
   exactness is required.
3. **femto ctx4096:** f16 K/V frees ~750 MiB → full 5103 MiB preload fits at
   ctx4096 (verify ids); overlap preload with prompt/open to cut ~1.2 s startup.
4. femto retained: Q3_K GEMV ~44 GB/s, phase-1 small dispatches + ctrl MLP
   ~7 ms/tok, single-submit loop region 3–4 ms/tok.

## State
- Main build green; workspace **203 passed / 26 ignored / 0 failed**; 7/7
  ignored femto GPU tests serialized (45.49 s). Worktrees `r136_q35_wt`,
  `r136_q35g_wt`, `r136_femto_wt`, `r136_q35i_wt` left uncommitted for
  reference; no lock/processes.
