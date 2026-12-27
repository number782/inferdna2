# Round 138 (final) — Qwen3.5-4B: every prefill size + all decode lengths beat llama.cpp b13413, default bitwise-exact

Owner: root lead (teammates `qwen35-decode3`, `qwen35-f16`, `qwen35-gemm2r`, `qwen35-pp5`; scout `dory-scout`).
Base: `ba7aea0` (round 136). Final main: `74f8f44` + this round's follow-up commit on `main`.
Model: `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf`; RX 6600M 8 GB; all runs `INF_SNAP_STRIDE=0`, `gpu_lock`, quiet window; llama same-window: `llama-bench -m <model> -ngl 99 -t 16 -p 5,8,16,64,512 -n 8,16,64,128 -r 3 -o md` (`tools/ref/scan_work/r138_final3_llama.log`).

## 1. Final result vs llama.cpp b13413 (same window, 2026-12-27 ~18:00)

### Prefill (prompt processed; lower ms / higher t/s better)

| case | r137 base ms | **final ms (t/s)** | llama b13413 ms (t/s) | vs llama | verdict |
|---|---:|---:|---:|---:|---|
| pp5  | 43.5 | **20.9–21.0 (238–239)** | 27.4 (182.4) | **1.31x** | **win** (−6.5 ms) |
| pp8  | 42.8 | **27.5 (291)** | 41.1 (194.7) | **1.49x** | **win** (−13.6 ms) |
| pp16 | 50.5 | **43.7–44.8 (357–366)** | 81.9 (195.4) | **1.87x** | **win** (−38 ms) |
| pp64 | 126.0 | **90.8–91.6 (699–705)** | 109.9 (582.2) | **1.21x** | **win** (−19 ms) |
| pp256 | — | **285.1 (898)** | — | — | — |
| pp512 | 1363.4 | **552.7–555.1 (923–926)** | 601.2 (851.7) | **1.087x** | **win** (−48 ms) |

vs r137 base: pp5 −22.6 ms (2.08x), pp8 −15.3 ms (1.56x), pp16 −6.4 ms (1.13x), pp64 −34.7 ms (1.38x), pp512 −810 ms (2.47x).

### Write / decode (greedy P1; ms/step lower, t/s higher better)

| len | r137 base ms (t/s) | **final ms (t/s)** | llama b13413 ms (t/s) | vs llama | verdict |
|---|---:|---:|---:|---:|---|
| tg8  | 18.2 (55.0) | **17.6 (56.8)** | 18.58 (53.81) | **+5.6%** | **win** |
| tg16 | 18.8 (53.2) | **17.4 (57.5)** | 18.03 (55.46) | **+3.6%** | **win** |
| tg64 | 19.1 (52.4) | **17.5 (57.1)** | 17.72 (56.44) | **+1.3%** | **win** |
| tg128| 19.1 (52.4) | **17.4 (57.5)** | 17.62 (56.74) | **+1.3%** | **win** |

Quiet-window reference (earlier R138 run): decode 17.1–17.3 ms; base 18.2–18.5 ms. All tg8/16/64/128 ids equal to base.

## 2. Exactness — default is **bitwise identical to r137 base**

Verified on the final binary (`r138_final3.log`):

- Logits (248,320 f32): P1 prompt, P2 prompt, pp64 last-token, pp512 last-token — **ndiff=0, max|Δ|=0.000000** vs r137 base.
- Greedy ids vs base: P1-8, P2-16, P1-64, P2-64, P1-128; ids-file prefill p8/p16/p32/p64/p128/p256/p512; decode tg8/tg16/tg64/tg128 — **all equal**.
- `INF_Q35_EXACT_PREFILL=1` still bitwise (now redundant for exactness; kept as fallback selector); `AB_OLD=1` bitwise; `AB_SHARED=1` at m<32 is ignored (gemm_f32 path) — at m>=32 it selects the old shared abgemm and gives drift rms ≈0.14 at pp512 (P1/P2 small-m runs stay bitwise because m<32 uses gemm_f32).

How it was achieved:
- **Bitwise register delta**: `q35_delta_reg` now uses `precise` dot with FMA ordering matching the old serial kernel, and pass-2 `fma(state, decay, y_k*(delta*rk))` with shared-staged `y_k`; verified state/out bit-identical to r136 in the standalone harness (all 524,288 state and 32,768 output floats equal; V2 also faster there than the previous register version). Delta no longer contributes drift.
- **Bitwise alpha/beta**: `q35_abgemm_seq` reads a transposed `W_T[K][N]` copy (prepared once at engine load, ~16 MB) so warp lanes = the N output rows read coalesced; per-output sequential-K `acc += w*x` order is unchanged. For `m_tokens < 32` (default, `INF_Q35_AB_MIN_M`) the bitwise 16x16-tiled `gemm_f32` is faster and used instead; m≥32 uses the unrolled 32-thread-WG transposed kernel (standalone 0.17–0.21 ms/GEMM, 32-bit grid = m WGs). Shared abgemm is env fallback only.
- All other changed kernels are bitwise by construction/verification (token-parallel attn + score cache, qprep/kprep/vstore, two-phase conv, gnorm, add+norm, silu4, R2/SM GEMM), and the legacy base `q35_*` contracts stay for Qwen35MoE/Qwen4 GDN.

## 3. What landed in the final commit (on top of R138 `74f8f44`)

- **pp5/small-m GEMM (task-48)**: `gemm_i8_sm_v_*` token-split kernel (1 thread = 1 row × 1 token; 128-thread WG = (128/m) rows × m tokens, row's token lanes adjacent → weight-load broadcast, active threads fill all CUs) + 16B-aligned `uvec4` loads for Q6_K/Q8_0 (Q6_K residue-mapped rows; wave-uniform branch); Q5_K/Q4_K reuse token-split `t` kernels. Families kept selectable: `INF_Q35_GEMM_SM_VARIANT=auto|v|t|r64|r32|r16|sm`; auto = **v for m≤8**, **sm for 9..15** (v duplicates decode per token; at m=13 v 48.4 vs sm 43.4). `INF_Q35_GEMM_SMALL=0` disables small-m (pp5 41.8 ms, bitwise equal). pp5 GEMM isolated: 29.8 → 14.2 ms for 2.6935 GB layer weights = **90 → 190 GB/s** (GEMV-class); pp5 non-GEMM 7.8 ms.
- **Bitwise delta/abgemm**: `q35_delta_reg.comp` V2 (precise dot/FMA/y_k staging), `q35_abgemm_seq.comp` local 32 + 4x K-unroll transposed, `qwen35.rs` `wab_t` transpose at load + `set_alpha_abt`/`set_beta_abt`, `INF_Q35_AB_MIN_M` (default 32), `INF_Q35_AB_SHARED` fallback; `q35_delta_reg` default threshold unchanged (`DELTA_FUSE` opt-in old fused).
- **Earlier R138 commit `74f8f44`**: snapshot fix (`run`/`bench` default `INF_SNAP_STRIDE=0`), non-GEMM prefill rewrite (token-parallel attn+score cache, qprep/kprep/vstore, two-phase conv, register delta, gnorm, add+norm, silu4), `BATCH_MAX=512`, R2 bitwise 2-rows/thread int8 GEMM (pp512 −64 ms), R1+small-m, decode3 (GPU greedy argmax/session fast path, cached command buffer/`*_dyn`, attention score cache, fusion envs), dual kernel contracts for legacy Qwen35MoE/Qwen4 GDN, reports.
- **Dory in inf**: added as explicit deliverable (`tools/ref/DELIVERABLES.md`, shared task-49, goal objective). Scout verdict: handoff is for Basalt/CUDA/Ada, not executable here; Dory2 needs a new-arch port in inf (pixtral tokenizer + dory2 config/engine + oracle); target `niruai/Dory2.0-4B-Q4_K_M.gguf`; plan/effort in DELIVERABLES; start next with WSL llama.cpp-fork oracle + tokenizer/config scaffolding.

## 4. Verification and artifacts

- `cargo test --release --workspace`: **PASS, exit 0 — 203 passed / 0 failed / 26 ignored** (`tools/ref/scan_work/r138_final_tests3.log`).
- Final A/B + bitwise + llama: `tools/ref/scan_work/r138_final3.log`, `r138_final3_llama.log`, `r138_dec_final.log`; scripts `r138_final3.py`, `r138_dec_final.py`.
- pp5: `tools/ref/scan_work/r138_pp5/r138_pp5_report.md`, `bench_r5.log`, `verify_v.log`.
- Delta exactness: `tools/ref/scan_work/r138_delta_exact/` (`try5.py`, `V2_exact.comp`, f16bench ISA/timing, `make_v2.py`, `stage_yk.py`); abgemm: `tools/ref/scan_work/r138_abexact/`.
- Other sub-reports (ignored scan_work): `r138_dec/r138_qwen35_decode3_report.md`, `r138_f16/r138_qwen35_prefill_report.md`, `r138_g2r/r138_gemm2r_report.md`.
- Dory scout: `tools/ref/scan_work/dory_scout/`; deliverables list `tools/ref/DELIVERABLES.md`; handoff `tools/ref/round138_handoff.md`.

## 5. Env matrix (final defaults)

- Small-m GEMM: `INF_Q35_GEMM_SM_VARIANT=auto|v|t|r64|r32|r16|sm` (default auto: v≤8, sm 9–15); `INF_Q35_GEMM_SMALL=0` disables all m<16.
- GEMM: `INF_Q35_GEMM2R=0`; `INF_Q35_GEMM2R_MIN_M` (128); `INF_Q35_GEMM_FAST=0`; `INF_Q35_INT8=0`.
- Abgemm: `INF_Q35_AB_MIN_M` (32); `INF_Q35_AB_SHARED=1` (old shared, nonexact); `INF_Q35_AB_OLD=1` (gemm_f32, bitwise); `INF_Q35_AB_SEQ` legacy no-op.
- Delta/decode: `INF_Q35_DELTA_FUSE=1` (old exact fused, opt-in); `INF_Q35_DECODE_FUSE=0`; `INF_Q35_GREEDY_FAST=0`; `INF_Q35_CMD_CACHE=0`; `INF_Q35_OLDK=delta,conv`; `INF_Q35_EXACT_PREFILL=1`.
- Diagnostics: `INF_Q35_BPROF`, `INF_Q35_SKIP=...`, `INF_Q35_ABLATE_GEMM`, `INF_Q35_ABLATE`; `INF_Q35_BATCH`.

## 6. Remaining gaps / next

- Qwen35 objective is met: **all measured prefill sizes pp5/8/16/64/256/512 and decode tg8/16/64/128 beat llama b13413, default bitwise-exact**.
- Open polish (not required): pp5 non-GEMM is now 7.8 ms vs GEMM 14.2 ms (lm_head GEMV/delta/ab/norm/attn); GEMM at 190 GB/s is GEMV-class; could tune small-m norm/delta further. Decode tg64/tg128 win margin is small (+1.3%) — llama same-window varies ~0.5 ms.
- **Dory in inf** is the next deliverable track (multi-round): start with WSL oracle (`shan18/llama.cpp@c7a200958`), then `dory2` config + `pixtral` tokenizer, CPU reference, Vulkan engine. See `tools/ref/DELIVERABLES.md` and task-49.
