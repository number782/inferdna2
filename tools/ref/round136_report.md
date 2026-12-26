# Round 136 — Qwen35-4B int8 GEMV/GEMM + femto 18 t/s (root report)

Date: 2026-12-26. Base `eabe7bc`. Models: `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf`,
`S:\qwen4\femto-mini-1.0_26B.gguf`. RX 6600M 8 GiB; one GPU process at a time
(`gpu_lock.py`); final root verification quiet window ~13:12–13:15
(`r136_final_v2.py/log`, `r136_final_fallback.py/log`, `r136_final_bench.py`).
Root merged the agent worktrees on main (no agent commits).

## Outcome

| Ask | Result |
|---|---|
| femto ≥15 t/s on GPU | **MET at ctx64/128:** Hello16 **829.5–831.6 ms** = 18.0–18.1 CLI / 19.3–19.4 total t/s (55.3–55.4 ms/step); prompt1 8-gen **387.3–388.2 ms** = 18.0–18.1 / 20.7; 64-gen **3528.0–3528.2 ms** = 17.9 / 18.1–18.2 (56.0 ms/step); all ids exact. Full preload of all 3072 slices (~1.18 s at open). Default ctx4096 auto fallback: 9.3–10.1 / 12.8–13.1 t/s (f32 K/V leaves no room for the 5103 MiB pool). |
| Qwen35-4B faster than llama | **PARTIAL.** Decode 24.5→**18.2–18.5 ms/step (54.0–55.2 t/s, −25 %)**; llama b13413 Vulkan same window 54.2–54.7 / 55.7–56.1 / 56.9 / 57.1 t/s (tg8/16/64/128): **we beat/tie tg8, trail by 0.25–1.0 ms on tg16/64/128**. Prompt: pp16 **50.5 ms beats llama 81.8**; pp5 43.3 vs 27.5, pp64 276 vs 110, pp512 1763 vs 600 ms still behind (all 2.2–2.7× faster than r134). |
| Exactness | Default: P1 8-gen `[11751,13,198,32,13,2912,198,33]` and P2 16-gen exact. P1 16/64/128 flip at the known near-tie token 11 because int8 prefill logits drift (base `…198,15666,25…` → `…271,248068…`); `INF_Q35_GEMM_FAST=0` (f32 prefill) gives **exact P1 64/128 at 18.3 ms/step** (prefill slow 4.8 s). P2 64 flips at token 37 (int8 GEMV); `INF_Q35_INT8=0` exact baseline 23.4 ms/step. Full off = exact. |
| Tests | workspace **203 passed / 26 ignored / 0 failed** (`r136_final2_workspace.log`); 7/7 ignored femto GPU tests serialized (45.49 s, `r136_final2_femto_ignored.log`); engine 63/25i; q35i worktree engine tests 63/0/25i. |

## Qwen35 dense 4B — final same-window numbers

Ours = main `target/release/inferdna2.exe`; base = `r136_q35/r136_q35_base.exe`
(eabe7bc); llama = `tools/llama.cpp/b13413/llama-bench.exe -ngl 99 -t 16`
(`r136_final_v2` + `r136_qwen35_int8` `fin2_llama.md`: tg8 54.22,
tg16 56.08, tg64 56.94, tg128 57.10 t/s; prompt 27.5/81.8/109.8/600 ms;
root 12:20 run: 54.72/55.72/56.87/57.02 t/s). Greedy, ctx4096, raw.

| test | r134 base | r136 main | llama b13413 Vulkan | verdict |
|---|---:|---:|---:|---|
| tg8 | 24.4 ms (41.0 t/s) | **18.2–18.3 ms (54.7–55.0 t/s)** | 18.28–18.44 ms (54.2–54.7 t/s) | **ours beats/ties** |
| tg16 | 24.5–24.6 (40.7–40.8) | **18.1–18.2 (55.0–55.2)** | 17.83–17.95 (55.7–56.1) | llama +0.25–0.4 ms |
| tg64 | 24.6 (40.6–40.7) | **18.3 (54.7)** | 17.56–17.58 (56.9) | llama +0.74 ms |
| tg128 | 24.7–24.8 (40.3–40.4) | **18.5 (54.0–54.1)** | 17.51–17.54 (57.0–57.1) | llama +1.0 ms |
| pp5 | 115.3–115.7 | **43.3–43.6** (2.66×) | 27.5 | llama 1.58× faster |
| pp16 | 129.9 | **50.4–50.6** (2.57×) | 81.8 | **ours 1.62× faster** |
| pp64 | 594.8–595.2 | **275.6–279.8** (2.15×) | 109.8 | llama 2.52× faster |
| pp512 | 4802 | **1751.8–1763.1** (2.74×; 290 t/s) | 600.0 | llama 2.92× faster |

Fallbacks: `INF_Q35_INT8=0` → tg64 23.4 ms (42.8 t/s), exact baseline;
`INF_Q35_ADDNORM=0` → old add+norm, bitwise identical, +0.15–0.2 ms;
`INF_Q35_GEMM_FAST=0` + int8 GEMV → P1 64 exact at 18.3 ms/step;
`INF_Q35_INT8_MASK` per-type ablation: all four types help (all 19.0 <
no-Q8 19.8 < no-Q4 20.2 < Q5-only 20.5 < f32 24.7 in the pre-per-16 run).

**Landed code:**
- Decode: `shaders/gemv_i8_{q5k,q4k,q6k,q8_0}.comp` (int8 dot, 16 rows/128-thread
  WG, per-16 x quant in LDS + exact f32 sums, packed weights decoded on the
  fly, `dotPacked4x8AccSatEXT`); `shaders/q35_rmsnorm_add.comp` (fused
  `x += residual` + RMSNorm, 4 bindings); `q35_delta.comp` pass-1 store removal;
  `INF_Q35_INT8`/`INF_Q35_ADDNORM` default ON, `=0` fallbacks;
  `INF_Q35_INT8_MASK`; FP32 `gemv_q5k_r4`/`gemv_q6k_r2` fallback;
  `INF_Q35_PROF` timestamps + `INF_Q35_ABLATE` stage skips + `INF_Q35_GEMV_R4`
  (env-gated).
- Prefill: `shaders/gemm_i8_{q5k,q6k,q4k,q8_0}.comp` (q8 per-32 X + exact f32
  sums, packed int8 weights, 16 tok ×128 rows/WG); `dispatch_gemm` int8 branch;
  `BATCH_MAX` 16→64; `INF_Q35_GEMM_FAST` default ON (`0` old), `INF_Q35_GEMM_ONLY`.
- q35-fast FP32-only intermediate: decode 23.3 ms (42.9–43.0 t/s), prompt
  unchanged; its Q5 r4/Q6 r2/delta/profiling work is retained (r4/r2 as
  fallback, delta + pmark/ablation active).

**Bugs found/fixed en route:** Q5_K/Q4_K high-group min nibble masked away
(`(c0>>4)` after `&0x0F`); LDS sum-array offset `slices*10` overflowed at
in_dim 9216; Q8_0 kernel used 256-value block count instead of 32; per-32 →
per-16 x quant moved P1-128 flip token from 10 to exact and P2-64 from 26→37.
Logit drift (q35g, f32 vs int8 prefill): top-1 +0.02…+0.09, rms 0.06,
max|Δ| 0.40 on low logits; top-5/argmax identical on P1/P2.

**Remaining gap to llama (decode):** 0.25–1.0 ms on tg16/64/128, non-GEMV
bound: delta ~0.6 ms, adds/barriers ~0.4–0.5 (addnorm already removed two adds),
host+submit ~0.8, head/read ~0.3–0.5. Next: fuse residual add into int8 GEMV
epilogue (requires 4th binding/new sets), fuse silu-mul into FFN gate/up or
down, reduce barriers/submits, GPU greedy argmax. Prompt: int8 GEMM is
issue/LDS bound (~1.1 TMAC/s ≈3.6 % dot peak); pre-quantize X once/GEMM
(global q8 + scales/sums), coalesced flat-16B LDS weight staging, xq reuse
across 2 rows, larger N tile; also consider exactness-preserving higher
precision for short prompts if long-P1 exactness matters.

## femto — final same-window numbers

Main = femto-fast patch; base = `r136_femto/r136_femto_base.exe`.
Warm page cache; quiet window `r136_final_bench.log`.

| case | base | r136 main | notes |
|---|---:|---:|---|
| Hello16 ctx64 | 1766–1782 ms (8.4–8.5 CLI; 9.0–9.1 total) | **829.5–831.6 ms** (55.3–55.4 ms/step; **18.0–18.1 CLI / 19.3–19.4 total**) | prompt 55.3 ms; preload 1181 ms; exact ids |
| prompt1 8-gen ctx64 | 733–755 ms | **387.3–388.2 ms** (18.0–18.1 / 20.7) | prompt 274 ms; preload 1174 ms; exact |
| 64-gen ctx128 | 5647–5687 ms (89.6–90.3 ms/step; 11.2) | **3528.0–3528.2 ms** (56.0 ms/step; **17.9 / 18.1–18.2**) | prompt 275 ms; preload 1176 ms; exact 64 ids |
| ctx4096 Hello16 (auto fallback) | — | 1604.7 ms (107.0 ms/step; 9.3 / 10.0) | 3072 pool/no preload (free 5013 < 5103 + headroom) |
| ctx4096 64-gen (auto fallback) | — | 4916.3 ms (78.0 ms/step; 12.8 / 13.0) | `PRELOAD=loop`: 1202 ms (13.3) / 4136 ms (15.5) |

Walls (agent report): Hello16 3.12→3.32 s, prompt1 2.75→2.98 s, 64-gen
7.84→6.13 s; preload 1.17–1.28 s at open; load+open ~1.1–1.2 s.
Implementation: fused 8-expert MoE (`femto_ptq_gemv8/situ8/sum8`, 5
dispatches/visit vs 40+40 barriers, bit-identical trit decode/sum order);
two-buffer resident pool split 2048 (`maxStorageBufferRange=2^32−1`; >4 GiB
corrupts ids); full preload all 3072 slices (5103 MiB) when ctx≤128 and
free≥6144 MiB; pread upload; host-visible logits + persistent `read_f32`
staging (fixes 800232 `type=3` host alloc; read 1.0→0.1 ms);
`INF_FEMTO_GPU_PRELOAD=full|loop|0`, `INF_FEMTO_GPU_EXPERT_MB`, auto
guard/fallback, CPU opt-out untouched. Partial ctx4096 preload tried/reverted
(pool 4500 alloc-fail; 4096 pool + 724 prelude slices gave 1057/4226 ms).
Retained future levers: Q3_K GEMV ~44 GB/s, phase-1 small dispatches +
ctrl MLP ~7 ms/tok, single-submit loop region 3–4 ms/tok; f16 K/V would free
~750 MiB at ctx4096 and could bring full preload there.

## Artifacts / state

- Root: `r136_final_v2.py/log`, `r136_final_bench.py/log`,
  `r136_final_fallback.py/log`, `r136_final2_workspace.log`,
  `r136_final2_femto_ignored.log`.
- Qwen35 fast: `r136_q35/` patch + report + logs; gemm: `r136_q35g/`
  patch/report/logs; int8: `r136_q35i/` patch (`r136_qwen35_int8.patch`,
  vs eabe7bc; main merge is the authoritative version), report,
  `cand_final.exe`; merge resolution notes in `r136_merge/`.
- femto: `r136_femto/` patch/report/logs.
- Main worktree contains landed code + docs; worktrees left uncommitted;
  no lock/processes. Round 135 measurement-only: `r135_qwen35_dense_llama.md`.
