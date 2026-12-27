# Round 138 handoff — final state after commit

Date: 2026-12-27. `main`: `74f8f44` + the round-138 follow-up commit (pp5/small-m, bitwise delta/abgemm, DELIVERABLES).
Final binary: `target/release/inferdna2.exe` built 17:30 from the committed tree.
Full report: `tools/ref/round138_report.md`; deliverables: `tools/ref/DELIVERABLES.md`; final logs: `tools/ref/scan_work/r138_final3.log`, `r138_final3_llama.log`, `r138_dec_final.log`, `r138_final_tests3.log`.

## Qwen3.5-4B result (DONE — all cases beat llama, default bitwise)

Prefill: pp5 **20.9–21.0 ms** vs llama 27.4 (1.31x); pp8 **27.5** vs 41.1 (1.49x); pp16 **43.7–44.8** vs 81.9 (1.87x); pp64 **90.8–91.6** vs 109.9 (1.21x); pp256 **285.1**; pp512 **552.7–555.1** vs 601.2 (1.087x). vs r137 base: pp5 43.5, pp8 42.8, pp16 50.5, pp64 126.0, pp512 1363.4 ms.
Decode: tg8 **17.6 ms/56.8 t/s** vs llama 18.58/53.81; tg16 **17.4/57.5** vs 18.03/55.46; tg64 **17.5/57.1** vs 17.72/56.44; tg128 **17.4/57.5** vs 17.62/56.74. All tg ids == r137 base.
Exactness: **default is bitwise identical to r137 base** — P1/P2/pp64/pp512 logits ndiff=0, max|Δ|=0; ids equal P1-8/P2-16/P1-64/P2-64/P1-128, p8/p16/p32/p64/p128/p256/p512, tg8/16/64/128. No drift remains; `INF_Q35_EXACT_PREFILL=1` redundant for exactness (kept as fallback), `AB_SHARED=1` is the only non-bitwise abgemm fallback (drift ~0.14 at pp512), `AB_OLD=1` is bitwise.
Tests: `cargo test --release --workspace` PASS 203/0/26 (log `r138_final_tests3.log`).

## Key paths / knobs
- Small-m GEMM (`dispatch_gemm` small branch in `crates/inferdna2-engine/src/lib.rs`): `INF_Q35_GEMM_SM_VARIANT=auto|v|t|r64|r32|r16|sm`; auto = v (token-split + uvec4 Q6_K/Q8_0) for m≤8, sm for 9–15; `INF_Q35_GEMM_SMALL=0` disables. New shaders `gemm_i8_sm_{t,r16,r32,r64}_{q5k,q6k,q4k,q8_0}.comp`, `gemm_i8_sm_v_{q6k,q8_0}.comp`; generator `tools/ref/scan_work/r138_pp5/gen_pp5.py`; report `r138_pp5/r138_pp5_report.md`.
- R2 int8 GEMM (m≥128): `INF_Q35_GEMM2R=0`, `INF_Q35_GEMM2R_MIN_M` (128); shaders `gemm_i8_r2_*`; generator `r138_g2r/gen_gemm_i8_r2.py`; `gemm_i8_sm_*` R1/guarded fallbacks.
- Alpha/beta: `qwen35.rs` builds `wab_t` (transposed f32 alpha/beta, ~16 MB) at load, Batch sets `set_alpha_abt/set_beta_abt`; `q35_abgemm_seq.comp` is 32-thread WG, 4x-K-unrolled transposed read; default `m<32` (`INF_Q35_AB_MIN_M`) uses bitwise `gemm_f32` (faster small m); `INF_Q35_AB_SHARED=1` old shared nonexact; `INF_Q35_AB_OLD=1` gemm_f32.
- Delta: `q35_delta_reg.comp` = bitwise V2 (precise dot, FMA state/od, shared `yk` staging); standalone evidence/timing `r138_delta_exact/`; `DELTA_FUSE=1` old fused opt-in; decode default uses reg delta + `q35_gnorm_tp`.
- Dual contracts: base `q35_attn/conv/delta/gnorm/qprep/kprep/vstore` remain serial-count for Qwen35MoE/Qwen4 GDN; Qwen35 uses `q35_*_tp`/`q35_delta_reg`; `q35_*_r136` bitwise fallbacks (`INF_Q35_OLDK`).
- Decode: `INF_Q35_GREEDY_FAST=0`, `INF_Q35_CMD_CACHE=0`, `INF_Q35_DECODE_FUSE=0`, `INF_Q35_DELTA_FUSE=1`; attention score cache in `q35_attn_tp` / `q35_attn_dyn`.
- Build: `$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'; cargo build --release -j 4` (~70–90 s incremental; 18 small-m shaders compile in ~60 s). Bench: `python tools\ref\scan_work\gpu_lock.py 480 -- python tools\ref\scan_work\r138_final3.py`; decode `r138_dec_final.py`; pp5 `r138_pp5/bench_pp5.py` etc.

## NEXT: Dory in inf (deliverable, multi-round; task-49)
**Update (goal round 2/16, phase 1 done):** CPU oracle + pixtral tokenizer + `dory2` config/tensor map + CPU f32 reference + CLI `run` are landed and validated; see `tools/ref/round139_report.md` and the phase-2 (Vulkan) plan in `tools/ref/round139_handoff.md`. The notes below are the original scoping; `per_loop` (not last_loop) is the GGUF default, 23 GDP / 23 MLP / 6 GQA, and the oracle is fork commit `c7a200958` with niruai Q4_K_M.
- Scoped by `dory-scout`: handoff `stock-dory-basalt-ada-handoff-eOnoes.md` is Basalt/CUDA/Ada only — use as math/behavior spec, not build steps.
- Target model: `niruai/Dory2.0-4B-Q4_K_M.gguf` (only Q4_K/Q6_K/F32 → all supported); maternal Q4_K_M has IQ4_XS/IQ3_XXS not in dense path. Fits 8 GB (weights 2.76 GB; KV 1.92 GB @32K L=4; GDP state ~52 MB).
- Order: (1) WSL Debian oracle: build `shan18/llama.cpp` `nemotron-academia` @ `c7a200958` CPU-only; capture greedy ids/logits L=1/2/4, prompt+gen, chat template. (2) `inferdna2-tokenizer`: add `pixtral` pretok + ignore_merges + Dory chat template; `dory2` `ModelConfig`; make `gguf`/`tok` work on real GGUF + tests. (3) CPU f32 reference: 14 input + 24 recurrent×L + 14 output; GDP (conv4+silu, 3-step Householder, grouped RMSNorm 8×384, NoPE), NoPE GQA 24/8×128 at layers 5,12,19,26,33,42, relu2 MLP 3072→12288→3072, loop FiLM + rank-256 adapter + gate_residual_add, entry/exit seams + state carry; validate vs oracle L=1 then L=2/4. (4) Vulkan engine reusing dense GEMV/GEMM/RMSNorm/GQA; new GDP/relu2/NoPE/loop-conditioning shaders; per-loop KV pool + per-virtual-layer GDP state; exact greedy + prefill. (5) perf/serve. Detail in `tools/ref/DELIVERABLES.md` + task-49.

## Remaining minor notes
- Python `str.replace`/here-strings with `\"` inside PowerShell can silently mangle (use apply_patch / file scripts).
- `tools/ref/scan_work/` is gitignored; reports there are referenced by path, not committed. `tools/ref/pyroclast_research.md` and root `stock-dory-basalt-ada-handoff-eOnoes.md` are untracked user/prior files (left untracked).
