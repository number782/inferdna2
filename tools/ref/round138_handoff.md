# Round 138 handoff — Qwen3.5-4B prefill + decode (state after commit)

Date: 2026-12-27. Main: `main` at round-138 commit on top of `ba7aea0`.
Final binary: `target/release/inferdna2.exe` (built 15:45 from the committed source).
Full report: `tools/ref/round138_report.md`. Final logs: `tools/ref/scan_work/r138_final2.log`, `r138_llama_samewindow.log`, `r138_final_tests2.log`, `r138_exact_final_probe.log`.
Model: `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf`; llama: `tools/llama.cpp/b13413/llama-bench.exe`; RX 6600M 8 GB.

## Headline (same window, clean, INF_SNAP_STRIDE=0)
- Prefill: pp16 **44.9 ms** vs llama 81.9 (1.82x win); pp64 **91.9** vs 110.2 (1.20x win); pp512 **552.0** vs 599.2 (1.085x win); pp5 37.9 vs 27.5 (loss).
- Decode: tg8 **17.2 ms/58.3 t/s** vs llama 55.03; tg16 17.2/58.2 vs 55.65; tg64 17.1/58.4 vs 56.85; tg128 17.3/57.9 vs 57.01 — wins all four.
- vs r137 base: pp512 1363.4→552.0, pp64 126.0→91.9, pp16 50.7→44.9, pp5 43.5→37.9; decode 18.2–18.5→17.1–17.3 ms/step.
- Exactness: default P1-8/P2-16 exact; P1-64 first diff @48, P2-64 @16; logits drift rms 0.083/0.075. `INF_Q35_EXACT_PREFILL=1` alone → logits bitwise vs base and P1-8/P2-16/P1-64/P2-64/P1-128 ids == base (pp64 119.9, pp512 766.1, decode 17.3–17.4).
- Tests: `cargo test --release --workspace` PASS 203/0/26 ignored.

## Where things live
- Snapshot fix: `crates/inferdna2-cli/src/main.rs` (`one_shot_no_snapshots`; run/bench default `INF_SNAP_STRIDE=0`; help). chat/serve keep 16.
- Qwen35 engine: `crates/inferdna2-engine/src/qwen35.rs` — prefill `forward_batch`, decode `forward_token`/cached command path, `Batch` prefill sets (around L233) and decode sets (around L1083). New kernels: `q35_{qprep,kprep,vstore,attn,conv,gnorm}_tp`, `q35_delta_reg`; legacy base `q35_*` stay serial for Qwen35MoE/Qwen4 GDN; `q35_*_r136` are bitwise fallbacks.
- GEMM dispatch: `crates/inferdna2-engine/src/lib.rs` `dispatch_gemm` (~L1174): int8 → R2 (m≥MIN_M=128) → small-m (m<16) → R1; legacy f32/other quant GEMMs unchanged. `INF_Q35_GEMM2R=0`, `INF_Q35_GEMM2R_MIN_M` (default 128), `INF_Q35_GEMM_SMALL=0`.
- Kernels: `crates/inferdna2-kernels/src/lib.rs`; shaders in `shaders/`. GEMM generators: `tools/ref/scan_work/r136_q35g/gen_gemm_i8.py`, `r138_g2r/gen_gemm_i8_r2.py`, `r138_g2r/gen_gemm_i8_sm.py`. `shaders/gemm_i8_*.comp` (R1) are tracked from round 136; R2/SM are new tracked files (large generated shaders; regenerate rather than hand-edit).
- Decode: `runner.rs` (`decode_token_argmax`, `refresh_logits`), `serve/session.rs` (greedy fast path), `vulkan/src/lib.rs` (`submit_wait_cmds`), new shaders `q35_argmax.comp`, `q35_attn_dyn.comp`, `q35_qkv_prep*.comp`, `q35_delta_gnorm*.comp`, `gemv_i8_*` ffn/dual, `dequant_row_q6k_dyn.comp`.
- Env knobs: `INF_SNAP_STRIDE`; `INF_Q35_BATCH`; `INF_Q35_GEMM2R`, `INF_Q35_GEMM2R_MIN_M`, `INF_Q35_GEMM_SMALL`; `INF_Q35_EXACT_PREFILL`; `INF_Q35_OLDK=delta,conv`; `INF_Q35_AB_OLD=1`; `INF_Q35_AB_SEQ=1`; `INF_Q35_DELTA_FUSE=1`; `INF_Q35_GREEDY_FAST=0`, `INF_Q35_CMD_CACHE=0`, `INF_Q35_DECODE_FUSE=0`; diagnostics `INF_Q35_BPROF`, `INF_Q35_SKIP=attn,delta,embed,silu,norm,adds,conv,ab,gnorm`, `INF_Q35_ABLATE_GEMM`; legacy `INF_Q35_INT8`, `GEMM_FAST`, `FUSE_*`, `ADDNORM`, `ABLATE`.
- Build: `$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'; cargo build --release -j 4` (incremental ~50–70 s, several large generated shaders). Tests: `cargo test --release --workspace` (~60 s). Bench: `python tools\ref\scan_work\gpu_lock.py 480 -- python tools\ref\scan_work\r138_final2.py` (llama included; ~2 min). Exact probe: `r138_exact_final_probe.py`.

## Next steps (highest value first)
1. **pp5 (only remaining prefill loss: 37.9 vs 27.5 ms)**. GEMM m=5 is weight-read/decode bound (~3.1 GB @ ~98 GB/s); small-m lane guards only save 3.3 ms. Ideas: coalesced/multi-lane weight loads for tiny m (e.g., one row per warp/4 lanes, shared weight decode), split-K across WGs (order changes; not bitwise; needs separate env), or a dedicated m≤8 GEMV-style kernel; non-GEMM is only 6.9 ms so target GEMM ~20 ms. Timebox; validate P1-8/P2-16 exactness (bitwise only if per-row order unchanged).
2. **Bitwise-transposed-W abgemm** (f16 note, untested): W^T copy 320 KB/layer → bitwise alpha/beta at ~1–3 ms, removes the 0.069/0.070 ab drift and most of P1-64/P2-64 near-tie risk at ~+? ms; then only delta drift remains (rms ~0.076; P2-64 exact per isolation, P1-64 diff@48).
3. **Delta exactness / speed**: register delta 40 ms pp512 is latency-bound; `precise` variants all ~1 ulp off; bitwise LDS shader was 151 ms. If an exact register formulation is found, default could be bitwise with no pp512 cost; otherwise keep exact fallback.
4. **Other non-GEMM wins**: embed gather-batch (~4–5 ms; 512 deq dispatches), transposed/fused abgemm, attention BT tiling (BT=4 was bitwise but 0 gain — likely L2-bound; 19 ms), residual barriers (~8–10 ms), silu memory-bound (9 ms), conv 5.6. GEMM R2 at m=512 ~455 ms; next GEMM idea: R=4 rows/thread (64 accumulators; check VGPR/occupancy), or R2+32-token tile.
5. Keep the dual kernel contract: base `q35_attn/conv/delta/gnorm/qprep/kprep/vstore` are legacy serial contracts used by `qwen35moe.rs` and `qwen4_gpu.rs`; Qwen35 uses `_tp`/`_reg`. If you drop `q35_*_r136` duplicates, update the fallback call sites and comments accordingly.
6. If changing `rmsnorm_add`: it is multi-token for Qwen35; no legacy callers.
