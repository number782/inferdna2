# DELIVERABLES — inferdna2 (`inf`)

Maintained list of user-requested deliverables and their current status. Add new items here; details live in the linked reports/tasks.

| # | Deliverable | Status | Owner / references |
|---|---|---|---|
| 1 | **Qwen3.5-4B on RX 6600M 8 GB: beat llama.cpp b13413 on prefill + write/decode tok/s**, exactness preserved, landed in main | **DONE (R138 final, main `74f8f44` + follow-up commit):** every measured prefill size and decode length wins, and default is **bitwise identical to r137 base**. Prefill ms (cand vs llama): pp5 20.9 vs 27.4 (1.31x), pp8 27.5 vs 41.1 (1.49x), pp16 43.7–44.8 vs 81.9 (1.87x), pp64 90.8–91.6 vs 109.9 (1.21x), pp512 552.7–555.1 vs 601.2 (1.087x). Decode ms: tg8 17.6 vs 18.58, tg16 17.4 vs 18.03, tg64 17.5 vs 17.72, tg128 17.4 vs 17.62. Exactness: P1/P2/pp64/pp512 logits ndiff=0, max|Δ|=0; ids equal P1-8/P2-16/P1-64/P2-64/P1-128, p8/p16/p32/p64/p128/p256/p512, tg8/16/64/128. Tests 203/0/26. | `tools/ref/round138_report.md`, `tools/ref/round138_handoff.md`, tasks 46/47/48, `tools/ref/scan_work/r138_*` |
| 2 | **Dory in inf** — NVIDIA Dory 2.0 4B (`general.architecture = "dory2"`) working in `inferdna2` on RX 6600M Vulkan (not just the NVIDIA Ada/Basalt handoff) | **Phase 1+2 COMPLETE (rounds 2–3/16): Vulkan GPU engine is the default `inferdna2 run` backend for `dory2`; batched prefill + serve/chat next.** Phase 1: oracle, pixtral tokenizer exact (86/109), chat template, `dory2` config/tensor map, CPU f32 reference, CLI. Phase 2 (`round140_report.md`): full GPU engine (`dory2_gpu.rs` + GDP/attention/elem/Q8_K shaders, r4/r2 GEMVs, grouped GEMV, Q8_K emulation, f16 KV, per-loop KV/GDP state): **3/6 oracle cases exact 16/16** (P1_L2, P2_L1, P2_L4), P1_L1/P1_L4/P2_L2 first diverge **only at oracle fragile steps** (0.170/0.029/0.095 — no confident-margin mismatch); last_loop P1 L4 first 8 ids match. Decode **3.3× faster than fork CPU oracle** at L1/L2/L4 (25.0/35.2/55.7 ms/tok vs 82.5/123.6/185.9; 40/28/18 tok/s); prefill token-by-token ~5–10% behind oracle (P1 L1 0.12 vs 0.111 s, L2 0.18 vs 0.177, L4 0.28 vs 0.266). ~3.0 GB VRAM @ctx 4096; load 4 s; tests 209/0/32. Remaining: batched prefill (main perf gap), GEMV bandwidth (~90 vs 180 GB/s), `serve`/`chat`/sampling/EOS/snapshots, last_loop full ids. Plan: `round140_handoff.md`. | `tools/ref/round140_report.md`, `tools/ref/round140_handoff.md`, `round139_report.md`, `tools/ref/scan_work/dory_{oracle,tok,ref,gpu}/`, task-49 |

## Dory in inf — status / next actions
Phase 1 done (round 2/16): oracle built/captured; pixtral tokenizer + chat render exact; `dory2` config/tensor map; CPU f32 reference + CLI (`inferdna2 run --raw --loops N`, chat) validated against oracle (4/6 runs 16/16; all mismatches at oracle fragile steps). See `tools/ref/round139_report.md` + `round139_handoff.md`.

Next (round 4+):
1. **Batched prefill** for Dory GPU (prompt chunks through input/output stacks via GEMM; GDP/conv + loop seams sequential per token; target pp5 L4 < 0.2 s, useful pp512) and GEMV throughput (fused multi-projection / wider r kernels; ~90→150+ GB/s). Decode already 3.3× faster than CPU oracle.
2. **Serve/chat plumbing**: `chat`/`serve`/Session-Runner Dory backend with sampling, streaming, EOS/stop, snapshots/prefix reuse, `--dump-logits` all rows; chat-template tool roundtrips.
3. `last_loop` full ids; docs/capability `pre` list; final validation matrix and then mark task-49/goal complete.
4. **Honest scope note**: the Basalt Ada handoff path (NVFP4 `.basalt` pack, `sm_120` kernels, TMA/`prefill_fp4`) is not runnable on this machine and is not the deliverable; only its numerics/behavior spec is used.

## Notes
- This file is the canonical deliverables list (no pre-existing list file was found in the repo). Update statuses and append new user-requested deliverables; commit alongside reports.
- Round 138 details: `tools/ref/round138_report.md`, `tools/ref/round138_handoff.md`.

