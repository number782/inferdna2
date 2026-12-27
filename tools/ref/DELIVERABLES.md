# DELIVERABLES — inferdna2 (`inf`)

Maintained list of user-requested deliverables and their current status. Add new items here; details live in the linked reports/tasks.

| # | Deliverable | Status | Owner / references |
|---|---|---|---|
| 1 | **Qwen3.5-4B on RX 6600M 8 GB: beat llama.cpp b13413 on prefill + write/decode tok/s**, exactness preserved, landed in main | **DONE (R138 final, main `74f8f44` + follow-up commit):** every measured prefill size and decode length wins, and default is **bitwise identical to r137 base**. Prefill ms (cand vs llama): pp5 20.9 vs 27.4 (1.31x), pp8 27.5 vs 41.1 (1.49x), pp16 43.7–44.8 vs 81.9 (1.87x), pp64 90.8–91.6 vs 109.9 (1.21x), pp512 552.7–555.1 vs 601.2 (1.087x). Decode ms: tg8 17.6 vs 18.58, tg16 17.4 vs 18.03, tg64 17.5 vs 17.72, tg128 17.4 vs 17.62. Exactness: P1/P2/pp64/pp512 logits ndiff=0, max|Δ|=0; ids equal P1-8/P2-16/P1-64/P2-64/P1-128, p8/p16/p32/p64/p128/p256/p512, tg8/16/64/128. Tests 203/0/26. | `tools/ref/round138_report.md`, `tools/ref/round138_handoff.md`, tasks 46/47/48, `tools/ref/scan_work/r138_*` |
| 2 | **Dory in inf** — NVIDIA Dory 2.0 4B (`general.architecture = "dory2"`) working in `inferdna2` on RX 6600M Vulkan (not just the NVIDIA Ada/Basalt handoff) | **Phase 1 COMPLETE (round 2/16); Vulkan GPU engine next.** Landed: fork CPU oracle (`shan18/llama.cpp@c7a200958`, niruai Q4_K_M) with tokenization/chat/greedy ids/logits at L=1/2/4 + fragile-margin table; **pixtral tokenizer exact** (86 prompts/109 pairs, 0 mismatch) + Dory chat render; `dory2` `ModelConfig` + full 774-tensor map validation; **CPU f32 reference** (`dory2_cpu.rs`, Q8_K/f16 emulation) + **CLI** `inferdna2 run dory.gguf --raw ... --loops N` (and chat) working. Greedy vs oracle: **4/6 runs exact 16/16** (P1 L4, P2 L2/L4), P1 L1/P2 L1 15/16, P1 L2 prefix 4 — **every first mismatch is at an oracle-listed fragile near-tie** (margins 0.04/0.054/0.111); 6/6 prefill top1 ✓; logits ~0.11–0.17 rms. Tests 209/0/28. Remaining: Vulkan GPU engine (reuse quant GEMV/GEMM + new GDP/NoPE/relu2/conditioning), prefill/decode perf, `last_loop` full ids, serve/chat. Plan: `round139_handoff.md`. | `tools/ref/round139_report.md`, `tools/ref/round139_handoff.md`, task-49, `tools/ref/scan_work/dory_{oracle,tok,ref}/` |

## Dory in inf — status / next actions
Phase 1 done (round 2/16): oracle built/captured; pixtral tokenizer + chat render exact; `dory2` config/tensor map; CPU f32 reference + CLI (`inferdna2 run --raw --loops N`, chat) validated against oracle (4/6 runs 16/16; all mismatches at oracle fragile steps). See `tools/ref/round139_report.md` + `round139_handoff.md`.

Next (round 3+):
1. **Vulkan GPU engine**: load Q4_K/Q6_K weights (reuse Qwen35 quant GEMV/GEMM) + F32 vectors; add NoPE GQA (24/8×128, per-loop KV f16), GDP (Householder m=3, conv4, grouped RMSNorm), relu2 MLP, FiLM/adapter/gate/conditioning, loop seams/state carry, lm_head; validate logits/ids vs oracle fragile table; then prefill/decode perf.
2. `last_loop` full ids; serve/chat tools; repack/low-bit policy; docs capability `pre` list.
3. **Honest scope note**: the Basalt Ada handoff path (NVFP4 `.basalt` pack, `sm_120` kernels, TMA/`prefill_fp4`) is not runnable on this machine and is not the deliverable; only its numerics/behavior spec is used.

## Notes
- This file is the canonical deliverables list (no pre-existing list file was found in the repo). Update statuses and append new user-requested deliverables; commit alongside reports.
- Round 138 details: `tools/ref/round138_report.md`, `tools/ref/round138_handoff.md`.
