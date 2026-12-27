# DELIVERABLES — inferdna2 (`inf`)

Maintained list of user-requested deliverables and their current status. Add new items here; details live in the linked reports/tasks.

| # | Deliverable | Status | Owner / references |
|---|---|---|---|
| 1 | **Qwen3.5-4B on RX 6600M 8 GB: beat llama.cpp b13413 on prefill + write/decode tok/s**, exactness preserved, landed in main | **DONE (R138 final, main `74f8f44` + follow-up commit):** every measured prefill size and decode length wins, and default is **bitwise identical to r137 base**. Prefill ms (cand vs llama): pp5 20.9 vs 27.4 (1.31x), pp8 27.5 vs 41.1 (1.49x), pp16 43.7–44.8 vs 81.9 (1.87x), pp64 90.8–91.6 vs 109.9 (1.21x), pp512 552.7–555.1 vs 601.2 (1.087x). Decode ms: tg8 17.6 vs 18.58, tg16 17.4 vs 18.03, tg64 17.5 vs 17.72, tg128 17.4 vs 17.62. Exactness: P1/P2/pp64/pp512 logits ndiff=0, max|Δ|=0; ids equal P1-8/P2-16/P1-64/P2-64/P1-128, p8/p16/p32/p64/p128/p256/p512, tg8/16/64/128. Tests 203/0/26. | `tools/ref/round138_report.md`, `tools/ref/round138_handoff.md`, tasks 46/47/48, `tools/ref/scan_work/r138_*` |
| 2 | **Dory in inf** — NVIDIA Dory 2.0 4B (`general.architecture = "dory2"`) working in `inferdna2` on RX 6600M Vulkan (not just the NVIDIA Ada/Basalt handoff) | **Added as deliverable (user request, round 138). Scoping complete; implementation not started (next round).** Handoff `stock-dory-basalt-ada-handoff-eOnoes.md` is for Basalt/CUDA on Ada (not executable here; use as math/behavior spec only). Dory2 GGUF parses with `inferdna2 gguf`; blockers: `pixtral` tokenizer pretok, `dory2` arch config/engine, no local oracle (open llama.cpp PR #32766 fork `shan18/llama.cpp@c7a200958`; WSL Debian available). Target model: `niruai/Dory2.0-4B-Q4_K_M.gguf` (only Q4_K/Q6_K/F32 — all supported); fallback maternion Q4_K_M. Fits 8 GB (weights 2.76 GB; KV 1.92 GB @32K L=4; GDP state ~52 MB). Estimate: ~3–5 rounds to first exact greedy smoke (oracle + config/tokenizer + CPU ref + Vulkan), 8–12 rounds to usable run/chat/serve. | task-49; scout artifacts `tools/ref/scan_work/dory_scout/` (handoff copy, `gguf.out`, notes) |

## Dory in inf — next actions
1. **Oracle**: build `shan18/llama.cpp` (`nemotron-academia` @ `c7a200958`, CPU-only) in WSL Debian; fetch `niruai/Dory2.0-4B-Q4_K_M.gguf` (and official BF16 for reference); capture greedy ids/logits for L=1/2/4, short+long prefill, and chat-template rendering.
2. **inf scaffolding**: add `dory2` `ModelConfig` + `pixtral` pretok/tokenizer/chat template; make `inferdna2 gguf`/`tok` work on the real GGUF; unit tests.
3. **CPU reference**: f32 implementation in engine (loop schedule 14 input + 24 recurrent×L + 14 output, loop conditioning FiLM/adapter/gate, seams/state carry, GDP 3-step Householder + conv4 + grouped RMSNorm + ssm_out, NoPE GQA 24/8×128, relu2 MLP) matched bitwise/close to oracle at L=1, then L=2/4.
4. **Vulkan engine**: reuse dense GEMV/GEMM/RMSNorm; new GDP/relu2/NoPE-attention/loop-conditioning shaders; per-loop KV pool + per-virtual-layer GDP state; exact greedy ids and prefill on RX 6600M; then perf + `run`/serve.
5. **Honest scope note**: the Basalt Ada handoff path (NVFP4 `.basalt` pack, `sm_120` kernels, TMA/`prefill_fp4`) is not runnable on this machine and is not the deliverable; only its numerics/behavior spec is used.

## Notes
- This file is the canonical deliverables list (no pre-existing list file was found in the repo). Update statuses and append new user-requested deliverables; commit alongside reports.
- Round 138 details: `tools/ref/round138_report.md`, `tools/ref/round138_handoff.md`.
