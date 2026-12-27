# Handoff — goal round 4/16: Dory `inf` phase 3 complete (prefill beats oracle, chat/serve live)

State: **Qwen3.5-4B objective done** (`151c57c`, bitwise vs r137 base; prefill+decode beat llama b13413) and **Dory 2.0 4B deliverable working end-to-end in `inf`** (task-49) on the RX 6600M. Phase 1 (`1b09532`: oracle/tokenizer/config/CPU ref/CLI), phase 2 (`5115a2a`: Vulkan GPU engine default), phase 3 (this commit: prefill faster than oracle, default pure f32, `last_loop` validated, Session/chat/serve, pixtral multi-turn fix).
Reports: `round139_report.md` (phase 1), `round140_report.md` (phase 2), `round141_report.md` (phase 3), `round141_handoff.md` (this file). Artifacts: `tools/ref/scan_work/dory_{oracle,tok,ref,gpu}/` (gitignored, present on host).

## Achieved (evidence in round141_report.md)

- **Greedy vs fork oracle** (`Dory2.0-4B-Q4_K_M.niruai.gguf`, 16 tokens raw):
  - default pure-f32 `per_loop`: **3/6 exact 16/16** (P1_L2, P2_L2, P2_L4); first mismatches only at oracle fragile steps: P1_L1 step 3 (margin 0.170), P1_L4 step 7 (0.029), P2_L1 step 1 (0.054).
  - `INF_DORY_Q8K=1`: **3/6 exact 16/16** (P1_L2, P2_L1, P2_L4); fragile-only misses P1_L1 step 3, P1_L4 step 7, P2_L2 step 1 (0.095). 12–15% slower; kept opt-in.
  - `last_loop`: **4/4 exact 16/16** (P1_L2/P1_L4/P2_L2/P2_L4); 6 KV slots.
  - Prefill logits ~0.10–0.15 rms from fork (same band as CPU ref); CPU f32 ref cross-checks in logs.
- **Speed beats fork CPU oracle at every L** (P1 5-tok prefill / decode):
  - L1: **0.10 s / 22.0 ms/tok** vs 0.111 s / 82.5 ms → 1.11× / 3.75×
  - L2: **0.14 s / 30.7 ms** vs 0.177 s / 123.6 ms → 1.26× / 4.03×
  - L4: **0.23 s / 48.1 ms** vs 0.266 s / 185.9 ms → 1.16× / 3.86×
  - P2 13-tok L4 prefill **0.60 s** vs oracle 0.763 s (1.27×). VRAM ~3.0 GB @ctx4096 (per_loop); load ~4 s.
- **Serve/chat/session**: `Runner::Dory2(Dory2Backend::{Gpu,Cpu})` + `Session::open_dory2`; `chat` (multi-turn, EOS, greedy), `serve` (`/health`, `/models`, `/v1/chat/completions` JSON+SSE, `/v1/completions`, sampling temp 0.8 + EOS stop), full replay per request (no snapshots/spec). Two-turn chat render fixed by installing Python string-method shim for `pre == "pixtral"` (`content.split('</think>')[-1]` in Dory template); tokenizer test added.
- **Tests**: workspace **210 passed / 0 failed / 32 ignored**. GPU ignored: `dory2_gpu_validate` (per_loop and `INF_DORY_KV_MODE=last_loop`), `dory2_gdp_gpu_check`, `dory2_attn_gpu_check` (compile before `gpu_lock.py`, run under it).

## Optional follow-ups (not required for the deliverable)

1. **Long-prompt batched prefill** (only remaining perf gap): token-by-token L4 ≈46 ms/token ⇒ pp512 ~23 s vs oracle ~17 s; 5/13-token prompts already win. Layer-major batched prefill (GEMM for MLP/QKV/O/GDP projections, sequential GDP/conv over tokens, batched RMSNorm/FiLM/elem; keep lm_head last-token-only) is the next big win. Reuse `gemv_q4k_r4` layout/Q8_K or a batched Q4_K×f32 GEMM; validate that fragile-only rule still holds.
2. **Session extras**: snapshots/prefix reuse (stateful KV+GDP+conv; currently full replay; chat second turn 48 tok re-prefilled 2.2 s), speculative decoding (off), `--loops` flag in chat/serve (env `INF_DORY_LOOPS` now), tool-call/JSON-grammar end-to-end on Dory (pixtral shim + tojson installed; untested), `bench`/`calibrate` smoke on Dory.
3. **Sampling parity**: serve/chat sampling works (temp/seed/top_p, EOS) but is not compared to the fork's sampler; only greedy is cross-checked against the oracle.
4. Only the niruai Q4_K_M pack (Q4_K/Q6_K/F32, fixed 4B geometry) is accepted.

## Commands
- Build: `$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'; cargo build --release -j 4` (~30 s incremental).
- Run: `target\release\inferdna2.exe run tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf --raw --prompt "The capital of France is" --max-new 16 --token-ids --loops 4` (GPU default; `--dory-cpu` fallback).
- Chat/serve: `inferdna2 chat <model> --max-new 8 --temp 0`; `inferdna2 serve <model> --port 8099 --model-id dory`; env `INF_DORY_LOOPS`, `INF_DORY_KV_MODE`, `INF_DORY_GPU=0`, `INF_DORY_Q8K=1`.
- Validate: compile tests, then `python tools\ref\scan_work\gpu_lock.py 300 -- cargo test --release -p inferdna2-engine --lib dory2_gpu_validate -- --ignored --nocapture`; last_loop add `INF_DORY_KV_MODE=last_loop INF_DORY_CASES=P1_L2,P1_L4,P2_L2,P2_L4`. Artifacts `dory_gpu/out*/`.
- Serve smoke: start server in background via `gpu_lock.py` (note: `<wait_s>` is **lock wait**, not command timeout; kill the server + lock PID manually when done; `Stop-Process inferdna2` then remove `tools\ref\scan_work\gpu.lock` only after wrapper PID is gone).
- Keep untracked user/prior files (`stock-dory-basalt-ada-handoff-eOnoes.md`, `tools/ref/pyroclast_research.md`) out of commits; delete accidental `crates/inferdna2-engine/tools/` scratch if a test creates it.
