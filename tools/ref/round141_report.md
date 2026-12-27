# Goal round 4/16 — Dory 2.0 4B (`dory2`) in `inf`: phase 3 complete — prefill beats oracle, chat/serve work

Status: **Dory deliverable is now working end-to-end in `inf` on the RX 6600M.** The Vulkan engine is the default for `run`, `chat`, and `serve`; prefill and decode both beat the fork CPU oracle; greedy/prefill/chat/serve are validated. Commit `dory phase 3` after `5115a2a`.

Headline numbers (same host, niruai Q4_K_M, default pure-f32 GPU, `per_loop`):

| L | virtual | oracle prefill (P1, 5 tok) | **GPU prefill** | oracle decode | **GPU decode** | GPU vs oracle |
|---|---|---|---|---|---|---|
| 1 | 52 | 0.111 s | **0.10 s** (P2 13 tok: 0.26 s) | 82.5 ms/tok | **22.0 ms/tok (45.5 t/s)** | **1.11× prefill / 3.75× decode** |
| 2 | 76 | 0.177 s | **0.14 s** (P2: 0.37 s) | 123.6 ms/tok | **30.7 ms/tok (32.6)** | **1.26× / 4.03×** |
| 4 | 124 | 0.266 s | **0.23 s** (P2: 0.60 s) | 185.9 ms/tok | **48.1 ms/tok (20.8)** | **1.16× / 3.86×** |

- P2 13-token prompt: oracle prefill 0.763 s (`gen/P2_L4/result.json`), GPU **0.60 s** (1.27× faster).
- `last_loop` (6 KV slots): P1_L2, P1_L4, P2_L2, P2_L4 all **16/16 exact** vs oracle; prefill 0.14/0.23/0.38/0.60 s, decode 30.9/48.3/30.8/48.7 ms/tok.
- `per_loop`: **3/6 exact 16/16** (P1_L2, P2_L2, P2_L4); P1_L1 prefix 3 (fragile step 3, margin 0.170), P1_L4 prefix 7 (fragile step 7, 0.029), P2_L1 prefix 1 (fragile step 1, 0.054) — **every first mismatch at an oracle fragile step**.
- Chat: multi-turn `Hello` → `What is 2+2?` works ("2 + 2 = 4", EOS, finish stop; 48-token second turn, 2.2 s replay); serve: `/health`, `/v1/models`, `/v1/chat/completions` (JSON + SSE), `/v1/completions`, greedy + sampling (temp 0.8/seed), EOS stop; 20–25 tok/s L4.
- Tests: `cargo test --release --workspace` → **210 passed / 0 failed / 32 ignored** (+tokenizer pixtral split test; +4 ignored GPU tests already counted). Artifacts under `tools/ref/scan_work/dory_gpu/`.

## 1. What changed this round

1. **Prefill lm_head skip** (`dory2_gpu.rs`): `forward_token_impl(tok, want_logits)`. Prefill only computes final RMSNorm + Q6_K lm_head (330 MB read) for the **last** prompt token; earlier prompt tokens stop after the output stack. Decode/Session always compute logits. P1 L4 prefill 281→275 ms; larger effect on long prompts.
2. **Pure-f32 activations now the default** (Q8_K emulation opt-in): the fork's `vec_dot_type=Q8_K` round-trip before each quantized matmul made the GPU 12–15% slower and gave the same aggregate exactness (3/6 exact, all mismatches fragile) with a *different* fragile trajectory. Default pure f32 wins:
   - default (`per_loop`): exact P1_L2, P2_L2, P2_L4; fragile-first-mismatch P1_L1 step 3 (0.170), P1_L4 step 7 (0.029), P2_L1 step 1 (0.054); prefill 0.10/0.14/0.23 s, decode 22.0/30.7/48.1 ms/tok.
   - `INF_DORY_Q8K=1` (or `INF_DORY_GPU_PURE=0`): exact P1_L2, P2_L1, P2_L4; fragile-first-mismatch P1_L1 step 3, P1_L4 step 7, P2_L2 step 1 (0.095); prefill 0.12/0.18/0.28 s, decode 25.0/35.2/55.7 ms/tok.
   - Both trajectories pass the acceptance rule (logits + oracle fragile table; no confident-margin mismatch). CPU ref (Q8_K/f16 emu) remains the independent reference: GPU default vs CPU ref: P1_L1 3/16 (CPU flips fragile step 12, GPU step 3), P1_L2 4/16 (CPU flips fragile step 4, GPU matched oracle), P1_L4 7/16 (both), P2_L1 16/16, P2_L2 16/16, P2_L4 16/16.
3. **`last_loop` fully validated** (`inf` harness now takes `INF_DORY_KV_MODE`): oracle `gen/<P>_L<L>_lastloop` + CPU `out_lastloop` when present. Results above; 4/4 exact. GPU prefills 0.142–0.149 rms vs oracle; matching rows ≤0.164 rms.
4. **Session / chat / serve for Dory**:
   - `Dory2Gpu` gained `prefill`, `decode_token`, `logits`, `pos`, `set_pos`, plus `last_logits`; `Dory2Cpu` gained `reserve_ctx`, `prefill`, `decode_token`, `logits`, `pos`, `set_pos`, `last_logits`.
   - `Runner::Dory2(Dory2Backend::{Gpu,Cpu})` (`runner.rs`), exported from engine; all Runner arms handled (no snapshots, no speculation, chunk size 1, KV f16).
   - `Session::open_dory2` (`session.rs`): GPU default (`INF_DORY_GPU=0` → CPU ref), `INF_DORY_LOOPS`, `INF_DORY_KV_MODE`, `ctx` (default 4096), rejects `--spec` other than off/auto; force full replay (`no_rewind_state` includes `dory2`) because KV/GDP/conv state is not snapshotted. `chat`, `serve`, `bench`, `calibrate`, and server all go through `Session::open`.
   - `run` keeps its direct greedy path (`cmd_dory2_cpu`) — raw/`--prompt-ids`/`--ids-file`/`--loops`/`--dory-gpu|--dory-cpu`/`--dump-logits` semantics unchanged; `chat`/`serve` use sampling/EOS/streaming via Session.
5. **Pixtral chat template multi-turn fix** (`inferdna2-tokenizer`): Dory's template wraps plain assistant history in ` thinking</think>` and then executes `content.split(' response')[-1]` (chat:154) even without tools. The Python string-method shim (`split`/`strip`/...) + `tojson` were installed only in tool mode, so a second chat turn failed with "unknown method: string has no method named split". Now installed when `pre == "pixtral"` (or tool mode); other templates unchanged. New test `pixtral_chat_template_splits_history_without_tools` (tokenizer tests now 17). Two-turn chat now renders/answers correctly; EOS stop verified.
6. CLI help updated for dory2 (`--dory-gpu/--dory-cpu`, chat/serve via Session, env knobs).

## 2. Validation evidence (default pure f32 GPU, `dory2_gpu_validate`)

Logs: `tools/ref/scan_work/dory_gpu/validate_final_perloop.log`, `validate_final_lastloop.log`; JSON/ids/logits in `dory_gpu/out/<case>/` and `dory_gpu/out_lastloop/<case>/`.

**per_loop** (16 greedy tokens; raw prompt; oracle `gen/<case>`):

| case | ids vs oracle | first mismatch | margin | prefill max/rms vs oracle | rows max/rms | prefill / decode |
|---|---|---|---|---|---|---|
| P1_L1 | prefix 3/16 | step 3 | **0.170** fragile | 0.604 / 0.114 | 25.5 / 3.41 | 0.10 s / 22.0 ms |
| P1_L2 | **16/16** | — | — | 0.641 / 0.114 | 0.749 / 0.145 | 0.14 s / 30.7 ms |
| P1_L4 | prefix 7/16 | step 7 | **0.029** fragile | 0.619 / 0.114 | 22.4 / 2.25 | 0.23 s / 48.1 ms |
| P2_L1 | prefix 1/16 | step 1 | **0.054** fragile | 0.614 / 0.106 | 9.27 / 0.848 | 0.26 s / 22.1 ms |
| P2_L2 | **16/16** | — | — | 0.476 / 0.100 | 0.659 / 0.115 | 0.38 s / 30.8 ms |
| P2_L4 | **16/16** | — | — | 0.612 / 0.112 | 0.840 / 0.140 | 0.60 s / 48.1 ms |

**last_loop** (`INF_DORY_KV_MODE=last_loop`, 6 KV slots; oracle `gen/<P>_L<L>_lastloop`):

| case | ids vs oracle | prefill max/rms | rows max/rms | prefill / decode |
|---|---|---|---|---|
| P1_L2 | **16/16** | 0.746 / 0.149 | 0.873 / 0.156 | 0.14 s / 30.9 ms |
| P1_L4 | **16/16** | 0.695 / 0.143 | 0.863 / 0.164 | 0.23 s / 48.3 ms |
| P2_L2 | **16/16** | 0.531 / 0.106 | 0.646 / 0.112 | 0.38 s / 30.8 ms |
| P2_L4 | **16/16** | 0.564 / 0.126 | 0.850 / 0.139 | 0.60 s / 48.7 ms |

Prefill logits remain ~0.10–0.15 rms from the fork at every L/mode (the fork's repack/low-bit path + per-op accumulation order; same band as the CPU ref, 0.11–0.25). Greedy ids are exact unless a step lies inside the oracle fragile band; CPU ref vs GPU low-bit paths then diverge after a fragile flip. No confident-margin mismatch was observed.

**Chat / serve logs**:
- `chat_session1.log`: `Hello` greedy → "Hello! How can I help you today", prompt 20 tok 930 ms, 8 gen 339 ms, `[length]`.
- `chat_session2.log`: two turns `Hello` then `What is 2+2?` → "Hello! How can I help you today", then "2 + 2 = 4" (7 tok, 339 ms, EOS stop; second prompt 48 tok, 0 cached/full replay, 2216 ms).
- `serve_dory.log`: `/health` ok, `/v1/models` (id `dory` + filename model), `/v1/chat/completions` JSON (17 prompt tok, 8 comp tok, "Hello! How can I help you today", finish length), `/v1/completions` ("The capital of France is" → " Paris.\" -> \"Paris\"", 6 tok), SSE `/v1/chat/completions` stream deltas.
- `serve_dory2.log` + `serve_sampling1.json`: temp 0.8/seed 42 → "The sea shimmered under the afternoon sun.", 10 tok, finish **stop** (EOS), 24 prompt tok 1109 ms, 483 ms gen (20.7 tok/s).
- `run` smoke unchanged: CLI P1 L4 `[6993,2613,4906,1429,42572,1034,1319,3265,...]` (fragile step 7 flip), prefill 275 ms (before pure default; pure default is 0.23 s in harness; 8-token CLI prefill 234 ms); `--dory-cpu` fallback still works.

## 3. Tests / build / artifacts

- `cargo test --release --workspace`: **210 passed / 0 failed / 32 ignored** (new tokenizer test; GPU ignored tests unchanged).
- GPU ignored tests (run under `gpu_lock.py`, compile before locking): `dory2_gpu_validate` (per_loop ~32 s; last_loop ~22 s via `INF_DORY_KV_MODE=last_loop INF_DORY_CASES=P1_L2,P1_L4,P2_L2,P2_L4`), `dory2_gdp_gpu_check`, `dory2_attn_gpu_check`.
- Logs: `tools/ref/scan_work/dory_gpu/{validate_final_perloop.log,validate_final_lastloop.log,chat_session1.log,chat_session2.log,serve_dory.log,serve_dory2.log,serve_chat1.json,serve_sampling1.json,serve_stream1.txt,cli_*.log,workspace_tests3.log}`.
- Shader/build: `$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'; cargo build --release -j 4` (~30 s incremental).
- Benchmark caveat: oracle prefill numbers are `oracle_summary.json` speed_runs_n32 (P1 5 tok); P1_L4 `gen/P1_L4/result.json` says 0.2508 s (ours 0.23), P2_L4 0.763 s (ours 0.60).

## 4. Remaining polish (not blocking the deliverable)

1. **Long-prompt batched prefill**: prefill is still token-by-token (L4 ~46 ms/token). Beats the oracle for 5-token and 13-token prompts now, but pp512 would be ~23 s vs oracle ~17 s. A layer-major batched prefill (MLP/attention-projection GEMMs, sequential GDP/conv, batched RMSNorm/FiLM) is the main perf follow-up; lm_head skip already helps long prompts.
2. **Session extras**: no snapshots/prefix reuse (full replay per request), no speculation; `chat`/`serve` sampling smoke-tested but not compared against the fork's sampler (not claimed). Tool/JSON-grammar requests on Dory: pixtral shim + tojson installed, untested end-to-end.
3. **`--loops` in chat/serve**: env `INF_DORY_LOOPS` only (run has `--loops`); `bench`/`calibrate` untested on Dory.
4. Only the niruai Q4_K_M pack (Q4_K/Q6_K/F32, fixed 4B geometry) is supported; other Dory quant packs are rejected at load.

## 5. Knobs / files

- CLI: `run dory --raw ... --loops N` (direct greedy; `--dory-gpu` default, `--dory-cpu`), `chat dory [--think --max-new --temp ...]`, `serve dory [--port --model-id ...]`. Env: `INF_DORY_LOOPS`, `INF_DORY_KV_MODE=per_loop|last_loop`, `INF_DORY_GPU=0`, `INF_DORY_CTX` (default 4096), `INF_DORY_Q8K=1`, `INF_DORY_GEMV_R4=0`, `INF_DORY_R4_MIN` (default 1024).
- Source: `crates/inferdna2-engine/src/{dory2_gpu.rs,dory2_cpu.rs,runner.rs,dory2_gdp_gpu.rs,dory2_attn_gpu.rs}`, `crates/inferdna2-serve/src/session.rs`, `crates/inferdna2-tokenizer/src/lib.rs`, `crates/inferdna2-cli/src/main.rs`, `shaders/dory2_*.comp`.
- Previous: `round139_report.md` (phase 1), `round140_report.md` (phase 2), `round141_handoff.md`.
