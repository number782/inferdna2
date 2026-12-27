# Goal round 5/16 — Dory 2.0 optional follow-ups: batched prefill, snapshots/prefix reuse, Session extras

Status: **all optional follow-ups from `round141_handoff.md` are implemented and verified** (no blocker left). The deliverable itself (Dory 2.0 4B running in `inf`, oracle parity, chat/serve) is unchanged and re-validated. This round's commit sits on top of `6dd46bf`.

Headline:

- **Batched long-prompt prefill**: layer-major batched prefill for Dory GPU, auto-selecting int8-dot GEMMs (Q8_K activations) for prompts longer than one 16-token chunk and f32 GEMMs for short prompts. Synthetic pp512 L4:
  - token-by-token f32: **24.85 s**; batched f32: **8.66 s** (2.87×); batched int8: **3.93 s** (**6.32×** vs token; prior oracle pp512 estimate ~17 s ⇒ ~4.3× faster, not re-run this round).
  - Short prompts keep the validated f32/token trajectory (P1 5-token token path, P2 13-token f32 batch; all six validation cases keep their exact oracle prefixes).
- **Full-state snapshots + prompt-prefix reuse** for Dory GPU (used KV rows for every slot + GDP delta state + conv history + pos): restore is exact (bitwise-equal logits on resume/decode self-tests), chat second turn reuses the prior end snapshot (27 tokens cached, restore 12.5 ms), and serve long-prompt reuse gives **0.22 s** for an identical 617-token repeat (first run 5.79 s) and **1.02 s** for a 634-token prefix extension.
- **Session extras** (subagent): `--loops`/`--dory-gpu`/`--dory-cpu` on chat/serve/bench/calibrate, bench/calibrate smoke, tools + `json_object`/`json_schema` end-to-end on Dory serve, sampling determinism probes, and `sampling_notes.md` parity limits.
- Tests: **210 passed / 0 failed / 37 ignored** (5 new ignored Dory GPU debug/benchmark/self-test harnesses). `verify_extras.py` on the final rebuilt serve: **0 false** booleans (20 checks).

## 1. Batched long-prompt prefill (`dory2_gpu.rs`, 3 new GDP batch shaders, `dory2_elem.comp`)

Design:

- `forward_batch_impl(toks)` runs the virtual schedule **layer-major**: all projections are batched GEMMs (`gemm_batch`, weights streamed once per chunk, max 16 tokens); RMSNorm uses the generic `count=m` kernel; conditioned FiLM / adapter rank gate / residual gate / loop state updates use new broadcast elementwise ops (16–21) so each is one dispatch; GDP conv/delta/gnorm run as new batched kernels that loop the chunk's tokens in order inside the kernel (`dory2_gdp_conv_batch`, `dory2_gdp_delta_batch`, `dory2_gdp_gnorm_batch`); attention KV append/attend remains per token in order (token `t` only reads positions `<=` its own).
- `prefill_chunked` is the only chunker. **Token path bug fixed**: the token fallback previously advanced by the whole chunk after forwarding only its first token (would truncate prompts when batching was disabled); it now advances one token at a time (`INF_DORY_BATCH=0` and `last_loop` are safe).
- Defaults: batch on (`INF_DORY_BATCH=0` off), `batch_m=16` (`INF_DORY_BATCH_M`), batch only for chunks `>= 8` tokens (`INF_DORY_BATCH_MIN`; 5-token P1 prompts stay on the faster token path, 13-token P2 prompts batch), `last_loop` always token path (shared KV slots across loops make layer-major order inequivalent).
- GEMM selection: **`INF_DORY_BATCH_INT8` unset = auto**: prompts `> 16` tokens use int8-dot GEMMs (`dispatch_gemm`, Q8_K activations), shorter prompts use the f32-activation GEMM kernels. `=1` forces int8 everywhere, `=0` forces f32. Decode always uses the existing GEMV path.
- Descriptor pool in `inferdna2-vulkan/src/lib.rs` raised to `max_sets=4096 / descriptor_count=32768` for the cached batch GEMM sets (3 per matrix/shape).
- The batched GDP kernels use packed `[v|k|q]` CV rows (`BO_CV`, stride 11264), `[m][3072]` Y rows (reusing the former gate area), and `BO_SUB` rows for gnorm output, so no per-token copies are needed.

Correctness:

- `dory2_gpu_gemm_debug` (ignored): every real Q4_K/Q6_K matrix shape used by GDP/MLP/attention, 3 tokens, batched GEMM vs token-path GEMV per row: max diff **≤3e-6** (f32 kernels) for all 31 tested matrices.
- `dory2_gpu_batch_debug` (ignored): token-vs-batch staged comparison (1 token, 2 tokens, 3 tokens; early stops after input stack / loops / full):
  - f32 batch vs token: 1-token full max 2.2e-5 / rms 4e-6; 2-token full max 1.5e-4 / rms 4e-5; 3-token full max 1.5e-4 / rms 2.9e-5; hidden-row max ≤7e-6; first divergent input layer none (stop=0..13 all ≤2.1e-5).
  - This pinned down the only real layer bug (batched `exit_gate` was batched over the loop input instead of the condition vector `c`; fixed) and the token-fallback truncation bug.
- Oracle validation (`dory2_gpu_validate`, final build, `per_loop`):

| case | ids vs oracle | prefill vs oracle max/rms | prefill / decode |
|---|---|---|---|
| P1_L1 | prefix 3/16 (fragile step 3, 0.170) | 0.604 / 0.114 | 0.11 s / 22.5 ms |
| P1_L2 | **16/16** | 0.641 / 0.114 | 0.15 s / 32.4 ms |
| P1_L4 | prefix 7/16 (fragile step 7, 0.029) | 0.619 / 0.114 | 0.25 s / 50.3 ms |
| P2_L1 | prefix 1/16 (fragile step 1, 0.054), CPU 16/16 | 0.614 / 0.106 | 0.12 s / 23.2 ms |
| P2_L2 | **16/16** | 0.476 / 0.100 | 0.17 s / 32.1 ms |
| P2_L4 | **16/16** | 0.612 / 0.112 | 0.28 s / 50.6 ms |

  P1 cases use the 5-token token path (0.10–0.11 / 0.15 / 0.23–0.25 s, same as phase 3); P2 13-token cases use f32 batch (0.11–0.12 / 0.16–0.17 / 0.26–0.28 s vs phase-3 token 0.26 / 0.37–0.38 / 0.60 s ⇒ **~2.1–2.3× faster** for 13 tokens). `last_loop` (token path, batch disabled) re-validated: P1_L2, P1_L4, P2_L2, P2_L4 all **16/16 exact**.
- Long-prompt benchmark/parity (`dory2_gpu_longprompt`, ignored; synthetic 512-token prompt, L4, ctx 1024, 4 greedy tokens):

| path | prefill | vs token | last-token logits vs token f32 | first 4 ids |
|---|---|---|---|---|
| token f32 | 24.853 s | 1× | — | `[1784, 8961, 1307, 44591]` |
| batch f32 | 8.659 s | 2.87× | max 0.00299 / rms 0.00061 | same |
| batch int8 (auto) | **3.929 s** | **6.32×** | max 0.65872 / rms 0.12399 | same |

  Int8 logits sit in the same band as the fork CPU oracle (0.10–0.16 rms) and the first four greedy ids agree; see caveats.

## 2. Full-state snapshots and prompt-prefix reuse

Format (`snapshot_state` / `restore_state` in `dory2_gpu.rs`): u32 header `[magic "D2GS", version 1, pos, loops, n_kv_slots, max_ctx, n_gdp, 0]`, then packed copies of KV K used rows `[n_kv][pos][1024]` f16, KV V used rows, GDP delta state `[n_gdp][196608]` f32, GDP conv history `[n_gdp][33792]` f32. Only rows `0..pos` are saved/restored; attention and GDP kernels never read beyond current `pos`. Save/restore use the existing region-batched staging helpers (`snap_read_regions` / `snap_write_regions`) with an 8 MiB `HOST_CACHED` staging buffer (`HOST_CACHED` cut a 53 MB save from ~250 ms to ~33 ms).

Integration:

- `Dory2Gpu::{supports_state_snapshot, snapshot_state, restore_state, prefill_with_snapshots}` (the last splits prefill at requested checkpoint offsets, preserving the long-prompt auto-int8 decision across segments).
- `Runner` arms: Dory2 GPU supports snapshots/restore/prefill-with-snapshots; Dory2 CPU keeps full replay.
- `Session`: `no_rewind_state` now excludes Dory2 **when snapshots are supported**; prefill snapshot (at prompt length), boundary/periodic checkpoints (`prefill_with_snapshots`), and end-of-generation snapshot are saved, restored by longest matching prefix, and logits at `pos == prompt.len()` are reused. `INF_DORY_SNAPSHOT=0` disables snapshots/reuse for Dory GPU (full replay; verified chat still works).
- `dory2_gpu_snapshot` (ignored self-test): snapshot at pos 16, dirty state with another prompt, restore, continue 8 tokens vs uninterrupted 24-token prefill: **max 0.000000 / rms 0.000000** for both f32 and int8 modes; decode after restore: step1/step2 **max 0.000000**; `prefill_with_snapshots(&all,[8,16,23])` + resume@16 vs full: max 0.000903 / rms 0.000143 (chunk splitting only).
- Snapshot size/time (L4 unless noted): pos=20 **52.8 MB**, save **33–39 ms**, restore **12.5 ms**; pos=617 **89.5 MB** (≈38 MB KV used + 52 MB GDP state/history), save **59–64 ms**, restore **20 ms**; L1 pos=16 **20.6 MB** (GDP state/history dominates: 23 slots × ~0.9 MB). Snapshot cache is limited by `INF_SNAP_CACHE_MIB` (default 2048) and `INF_SNAP_MAX` (default 48); after two chat turns with 8 tracked snapshots the cache held ~428 MB (watch memory on long contexts: full L4 ctx4096 KV adds ~240 MB/checkpoint).
- Chat (L4, `--max-new 8`, greedy): turn 1 `Hello` → "Hello! How can I help you today", prompt 20 tok **373 ms** with snapshots (306 ms with `INF_DORY_SNAPSHOT=0`; saves ~66 ms). Turn 2 `How are you?` → "I'm doing well, thank you for": **27 cached / 18 new, 508 ms** with snapshots (restore 27 in 12.5 ms) vs **0 cached / 45 new, 354 ms** full replay with snapshots off (full replay is now fast because 45-token prompts use int8 batch). Outputs identical. For short chats snapshots add overhead; for long prompts/prefix reuse they win (below).
- Serve (L4, snapshots on, `INF_SNAP_DEBUG=1`): 617-token prompt (40× sentence) first request **5.79 s** (prefill 617 tok + 2 gen); **identical repeat 0.22 s** (restored prefill snapshot at pos 617, stored logits, ~26× faster); **634-token prefix extension 1.02 s** (restored end snapshot pos 618, prefilled only 16 new tokens, ~5.7× faster than full); all 20 `verify_extras.py` booleans true.

## 3. Session extras (subagent `dory-extras`; report `tools/ref/scan_work/dory_gpu/extras_report.md`)

1. **Flags**: `--loops N`, `--dory-gpu`, `--dory-cpu` now accepted by chat/serve/bench/calibrate (`ModelConfigOpts` gets `dory_loops`/`dory_gpu`; `open_dory2` prefers them over `INF_DORY_LOOPS`/`INF_DORY_GPU`). Verified chat/serve/run L=2, env/flag precedence, CPU fallback (`--dory-cpu --loops 1/2`), bench `--loops 2`. Help updated.
2. **bench / calibrate smoke**: `bench <dory> --prompt ... --max-new 8 --runs 1` exits 0 (prefill 233.8 ms / 21.4 t/s, gen 20.78 t/s / 48.1 ms/tok on the pre-batch binary); MoE-only `hit%`/`MB/tok` show `-` (no panic). `calibrate <dory>` refuses cleanly: exit 1, `routing profile is only meaningful for MoE models` (Dory is dense/looped-hybrid), no profile written; same with `--dory-cpu --loops 2`.
3. **Tools + JSON grammar on Dory serve**: server's XML tool parser already handles pixtral `<function=...><parameter=...>`; non-stream tools (finish `tool_calls`), stream tools (start/arguments/finish chunks), tool round-trip (tool result JSON → assistant answer), `json_object`, and `json_schema` (object with string/integer, required, additionalProperties=false) all HTTP 200, parse, stream==non-stream, schema-valid. Re-verified on the final batched/snapshot build (`extras_verify_snap.log`, `extras_summary.json`: 0 false; non-stream tool call 3.35 s, JSON schema 2.16 s; long JSON-schema prompt now yields `67934000` instead of `67934100` due to auto-int8 on >16-token prompts — still schema-valid).
4. **Sampling determinism** (`sampling_notes.md`): temp 0.8/top_p 0.8/top_k 20/seed 42 twice → identical text (32 tok) and identical streaming delta sequences (12 tok); seed 43 differs; greedy temp 0 identical. Dory uses the crate's own `Sampler` (splitmix64+xorshift64*+inverse CDF), **not** llama.cpp's sampler; stochastic outputs are not claimed token-for-token vs the fork. Only greedy is oracle-cross-validated.
5. Source changes from this subagent: `crates/inferdna2-cli/src/main.rs`, `crates/inferdna2-serve/src/session.rs`; no engine/shaders/runner edits. `verify_extras.py` re-run against the final binary: all checks true.

## 4. Validation, tests, artifacts

- Final build: `$env:INF_GLSLANG='…\tools\glslang\bin\glslang.exe'; cargo build --release -p inferdna2-cli -j 4` → OK (`target\release\inferdna2.exe`, 22:03 local).
- `cargo test --release --workspace -j 4` → **210 passed / 0 failed / 37 ignored** (engine 35 ignored incl. 5 new debug/benchmark/self-test harnesses; 0 failures).
- GPU ignored tests run under `gpu_lock.py`: `dory2_gpu_validate` (per_loop 34.8 s; last_loop 21.9 s with `INF_DORY_KV_MODE=last_loop INF_DORY_CASES=P1_L2,P1_L4,P2_L2,P2_L4`), `dory2_gpu_snapshot` (5.8 s), `dory2_gpu_longprompt` (42.4 s), plus the debug harnesses during development.
- Key logs in `tools/ref/scan_work/dory_gpu/`: `validate_final.log`, `validate_final_lastloop.log`, `validate_final_short.log`, `snapshot_final.log`, `longprompt512.log`, `batch_debug10.log`, `gemm_debug2.log`, `layer_debug4.log`, `cargo_test_final.log`, `chat_snap2.log`, `chat_snap3.log`, `chat_snap_off2.log`, `serve_snap_probe.log`, `extras_verify_snap.log`, `extras_report.md`, `extras_summary.json`, `sampling_notes.md`.

## 5. Knobs added / changed this round

- `INF_DORY_BATCH` (default on; `0` = token path), `INF_DORY_BATCH_M` (default 16, clamp 1..16), `INF_DORY_BATCH_MIN` (default 8; smallest chunk to batch), `INF_DORY_BATCH_INT8` (`0` force f32, `1` force int8 everywhere, unset = auto int8 for prompts >16 tokens).
- `INF_DORY_SNAPSHOT=0` disables Dory GPU snapshots/prefix reuse (full replay; default on). Existing Session snapshot knobs apply: `INF_SNAP_DEBUG=1`, `INF_SNAP_STRIDE` (default 16), `INF_SNAP_MAX` (48), `INF_SNAP_CACHE_MIB` (2048), `INF_SNAP_DIR`.
- Earlier Dory knobs unchanged: `INF_DORY_LOOPS`, `INF_DORY_KV_MODE=per_loop|last_loop`, `INF_DORY_GPU=0`, `INF_DORY_CTX`, `INF_DORY_Q8K=1`, `INF_DORY_GEMV_R4`, `INF_DORY_R4_MIN`.

## 6. Caveats / remaining polish

1. **Auto-int8 is a deliberate long-prompt tradeoff**: short prompts (≤16 tokens) stay on the oracle-validated f32 trajectory; long prompts (>16 tokens) use Q8_K-activation int8 GEMMs and are ~6× faster than token f32 but logits differ from the f32 trajectory at the ~0.12 rms level (still in the fork-vs-CPU band). Forcing `INF_DORY_BATCH_INT8=1` on short prompts changes P2_L1 vs CPU from 16/16 to 10/16 (oracle prefix stays 1/16; fragile-only rule still holds), so leave it unset for oracle-fidelity short-prompt use. `INF_DORY_BATCH_INT8=0` restores full f32 batch everywhere (2.87× on pp512).
2. **Token path for P1 5-token prompts** is kept (batch was slightly slower at m=5: 0.25 vs 0.23 s); P2 13-token prompts batch f32 (2.1–2.3× faster). Threshold is `INF_DORY_BATCH_MIN` (default 8).
3. **Snapshot overhead/memory**: saving a 53 MB snapshot costs ~33 ms and a 90 MB snapshot ~60 ms; short chats (one or two 20–45-token turns) are ~0.07–0.15 s slower with snapshots than fast int8 full replay, while long prompts / repeated prompts / multi-turn reuse win 5–26×. Snapshot cache memory is bounded by `INF_SNAP_CACHE_MIB`; for low-memory or short-chat use set `INF_DORY_SNAPSHOT=0`. GDP state is saved in f32 for exactness and dominates size at short contexts (~52 MB at L4).
4. **`last_loop`** keeps the token path (no batch, snapshots still usable with token segments); re-validated 4/4 exact.
5. No speculative decoding/draft support for Dory; `calibrate` remains MoE-only by design; only the niruai Q4_K_M pack is accepted.
6. Five ignored debug/benchmark/self-test harnesses remain in `dory2_gpu.rs` tests (`dory2_gpu_gemm_debug`, `dory2_gpu_batch_debug`, `dory2_gpu_layer_debug`, `dory2_gpu_longprompt`, `dory2_gpu_snapshot`); they are test-only and compile with the engine test binary.

## 7. Source files touched this round

- `crates/inferdna2-engine/src/dory2_gpu.rs` (batched prefill, GDP batch kernels, broadcast ops, snapshots/prefix reuse, self-tests; debug harnesses/test-only fields).
- `crates/inferdna2-engine/src/runner.rs` (Dory2 snapshot/restore/prefill-with-snapshots arms).
- `crates/inferdna2-serve/src/session.rs` (prefix-reuse gating for Dory GPU; `--loops`/`--dory-*` opts; extras subagent edits).
- `crates/inferdna2-cli/src/main.rs` (`--loops`, `--dory-gpu`, `--dory-cpu`, help; extras subagent edits).
- `crates/inferdna2-vulkan/src/lib.rs` (descriptor pool 4096 sets / 32768 descriptors).
- `shaders/dory2_elem.comp` (broadcast ops 16–21), new `shaders/dory2_gdp_{conv,delta,gnorm}_batch.comp`.
- `tools/ref/round142_report.md`, `tools/ref/round142_handoff.md`, `tools/ref/DELIVERABLES.md`.
