# Goal round 3/16 — Dory 2.0 4B (`dory2`) in `inf`: phase 2, Vulkan GPU engine

Status: **Vulkan engine works end-to-end on the RX 6600M**: loads the niruai Q4_K_M pack, runs the full looped Dory 2.0 4B forward on GPU (prefill token-by-token + greedy decode), and is the **default `inferdna2 run` backend for `dory2`** (`--dory-cpu` / `INF_DORY_GPU=0` keeps the f32 CPU reference). Validated against the llama.cpp-fork oracle and the CPU reference:

- **3/6 oracle cases exact 16/16** (P1_L2, P2_L1, P2_L4); the other three first diverge **only at oracle fragile steps** (P1_L1 step 3 margin 0.170; P1_L4 step 7 margin 0.029; P2_L2 step 1 margin 0.095) — no confident-margin mismatch. `last_loop` smoke: P1 L4 first 8 ids match oracle (including fragile step 7).
- **Decode 3.3× faster than the fork CPU oracle** at every loop count (L1 25.0 vs 82.5 ms/tok; L2 35.2 vs 123.6; L4 55.7 vs 185.9), and 30–70× faster than the CPU reference.
- **Prefill now at parity-ish**: L1 0.12–0.13 s vs 0.111 s, L2 0.18 s vs 0.177 s, L4 0.28–0.28 s vs 0.266 s (token-by-token; batched prefill is the next round).
- `cargo test --release --workspace`: **209 passed / 0 failed / 32 ignored**; new ignored GPU tests: `dory2_gpu_validate`, `dory2_gdp_gpu_check`, `dory2_attn_gpu_check` (+ gdp bench).

Main: commit "Dory-in-inf phase 2" after `1b09532`. Model/oracle: `Dory2.0-4B-Q4_K_M.niruai.gguf` (774 tensors, 436 Q4_K / 32 Q6_K / 306 F32), fork `c7a200958` CPU oracle (see `round139_report.md`).

## 1. What landed

| Piece | Where |
|---|---|
| **GPU engine** `Dory2Gpu`: weight/vector upload, virtual schedule (KV slots, GDP slots, conditions), token forward (embed → 14 input → L×24 recurrent + seam/state → 14 output → norm → lm_head), greedy generate, validation harness | `crates/inferdna2-engine/src/dory2_gpu.rs` (~1600 lines) |
| **GDP GPU kernels**: conv4+SiLU history shift, Householder m=3 delta recurrence (L2-norm q/k, decay j=0, per-substep beta, state update), grouped RMSNorm+z-gate | `shaders/dory2_gdp_{conv,delta,gnorm}.comp`; `crates/inferdna2-engine/src/dory2_gdp_gpu.rs`; report `tools/ref/scan_work/dory_gpu/gdp/dory_gdp_gpu_report.md` |
| **NoPE GQA GPU kernels**: f16-RNE KV append (per-slot packed K/V), two-pass causal attention 24 q / 8 kv × hd128, scale 1/sqrt128, f16 q; bit-exact RNE f16 conversion (RADV packHalf2x16 is RTZ) | `shaders/dory2_{kv_append,attn}.comp`; `crates/inferdna2-engine/src/dory2_attn_gpu.rs`; report `tools/ref/scan_work/dory_gpu/attn/dory_attn_gpu_report.md` |
| **Elementwise / Q8_K emulation**: generic 16-op arena kernel; Q8_K activation round-trip (`quantize_row_q8_K_ref` mirror) before quantized matmuls so GPU sees the fork's `vec_dot_type=Q8_K` activations | `shaders/dory2_elem.comp`, `shaders/dory2_act_q8k.comp` |
| **GEMV reuse & scheduling**: generic Q4_K/Q6_K GEMVs from `FwdKernels`; 4-rows/wave Q4_K (`gemv_q4k_r4`) and 2-rows/wave Q6_K (`gemv_q6k_r2`) for out_dim ≥ 1024; Q8_K round-trip cached + shared across projection groups; independent GEMVs grouped without intermediate barriers (FiLM γ/β/gate, attn q/k/v, GDP q/k/v/z/α/β) | `dory2_gpu.rs` |
| **CLI**: `inferdna2 run <dory.gguf>` now defaults to Vulkan; `--dory-cpu` forces f32 reference; `--loops 1..4`, `--raw`/chat template, `--prompt-ids`/`--ids-file`, `--token-ids`, `--dump-logits` | `crates/inferdna2-cli/src/main.rs` (`cmd_dory2_cpu` → engine selected by flag/env; help updated) |
| **CPU ref**: `Dory2Cpu::conditions()` accessor so the GPU engine uses the exact Q8_K-emulated loop conditions | `crates/inferdna2-engine/src/dory2_cpu.rs` |

Memory: weights stay quantized in VRAM (~2.69 GB); f32 `vecs` (~? MB) + arena (~460 KB) + f16 KV (15 slots × 8 MB = 240 MB at ctx 4096) + GDP state 52 MB + logits 0.5 MB ⇒ **≈3.0 GB at ctx 4096** (fits 8 GB). Load (upload 2.69 GB + init) 3.7–4.3 s. `last_loop` uses 6 KV slots.

## 2. GPU validation (16 greedy tokens; raw, no BOS; oracle = fork CPU default repack)

Harness: `dory2_gpu_validate` (ignored; writes `tools/ref/scan_work/dory_gpu/out/<case>/{gen_ids.txt,logits.bin}` + `gpu_validate.json`; logs `validate5.log`). Default GPU config (r4 GEMV on, r4_min=1024, grouped GEMVs, Q8_K emu, per_loop).

| case | GPU ids vs oracle | first mismatch | oracle margin there | prefill max/rms vs oracle | rows max/rms vs oracle | time prefill / decode |
|---|---|---|---|---|---|---|
| P1_L1 | prefix **3**/16 | step 3 (oracle 10344) | **0.170** fragile | 0.497 / 0.104 | 25.6 / 3.40 (after flip) | 0.12 s / 25.0 ms/tok |
| P1_L2 | **16/16** | — | — | 0.594 / 0.136 | 1.19 / 0.171 | 0.18 s / 35.3 ms/tok |
| P1_L4 | prefix **7**/16 | step 7 (oracle 56411) | **0.029** fragile | 0.606 / 0.119 | 22.2 / 2.04 | 0.28 s / 55.7 ms/tok |
| P2_L1 | **16/16** | — | — | 0.553 / 0.107 | 0.731 / 0.123 | 0.32 s / 25.0 ms/tok |
| P2_L2 | prefix **1**/16 | step 1 (oracle 16491) | **0.095** fragile | 0.567 / 0.113 | 20.1 / 2.37 | 0.46 s / 35.2 ms/tok |
| P2_L4 | **16/16** | — | — | 0.605 / 0.147 | 0.691 / 0.124 | 0.72 s / 55.9 ms/tok |

- **Every first mismatch is at an oracle-listed fragile step** (margins 0.029–0.170; no non-fragile mismatch). After a fragile flip the context diverges, so later rows cascade.
- GPU vs CPU f32 reference (`dory2_ref` q8K): ids P1_L1 16/16, P2_L1 16/16, P2_L4 16/16; P1_L2 prefix 4 (CPU ref flips oracle fragile step 4 margin 0.111; GPU matched oracle), P1_L4 prefix 7, P2_L2 prefix 1 (GPU flips fragile step 1 margin 0.095). GPU logits vs CPU ref: prefill rms 0.11–0.25, rows rms 0.12–0.16 on matching trajectories — expected: Q8_K rounding at every matmul makes low-bit differences chaotic; both implementations sit in the same fragile-margin noise band vs the oracle (CPU ref vs oracle prefill rms 0.11–0.25). **Acceptance is logits + oracle fragile-margin rule, not bitwise.**
- Env `INF_DORY_GEMV_R4=0` (one-row/wave GEMVs) changes the fragile trajectory: P1_L1 prefix 12 (flip step 12 margin 0.040), P1_L2 16/16, P1_L4 step 7, P2_L1 step 1, P2_L2 step 1, P2_L4 16/16 — still all-fragile-only; r4 default is faster and gives 3/6 exact.
- `last_loop` (`INF_DORY_KV_MODE=last_loop`, 6 KV slots): P1 L4 first 8 ids `[6993,2613,4906,1429,42572,1034,1319,56411]` match the oracle's P1 L4 / P1_L4_lastloop ids (including fragile step 7). Full 16-token last_loop comparison is a follow-up.
- CLI smoke: `run <dory> --raw --prompt "The capital of France is" --max-new 16 --token-ids --loops 4` → prefill 281 ms, decode 55.7 ms/tok; `--ids-file gen/P2_L4/prompt_ids.txt` → **16/16 oracle ids**, 725 ms prefill + 55.7 ms/tok; chat `--prompt Hello --max-new 4 --loops 4` → `[22177,1033,3075,1710]` (= CPU chat L1 ids), 950 ms prompt (17 rendered tokens) / 55.8 ms/tok. `--dory-cpu` fallback works (P1 L1 653 ms/tok).

## 3. Performance vs fork CPU oracle (8 threads; same model)

| L | virtual | oracle prefill (5 tok) | **GPU prefill** | oracle decode | **GPU decode** | decode speedup |
|---|---|---|---|---|---|---|
| 1 | 52 | 0.111 s | **0.12–0.13 s** (P2 13 tok: 0.32–0.37 s) | 82.5 ms/tok (12.1 t/s) | **25.0 ms (40.0 t/s)** | **3.3×** |
| 2 | 76 | 0.177 s | **0.18 s** (P2: 0.46–0.50 s) | 123.6 ms (8.1) | **35.2 ms (28.4)** | **3.5×** |
| 4 | 124 | 0.266 s | **0.28 s** (P2: 0.72–0.80 s) | 185.9 ms (5.4) | **55.7 ms (17.9)** | **3.3×** |

Versus the CPU f32 reference (phase 1): prefill 1.5–10 s, decode 755–1831 ms/tok ⇒ GPU is ~10–110× faster.
GPU GEMV bandwidth is ~88–95 GB/s on the 5.3 GB/token L4 weight stream (Qwen35 decode reaches ~180 GB/s) — the main optimization headroom besides batching: small/medium projections + per-op barriers + Q8_K round-trips. GPU kernel breakdown: GDP conv/delta/gnorm = 11.6/17.6/2.1 µs per layer (validated); attention 0.3–2.5 µs at pos 0–64.

## 4. Remaining (next rounds)

1. **Batched prefill** (largest gap): prompt currently runs token-by-token ⇒ pp5 L4 0.28 s (oracle 0.266 s; 5% behind). Next: batch input/output-stack MLP/attention/GEMV over prompt tokens (existing Qwen35 int8/f32 GEMM patterns), keep GDP/conv sequential per token; target pp5 ≪ oracle and pp512 hardware-class. Even without batching, decode already wins 3.3×.
2. **GEMV throughput**: fuse/group small projections (GDP q/k/v/z/α/β already grouped; consider multi-projection kernels / wider r4+r8 / q8K-native GEMV) to approach ~150–180 GB/s; target L4 decode <40 ms.
3. **Serving/chat plumbing**: `inferdna2 serve`/`chat` (Session/Runner Dory backend), streaming, sampling (currently greedy only), EOS/stop, snapshots/prefix reuse, `--dump-logits` for all rows, real chat-template tool-call roundtrips.
4. `last_loop` full id matrix; polish exactness docs (oracle fragile table; r4/plain trajectories; maybe `INF_DORY_REF_GREEDY` to compare against CPU ref).
5. Then update DELIVERABLES/handoff, mark task-49 complete and goal complete when `run`/`chat`/`serve` are all validated on the deliverable machine.

## 5. Knobs / artifacts

- CLI: `--dory-gpu` (default), `--dory-cpu` (f32 ref), `--loops N`, `INF_DORY_KV_MODE=per_loop|last_loop`, `INF_DORY_CTX` (default 4096), `INF_DORY_GEMV_R4=0` (plain GEMVs), `INF_DORY_R4_MIN` (default 1024), `INF_DORY_GPU_PURE=1` (no Q8_K emu; diagnostics), `INF_DORY_GPU_TRACE=1` (load log).
- Build: `$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'; cargo build --release -j 4` (~30–60 s incremental; 7 new shaders). GPU tests under `python tools\ref\scan_work\gpu_lock.py <sec> -- ...` (compile first, lock only the run).
- Validation: `cargo test --release -p inferdna2-engine --lib dory2_gpu_validate -- --ignored --nocapture` (33 s; needs GPU lock); artifacts `tools/ref/scan_work/dory_gpu/{validate5.log,out/**,cli_*.log,gpu_validate?}`.
- Sub-agent reports: `tools/ref/scan_work/dory_gpu/gdp/dory_gdp_gpu_report.md`, `tools/ref/scan_work/dory_gpu/attn/dory_attn_gpu_report.md`; logs `final.log`/`run4.log`, `bench2.log`.
- Source: `crates/inferdna2-engine/src/{dory2_gpu.rs,dory2_gdp_gpu.rs,dory2_attn_gpu.rs,dory2_cpu.rs}`, `crates/inferdna2-cli/src/main.rs`, `shaders/dory2_*.comp`.

