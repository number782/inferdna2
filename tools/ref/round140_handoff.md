# Handoff — goal round 3/16 → round 4/16: Dory `inf` phase 3 (batched prefill, GEMV throughput, serve)

**Update (round 4/16): phase 3 is done — see `round141_report.md` / `round141_handoff.md`.** Prefill now beats the oracle too (pure-f32 default + lm_head skip + grouped GEMV), `last_loop` is 4/4 exact, and `chat`/`serve` work through `Runner::Dory2` / `Session::open_dory2`; the timing/priority notes below describe the round-3 starting point.

State: Qwen35-4B objective done (`151c57c`). Active deliverable: **Dory in inf** (task-49; `DELIVERABLES.md` item 2).
- Phase 1 (oracle/tokenizer/config/CPU ref/CLI) = `1b09532`; phase 2 (Vulkan GPU engine, GPU default) = this commit.
- Reports: `tools/ref/round139_report.md` (phase 1), `tools/ref/round140_report.md` (phase 2), sub-reports `tools/ref/scan_work/dory_gpu/{gdp,attn}/*_report.md`; oracle `tools/ref/scan_work/dory_oracle/`; CPU ref `tools/ref/scan_work/dory_ref/`; GPU artifacts `tools/ref/scan_work/dory_gpu/`.
- Model: `tools/ref/scan_work/dory_oracle/Dory2.0-4B-Q4_K_M.niruai.gguf` (2.69 GB; 436 Q4_K / 32 Q6_K / 306 F32; fixed 4B geometry). Engine only supports this geometry + Q4_K/Q6_K/F32 pack.

## Current GPU result (RX 6600M, default `--dory-gpu`)
- 3/6 oracle cases exact 16/16 (P1_L2, P2_L1, P2_L4); P1_L1 prefix 3 (fragile step 3, margin 0.170), P1_L4 prefix 7 (fragile step 7, 0.029), P2_L2 prefix 1 (fragile step 1, 0.095); every first mismatch at an oracle fragile step. `INF_DORY_GEMV_R4=0` gives an alternative all-fragile trajectory (P1_L1 prefix 12, P1_L2 16/16, P1_L4 7, P2_L1 1, P2_L2 1, P2_L4 16/16).
- Decode: L1 25.0 ms/tok (40 t/s), L2 35.2 (28.4), L4 55.7 (17.9) — 3.3× faster than fork CPU oracle (82.5/123.6/185.9 ms) and ~30–70× vs CPU ref.
- Prefill (token-by-token): P1 L1 0.12–0.13 s (oracle 0.111), L2 0.18 (0.177), L4 0.28 (0.266) → ~5–10% behind CPU oracle. P2 L4 0.72–0.80 s. This is the main perf gap.
- Memory: ~3.0 GB at ctx 4096 (weights 2.69 GB + f16 KV 15×8 MB×2=240 MB + GDP 52 MB + small); load 3.7–4.3 s. `last_loop` uses 6 KV slots; P1 L4 first 8 ids matched oracle including fragile step 7 (full 16 not yet compared).
- Tests: `cargo test --release --workspace` → 209 passed / 0 failed / 32 ignored. GPU validation: `dory2_gpu_validate`, `dory2_gdp_gpu_check`, `dory2_attn_gpu_check` (ignored; run under `gpu_lock`).

## Where the code is
- `crates/inferdna2-engine/src/dory2_gpu.rs`: `Dory2Gpu` (load, schedule, arena, sets, `forward_token`, `generate_greedy`, `dory2_gpu_validate` test). Arena offsets at top; GEMV helper `gemv_core`/`gemv`/`gemv_group`; `actq_round` Q8_K emulation + cache; elementwise `elem`; RMSNorm via `FwdKernels.rmsnorm`; `run_layer` per kind; loop driver in `forward_token`.
- `crates/inferdna2-engine/src/dory2_gdp_gpu.rs` + `shaders/dory2_gdp_{conv,delta,gnorm}.comp`: contracts in report (conv grid 44, delta grid 96/local 32, gnorm grid 8/local 128; all push 0; STATE GPU layout `[h][sk][sv]`, opaque; HIST conv history).
- `crates/inferdna2-engine/src/dory2_attn_gpu.rs` + `shaders/dory2_{kv_append,attn}.comp`: kv_append grid 8/local 64/push pos; attend grid 24/local 32/push (pos,max_ctx); f16 RNE; bindings as in root sets.
- `crates/inferdna2-engine/src/dory2_cpu.rs`: CPU f32 reference + oracle harness + `conditions()` accessor (GPU loads conditions from it; `INF_DORY_PURE_F32=1` etc).
- `shaders/dory2_elem.comp` (16 ops; 5 bindings arena×4 + vecs; push 40 B), `shaders/dory2_act_q8k.comp` (Q8_K round-trip; bindings X,Q; push n).
- CLI: `cmd_dory2_cpu` in `crates/inferdna2-cli/src/main.rs` (name kept; runs GPU by default; `--dory-cpu`/`INF_DORY_GPU=0` for CPU ref); env `INF_DORY_LOOPS`, `INF_DORY_KV_MODE`, `INF_DORY_CTX` (default 4096), `INF_DORY_GEMV_R4=0`, `INF_DORY_R4_MIN` (1024), `INF_DORY_GPU_PURE=1`, `INF_DORY_GPU_TRACE=1`.

## Round 4 priorities
1. **Batched prefill** (biggest gap): run prompt chunks through input stack/output stack in parallel across tokens (MLP + QKV/O projections via GEMM; attention prefill causal with f16 KV; keep GDP conv/delta and loop seams per token in order; each virtual layer's KV slot gets all prompt K/V before attention, as in CPU prefill `attn_forward` batch). Reuse `FwdKernels` `gemm_i8_*` or write f32-x Q4_K/Q6_K GEMM (Q8_K activation emulation per row if exactness requires; otherwise pure-f32 prefill may flip fragile steps — validate). Target: pp5 P1 L4 < 0.2 s (beat oracle 0.266), pp512 useful. If full batching is too big, first cut per-token cost: multi-projection fused GEMV for GDP (q/k/v/z/α/β) and attention (q/k/v), or wider r4/r8 kernels; current weight bandwidth ~88–95 GB/s vs ~180 GB/s in Qwen35 decode.
2. **Serve/chat plumbing** for Dory: `Session`/`Runner` integration or a dedicated Dory session in `inferdna2-serve` so `run --prompt`/`chat`/`serve` work with sampling (currently greedy only in Dory engines), streaming, stop/EOS, `--dump-logits` all rows, snapshots/prefix reuse. Default `run` is already GPU; `chat`/`serve` currently do not recognize `dory2` outside the run path.
3. `last_loop` full 16-token compare (P1/P2 × L2/L4); `kv_mode` in CLI help; `--loops` override validation; CPU-ref env (`INF_DORY_EMU_*`) unchanged.
4. Exactness bookkeeping: keep the oracle fragile table (`round139_report.md` §3: P1_L1 2:0.227,3:0.170,12:0.040; P1_L2 4:0.111,9:0.028,11:0.143,12:0.040; P1_L4 7:0.029; P2_L1 1:0.054,10:0.189; P2_L2 1:0.095,10:0.197; P2_L4 10:0.223). Report ids + row logits; never claim non-fragile mismatch as acceptable. `dory2_gpu_validate` already compares both oracle and CPU ref (prefill + rows, ids prefix/all).
5. Validation matrix for the final deliverable: `run` raw (P1/P2 × L1/2/4, 16 tokens), chat (think on/off), `serve` completion, pp5/pp16/pp64/pp512 + tg16/64/128 timings vs CPU oracle/fork; tests; update `DELIVERABLES.md`, report/handoff, commit/push. Then mark task-49 complete (Dory done); goal objective completes when Dory is working + documented (Qwen35 already done).

## Commands
- Build: `$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'; cargo build --release -j 4` (~30–60 s incremental; shader edits re-run build.rs for all shaders).
- GPU validate: compile first (`cargo test --release -p inferdna2-engine --lib --no-run`), then `python tools\ref\scan_work\gpu_lock.py 300 -- cargo test --release -p inferdna2-engine --lib dory2_gpu_validate -- --ignored --nocapture` (~33 s; drop engine between loop counts to free VRAM — test does this).
- GPU GDP/attn unit tests: `dory2_gdp_gpu_check`, `dory2_attn_gpu_check` (under gpu_lock).
- CLI: `target\release\inferdna2.exe run tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf --raw --prompt "The capital of France is" --max-new 16 --token-ids --loops 4` (GPU default); `--dory-cpu` for CPU ref; `--ids-file tools\ref\scan_work\dory_oracle\gen\P2_L4\prompt_ids.txt`.
- Oracle rerun: `run_oracle_matrix.py` in `tools/ref/scan_work/dory_oracle/` (fork binaries in `llama.cpp/build/bin/`).
- Pitfalls: running two `Dory2Gpu` instances exceeds 8 GB (each ~2.6 GB weights + buffers); test drops old engine (Vulkan device destroy frees VRAM). If a test is run from `crates/inferdna2-engine` with relative `INF_DORY_OUT`, delete the accidental `crates/inferdna2-engine/tools/` scratch before commit. Keep GPU runs under `gpu_lock.py`; always compile before taking the lock. User/prior untracked files `stock-dory-basalt-ada-handoff-eOnoes.md`, `tools/ref/pyroclast_research.md` stay untracked.
