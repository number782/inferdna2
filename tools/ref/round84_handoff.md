# Round 84 handoff — Qwen4 CPU forward parallelized (bit-identical)

Goal: Qwen4 bring-up (goal-18dd0681, round 3/8). Qwen4 CPU now runs with
parallel matvecs; logits/ids unchanged. Still far from llama; Vulkan
`Qwen4Engine` is the next required step. Plan: `docs/QWEN4_BRINGUP_PLAN.md`;
oracle: `docs/QWEN4_ORACLE.md`.

## What landed
- `crates/inferdna2-engine/src/qwen4exp.rs`:
  - `qwen4_threads()` (`INF_QWEN4_THREADS`, default available logical CPUs,
    clamp 1..16).
  - `matvec_rows_par(w,out_dim,in_dim,x,nt)`: rows chunked over
    `std::thread::scope` for matrices >=2M MAC; per-row accumulation order
    unchanged (bit-identical). `matvec_rows` delegates to it, so `gdn_step`,
    `qsa_attention_step_hist` and refs use it automatically.
- `crates/inferdna2-engine/src/qwen4_cpu.rs`:
  - `mhc_mix_par` / `mhc_head_mix_par` using `matvec_rows_par` (same per-row
    order as `mhc_mix` / `mhc_head_mix`).
  - head `output.weight` matvec via `matvec_rows_par`.
  - `moe_layer`: 8 routed experts fanned out on `std::thread::scope` workers
    (each dequantizes its own expert slice from the mmap and runs gate/up/
    down); results accumulated back in slot order => bit-identical.
  - stage timers under `INF_QWEN4_CPU_TRACE` (`ple`, `attn`, `ffn_mix+head`,
    `moe`, `comb`).

## Measurements
- CLI oracle (`The capital of France is`, `--raw --max-new 8 --temp 0
  --token-ids --dump-logits`):
  - wall **43.5 s** (was 70.3 s); load 2.4 s; prompt **16.45 s** (was 28.0);
    gen **23.76 s = 2.97 s/step** (was 4.87).
  - ids/logits unchanged: `[11751,13,561,6511,314,9338,369,11751]`; top5
    logits `11751 17.591288`, `31586 16.203773`, `1259 16.121675`,
    `3750 15.904111`, `7201 15.318502`.
- Stage profile per token (16 threads): **attn 0.68 s, ffn_mix+head 0.30 s,
  MoE 2.41 s**, ple 0.01 s. With `INF_QWEN4_THREADS=1`: step 3.89 s
  (attn 1.01, ffn+head 0.45, MoE 2.41). MoE does not scale: only 8 expert
  workers, and each does scalar `dequantize_row` + sequential matvecs
  (about 1 GB compressed experts read and ~4 GB f32 temporaries written per
  token) => dequant/memory bound.
- vs llama b13413 `-t 16` (prompt 391 ms/tok, decode 141 ms/tok): ours ~8.4x
  slower per prompt token, ~21x slower per decode step. CPU wall reached:
  dense f32 ~9 GiB read/token + expert dequant. GPU engine required.
- Oracle ignored test: **46.0 s** (was 75.3), passes (steps 1..7 exact, step 8
  top-2 near-tie).

## Tests
- `cargo test --release --workspace` exit 0 (`r84_workspace_tests.txt`):
  engine **43 passed + 6 ignored**, gguf 7, model 1, serve 6, tokenizer 2.
- `cargo test --release -p inferdna2-engine qwen4_cpu_oracle_matches_llama --
  --ignored --nocapture` -> 46.0 s pass (`r84_qwen4_cpu_oracle.txt`).
- CLI log `r84_cli_qwen4_par.txt`; trace with `INF_QWEN4_CPU_TRACE=1`.
- No leftover processes.

## Next (round 4): Vulkan `Qwen4Engine`
Recommended path (see `docs/QWEN4_BRINGUP_PLAN.md`):
1. **Hybrid / GPU-first token engine**: resident quantized dense weights in
   VRAM (mHC, GDN/QSA projections, shared expert, router; ~2 GB) + Q6_K head
   (0.42 GB) + host-imported expert arena (~11.5 GB, qwen35moe
   VirtualAlloc+import_host_buffer) + per-layer scratch/cache (3.5-4 GB);
   token embedding host-gathered (or VRAM), PLE table mmap/host only.
2. Reuse `dispatch_gemv` (+ `dispatch_gemv_extra` for IQ2_XXS/IQ2_XS/IQ1_M),
   `mhc_*`, `ple_*`, `q35_conv`/`q35_delta`/`q4_gnorm`, `q35_shexp_add`.
   For bring-up keep QSA selection/attention + router top-k + GDN state on
   host (short-context QSA is cheap) or port incrementally; MoE routed
   experts via fused `moe_gate_up_silu_iq`/`moe_down_accum_iq` for
   IQ2_S/IQ3_XXS/IQ3_S layers and generic/extra kernels for the remaining
   formats, or per-expert `dispatch_gemv` into scratch first.
3. Wire `Runner::Qwen4` + `Session`/serve/chat/bench (Session must open
   `GgufSet` for qwen4exp) and reuse the CLI oracle args.
4. Target: decode < 141 ms/tok and prompt < 391 ms/tok (llama `-t 16`);
   then grouped MoE / QSA GPU / MTP.

## Artifacts
`r84_build.err`, `r84_check.err`, `r84_cli_qwen4_par.txt`,
`r84_qwen4_cpu_oracle.txt`, `r84_workspace_tests.txt`, `round84_handoff.md`.
