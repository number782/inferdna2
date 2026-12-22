# Round 83 handoff — Qwen4 CPU forward works end-to-end + CLI run

Goal: Qwen4 bring-up (goal-18dd0681, round 2/8). **Qwen4 now runs** via a CPU
reference backend (`Qwen4Cpu`) and CLI `run`; oracle-checked. Still far
slower than llama (CPU f32 scalar); Vulkan engine is next. Plan:
`docs/QWEN4_BRINGUP_PLAN.md`; oracle: `docs/QWEN4_ORACLE.md`.

## What landed
- **`crates/inferdna2-engine/src/qwen4_cpu.rs`** (new, ~750 lines):
  - `Qwen4Cpu::open(path)` -> `GgufSet::open` + `ModelConfig::from_gguf_set`;
    dequantizes all dense weights once to f32 via `dequantize_row` (4,948 MiB
    in 2.4 s: mHC norm/down/up + shared expert/router + attention/GDN/QSA/
    indexer + PLE + head mixer + Q6_K `output.weight`). Routed expert tensors
    stay mmap-backed; only the selected 8 experts per layer/token are
    dequantized from their raw tensor slice (covers all 13 quant formats in
    the file).
  - `step(token)` runs: embed BF16 row -> `hc=4` identical residual copies ->
    for l in 0..40: PLE (layer 1 only: `ple_rows_for_tokens` + `ple_embedding`
    + `ple_layer`) -> `mhc_mix` attn read -> `gdn_step` (30 layers) or
    `qsa_attention_step_hist` (10 layers; per-layer K/V history + `QsaKeyPool`)
    -> `mhc_combine` -> `mhc_mix` ffn read -> routed MoE top-8 + shared expert
    (sigmoid gate) -> `mhc_combine`; then `mhc_head_mix` -> `output.weight`
    logits. `reset()` resets token/conv/KV/delta state.
  - `qwen4exp.rs`: `qsa_attention_step_hist` now returns
    `(out, sel, mask, k_post_norm_rope, v_raw)`; public
    `qsa_attention_step` wrapper unchanged.
- **CLI `run`** (`main.rs`): before `Session::open`, `GgufSet` probe; if
  `cfg.arch == "qwen4exp"` call `run_qwen4_cpu` (greedy only, temp>0
  rejected; `--prompt/--prompt-ids/--ids-file/--raw/--max-new/--temp 0/
  --token-ids/--dump-logits/--stop-id/--stop`). Non-raw uses
  `Tokenizer::render_chat`. EOS from tokenizer. Prints same `[inferdna2]`
  prompt/gen timing lines.
- `lib.rs`: `mod qwen4_cpu; pub use qwen4_cpu::Qwen4Cpu;` + model config
  fields from round 82.

## Oracle verification (`docs/QWEN4_ORACLE.md`)
- Prompt `The capital of France is` ids `[760,6511,314,9338,369]`.
- Ours: `[11751,13,561,6511,314,9338,369,11751]`; llama b13413:
  `[11751,13,561,6511,314,9338,369,524]`. **Steps 1..7 exact.**
- Step 8 near-tie: ours `11751 -0.980`, `524 -1.109`; llama `524 -0.749`,
  `11751 -1.549`. Steps 1-7 top-5 logprobs within ~0.1-0.2 nats of llama
  (step1: 11751 -1.085 vs -1.107, 31586 -2.473 vs -2.356, 1259 -2.555 vs
  -2.593, 3750 -2.773 vs -2.863). Consistent with f32 CPU weights/activations
  vs llama quantized kernels; no divergence before the near-tie (all layer
  types exercised). Ignored test `qwen4_cpu_oracle_matches_llama` asserts
  steps 1..7 exact + step 8 in top-2 pair; passes in 75.3 s.
- `--dump-logits` after prompt: `11751 17.591288`, `31586 16.203773`,
  `1259 16.121675`, `3750 15.904111`, `7201 15.318502` (tokens `ĠParis`...).
- llama reference timing (b13413, Qwen4 shard1): `-t 16`: prompt 1956.5 ms/5
  (391 ms/tok, 2.56 t/s), decode 989.4 ms/8 (141 ms/tok, 7.07 t/s); `-t 8`:
  prompt 6277 ms/5 (1255 ms/tok), decode 984 ms/8. f32-KV run produced
  identical ids/logprobs (r83_llama_q4_f32kv_result.json). Load ~50 s cold,
  ~14 s warm.

## Timing (ours, CPU reference)
- Load 2.4 s; 5-token prompt 28.0 s (0.18 t/s); 8 gen 39.0 s (4.87 s/step,
  0.2 t/s); CLI wall 70.3 s. This is single-thread scalar f32 matvec; not
  competitive. Qwen4 is **working** but ~13x slower prompt-token and ~35x
  slower decode than llama (`-t 16`); the goal's "faster than llama" remains
  unmet until the Vulkan engine lands.

## Tests
- `cargo test --release --workspace` -> exit 0
  (`r83_workspace_tests.txt`): engine **43 passed + 6 ignored** (added ignored
  `qwen4_cpu_oracle_matches_llama`), gguf 7, model 1, serve 6, tokenizer 2.
- Ignored oracle: `cargo test --release -p inferdna2-engine
  qwen4_cpu_oracle_matches_llama -- --ignored --nocapture` -> 75.3 s pass.
- CLI: `inferdna2 run <shard1> --prompt 'The capital of France is' --raw
  --max-new 8 --temp 0 --token-ids --dump-logits` -> `r83_cli_qwen4_oracle.txt`.
- No leftover processes.

## Next round options
1. **Vulkan `Qwen4Engine`** (the speed path): reuse qwen35moe patterns for
   resident dense upload + expert arena/cache; GPU GEMVs for projections
   (including extra-IQ table/`dispatch_gemv_extra`), q35_conv/delta/q4_gnorm
   for GDN, mhc_*/ple_* kernels; host QSA selection/attention first (or GPU
   QSA later); MoE generic per-expert GEMV first, then fused/grouped
   kernels for IQ2_S/IQ3_XXS/IQ3_S and extra-IQ for IQ2_XXS/IQ2_XS/IQ1_M.
2. Wire `Runner::Qwen4`/Session/serve/chat once engine can run (CPU or GPU);
   currently only `run` is wired for qwen4exp.
3. Optionally make the CPU path multi-threaded/cached for faster parity
   debugging and to restore `bench`; but GPU is required to beat llama.

## Artifacts
`r83_build.err`/`r83_check.err`, `r83_cli_qwen4_oracle.txt`,
`r83_qwen4_cpu_oracle*.txt`, `r83_workspace_tests.txt`,
`r83_llama_q4_f32kv.{err,out}`, `r83_llama_q4_f32kv_result.json`,
`r83_llama_q4_f32kv_query.py`, `r83_oracle_top.py`, `round83_handoff.md`.
