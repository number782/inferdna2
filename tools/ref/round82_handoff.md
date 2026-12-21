# Round 82 handoff — Qwen4 bring-up foundations + llama reference oracle

Goal: Qwen4-35B-A3B bring-up (goal-18dd0681, round 1/8). **No forward engine
yet**; this round cleared four small blockers and captured a parity oracle so
the next round can start `Qwen4Engine` directly. Plan:
`docs/QWEN4_BRINGUP_PLAN.md`; oracle: `docs/QWEN4_ORACLE.md`.

## Landed
- `crates/inferdna2-model/src/lib.rs`: `Qwen4Config` fields `rope_dim`,
  `rope_sections`, `kpool`; parsed from `rope.dimension_count` (64),
  `rope.dimension_sections` ([11,11,10,0]), and `kpool = first
  attention.compress_ratios > 1` (4). Fixture + assertions updated
  (`rope_dim=64`, sections, `kpool=4`).
- `crates/inferdna2-engine/src/qwen4exp.rs`: `mhc_head_mix` CPU ref
  (`output_hc_norm` 8192 / `output_hc_down` [256,8192] / `output_hc_up`
  [8192,256], no inject rows, 1/hc lo scale, SiLU, sigmoid gate, mean over
  streams); test `mhc_head_mix_matches_mix_without_inject` equals `mhc_mix`
  with zero inject rows. `qwen4exp` test config helper updated.
- `crates/inferdna2-engine/src/lib.rs`: `iq_extra_ty_code` (IQ2_XXS 0,
  IQ2_XS 1, IQ1_M 2), `extra_iq_table_bytes` (5666 u32 = 22,664 B; packed
  KSIGNS/KMASK/IQ2XXS/IQ2XS/IQ1S from `inferdna2_gguf::iq_tables::
  extra_table_words`), `dispatch_gemv_extra` (expects a W/X/O/T descriptor
  set with `kernels.gemv_iq_extra`; push [w_off,in_dim,out_dim,code], grid
  rows). Test `extra_iq_dispatch_table_size_and_codes` in qwen4exp.
- `docs/QWEN4_ORACLE.md`: llama.cpp b13413 llama-server reference
  (`-m shard1 -c 512 -t 8 -ngl 99 --no-warmup`), captured in
  `tools/ref/r82_llama_q4_result.json` (gitignored; summary tracked).
  - ready 49.3 s; prompt eval 6277.23 ms / 5 tokens (1255.45 ms/tok, 0.80 t/s);
    eval 984.22 ms / 8 (140.60 ms/tok, 7.11 t/s); total 7261.45 ms / 13.
  - prompt `The capital of France is` (ids [760,6511,314,9338,369]) ->
    ids `[11751,13,561,6511,314,9338,369,524]`, tokens
    ` Paris`,`.`,` The`,` capital`,` of`,` France`,` is`,` not`; logprobs
    `[-1.1066,-0.5572,-1.5937,-0.1376,-0.0193,-1.3365,-0.0361,-0.7493]`;
    text ` Paris. The capital of France is not`.
  - blk.40 MTP tensors ignored; PLE table loaded from shard 2 automatically.
  - Note: r69 one-shot llama-completion was 0.45 tok/s; server run is 7.11 t/s.
    Both CPU-bound on 8 GB VRAM; use server as baseline.

## Verification
- `cargo test --release --workspace` -> exit 0
  (`r82_workspace_tests.txt`): engine **43 passed + 5 ignored** (previous 41 +
  head-mixer + extra-IQ tests), gguf 7, model 1, serve 6, tokenizer 2.
- Model metadata test passes; no GPU run needed this round (oracle uses llama
  server, not ours). No leftover processes.

## Next (round 2)
1. `Qwen4Engine` skeleton in a new `qwen4.rs` (or extend `qwen4exp.rs` for
   weight mapping): open via `GgufSet` (all current engines take single
   `Gguf`; Session/CLI must accept split shards), map resident weights
   (token_embd BF16, output Q6_K, mHC, attention/GDN/indexer, shared expert,
   PLE table mmap/gather), expert arena + per-layer cache with variable
   per-layer formats, extra-IQ table buffer + W/X/O/T sets.
2. First token path: embed BF16 -> PLE layer 1 -> mHC read/mix -> (GDN/QSA) ->
   mHC combine -> mHC read -> MoE (router + shared + routed) -> combine ->
   head mHC mix -> lm_head Q6_K -> compare logits/ids to oracle.
3. Then GDN/QSA/MoE correctness + single-token speed vs llama (140.6 ms/tok
   baseline); batched prefill/grouped MoE and MTP later.

## Artifacts
`r82_build.err` (if any), `r82_check.err`, `r82_workspace_tests.txt`,
`r82_llama_q4.err/.out`, `r82_llama_q4_query.py`, `r82_llama_q4_result.json`,
`r82_llama_q4_oracle.txt`, `docs/QWEN4_ORACLE.md`,
`docs/QWEN4_BRINGUP_PLAN.md`, `round82_handoff.md`.
