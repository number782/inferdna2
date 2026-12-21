# Round 67 handoff — engine flow / capability registry

## What landed (no inference change)
- `docs/ENGINE_FLOW.md`: architecture thesis; flow `probe_features -> build_flow -> resolve -> report`;
  capability/reuse matrix; status vocabulary; qwen35moe + qwen4exp examples; rules for adding
  model / quant format / block / optimization; sequence.
- `crates/inferdna2-engine/src/capabilities.rs` (exported from `lib.rs`):
  - `Status { Fast, Generic, Partial, Missing }`, `ModuleCard`.
  - `module_cards()`: ~40 cards keyed by capability (formats, arches, location, status, notes).
  - `probe_features(GgufSet) -> ModelFeatures`: arch/blocks/MTP, mHC, full/GDN/QSA counts, MoE
    experts/top-k/shared, expert formats per direction, PLE/indexer, token/output/GDN/attention
    formats, quant histogram, shards/MiB.
  - `resolve(cap, formats, arch) -> Resolved`: per-format best card, weakest covered status wins,
    uncovered formats -> partial/missing, arch-scoped wiring.
  - `build_flow(&ModelFeatures) -> Vec<FlowStep>`; `flow_report(GgufSet)` / `flow_lines`.
  - `FlowReport::render_lines`: features + numbered flow table (stage/status/need/ref/method/
    reuse/notes) + gaps + next/reuse plan.
- `crates/inferdna2-cli/src/main.rs`: `inferdna2 flow <model.gguf>` (alias `plan`); help updated.
- Tests: +2 in `capabilities.rs` (grouped MoE resolver gaps per arch; qwen4 flow missing/partial
  statuses). Workspace pass: engine 24, gguf 7, model 1, serve 4, tokenizer 1.
- Docs updated: M6_RESULTS §2.71 Round 67 + flags §2.72 + round log; ARCHITECTURE ADR-10;
  REQUIREMENTS / IMPLEMENTATION_PLAN Round 67; STRETCH_STATUS §5; m6_validation; README rounds 1-67.

## Key finding (the "batch experts" path, concretely)
`moe.rs` ALREADY has grouped-by-expert prefill:
- `encode_expert_group` builds token lists per expert; `gather_rows` gathers x rows;
  grouped GEMM + `moe_group_accum`; host-imported expert arena + profile + slot buffers +
  transfer-queue overlap.
- Supported grouped formats in `moe.rs`: Q4_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS
  (`gemm_iq2s_n64` also supports IQ2_S with `ty=1`; `gemm_iq4xs_n64` for IQ4_XS down).
- qwen35moe experts: gate/up IQ2_S, down IQ3_XXS (37 layers) / IQ4_XS (3 layers).
  So the path is: add IQ2_S (`ty=1`) branch to the grouped IQ selection; port the grouped
  prefill (token lists + gather + grouped GEMM + accum) and its layer-major macro-chunk schedule
  into qwen35moe (reusing staging/overlap logic), not write kernels from scratch.
  Note: chunk-local staging overlap is why naive grouped batching can regress; layer-major
  macro-chunk + overlap is needed (see prior analysis in handoff64/65).
- qwen4exp grouped formats: {IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS}; moe.rs pattern covers
  Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS only. Need grouped IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S added
  (extra IQ tables; `gemm_iq2s_n64` handles IQ2_S).

## Flow outputs (logs)
`tools/ref/r71_flow_q35moe.txt`, `r71_flow_qwen4.txt`, `r71_flow_qwen3moe.txt`,
`r71_flow_dense.txt`, `r71_build.err`.
- qwen35moe: full=10 gdn=30 moe=40 (8/256, IQ2_S/IQ3_XXS/IQ4_XS, shared Q6_K, mtp);
  `moe.grouped` partial [missing IQ2_S]; fallback generic; cache + chunk-16 batch + MTP parity.
- qwen4exp: 2 shards, 912 tensors, 35,560 MiB; mHC 4/256, full=10 gdn=30 qsa=10, moe=40 8/256
  (IQ1_M/IQ2_S/IQ2_XS/IQ2_XXS/IQ3_S/IQ3_XXS, shared Q8_0), ple + mtp; engine/indexer-select/
  expert-cache/schedule/MTP missing; mHC/PLE/GDN/QSA/head/state/grouped-MoE partial; missing
  grouped IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S.
- Qwen3-30B-A3B-IQ3_XXS: grouped MoE + host arena fast; only generic per-token fallback; next
  "fast path complete". Dense Qwen3-0.6B-Q4_K_M: gaps none.

## Next steps
1. Implement grouped IQ MoE reuse: add IQ2_S to `moe.rs` grouped path (`gemm_iq2s_n64`, ty=1)
   and port grouped prefill + layer-major macro-chunk to qwen35moe; benchmark qwen35moe p2 read
   vs round 66 (2887 ms) and llama (~1480 ms); keep decode + plain-prefill ids exact.
2. Extract the shared runtime (WeightStore/placement, ExpertCache+staging, KV/state stores,
   batched/layer-major scheduler) out of qwen35moe.rs/moe.rs; port one arch at a time.
3. Recipes on the runtime; qwen4exp first new recipe: wire mHC/PLE/GDN/MoE/head/state primitives,
   add QSA selection + sparse GQA GPU attention, grouped IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S,
   expert cache/arena; validate greedy ids/text vs llama b13413 qwen4 (` Paris.` on 5-token
   "The capital of France is"; llama load 48.7 s, ~1.08 t/s read, 0.45 t/s write).

## Environment reminders
- `cargo build --release 2> tools\ref\rNN_build.err`; `cargo test --workspace` (redirect/Select-String).
- `inferdna2 flow <model>`; `inferdna2 q4 <shard1>`; `inferdna2 tok <model> <text>`.
- qwen35moe model: `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf`.
- qwen4: `S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`.
- Qwen3-30B: `models\Qwen3-30B-A3B-IQ3_XXS.gguf`; reference qwen4 graph:
  `S:\tandem.cpp\src\models\qwen4exp.cpp`; tensor map `tools\ref\r42_q4_tensors.txt`.
- No processes left running; temp artifacts only under `tools\ref\`.
