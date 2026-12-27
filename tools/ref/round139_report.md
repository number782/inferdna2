# Goal round 2/16 — Dory 2.0 4B (`dory2`) in `inf`: phase 1 (oracle, tokenizer, config, CPU reference, CLI)

Status: **phase 1 COMPLETE — `dory2` models now load, tokenize/render chat, and run greedy generation through `inferdna2` on CPU, validated against the llama.cpp-fork oracle.** The Vulkan GPU engine is the next phase (round 3+). Main: commit `Dory-in-inf phase 1` directly after Qwen3.5 final `151c57c`. Deliverable: task-49 / `tools/ref/DELIVERABLES.md` item 2.

Model: `Dory2.0-4B-Q4_K_M.niruai.gguf` (repo `niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` @ `6f16393c`; 2,693,927,648 B; sha256 `33983d7e…ddd99`; 774 tensors: 436 Q4_K / 32 Q6_K / 306 F32). Oracle: `shan18/llama.cpp` `nemotron-academia` @ **`c7a2009584dce855eb7dece379010e89f1ceb521`** (PR #32766), built CPU-only with VS18 + Ninja on this machine (`-ngl 0`, 8 threads, 8 tokens; no NVIDIA/WSL needed). GGUF truth: `num_loops=4`, **`recurrent_kv_cache_mode=per_loop`**, 52 physical = 14 input + 24 recurrent + 14 output, 23 GDP (`M`) / 23 relu2 MLP (`-`) / 6 NoPE GQA (`*` at 5,12,19,26,33,42), 15 KV slots at L=4, 56 GDP states at L=4. (Handoff corrections: 23/23/6 not 22/24/6; GDP layers exist in all stacks; per-layer GDP tensors, no fused `gdp_in`/`attn_qkv`; conditions computed in FP32 graph, not host FP64.)

## 1. What landed

| Piece | Where | Evidence |
|---|---|---|
| **Oracle** (fork CPU): tokenization, chat renders, greedy ids + per-step f32 logits for P1/P2 × L=1/2/4 + `last_loop`; fragile-margin table | `tools/ref/scan_work/dory_oracle/` (`oracle_report.md`, `oracle_summary.json`, `gen/`, `tok/`, `logits/`) | Fork build at c7a200958; independent cross-check with `llama-completion`, `llama-server`, `llama-debug`; deterministic repeats bitwise |
| **Tokenizer** `pixtral` (TEKKEN regex from c7a200958, `ignore_merges=true`, no BOS, special-token handling) + Dory chat template (`think` on/off) | `crates/inferdna2-tokenizer/src/lib.rs`; report `tools/ref/scan_work/dory_tok/dory_tok_report.md` | **86 prompts / 109 prompt-model pairs, 0 mismatches** vs `llama-tokenize`; chat prompt bytes/ids byte-identical (93/100/120/127 B); 16 tokenizer tests pass |
| **Config + full tensor-map validation** `dory2` | `crates/inferdna2-model/src/lib.rs` (`Dory2Config`, `ModelConfig::from_gguf` dory2, `validate_dory2`, schedule/KV-slot helpers, ignored real-GGUF test) | Real niruai GGUF: 774 tensor shapes validated; `virtual_layers(4)=124`, `n_kv_slots(4)=15` (per_loop); model tests pass |
| **CPU f32 reference** (full looped schedule, prefill + greedy decode, per-virtual-layer GDP/conv state, per-loop KV, loop conditioning/FiLM/adapter/gate/seams, relu2 MLP, NoPE GQA, GDP Householder m=3, grouped RMSNorm+`ssm_out`, lm_head) | `crates/inferdna2-engine/src/dory2_cpu.rs` (`Dory2Cpu`, `Dory2GenResult`); report `tools/ref/scan_work/dory_ref/dory_ref_report.md` | Matches oracle: **4/6 runs 16/16 ids** (P1_L4, P2_L2, P2_L4 + P1_L1/P2_L1 15/16, P1_L2 prefix 4); every first mismatch is at an oracle-listed **fragile** near-tie; 6/6 prefill top1 ✓ |
| **CLI** `inferdna2 run <dory.gguf> ... --loops N` (raw + chat template; `--token-ids`, `--ids-file`, `--prompt-ids`, `--dump-logits` + `INF_LOGITS_OUT`) | `crates/inferdna2-cli/src/main.rs` (`cmd_dory2_cpu`) | `run dory --raw P1 --loops 4 --max-new 16 --token-ids`: ids **16/16 equal to oracle**; chat smoke `--prompt Hello --loops 1`: `Hello! How can` (17-token rendered prompt = oracle prompt ids) |
| **Docs/reports** | this file, `tools/ref/round139_handoff.md`, `tools/ref/DELIVERABLES.md`, `tools/ref/round138_*.md` | — |

Tests: `cargo test --release --workspace` → **PASS: 209 passed / 0 failed / 28 ignored** (`tools/ref/scan_work/dory_round_tests.log`; +6 new tests: 5 tokenizer, 1 model; 2 new ignored: model real-GGUF, engine oracle-ref).

## 2. Oracle greedy ids (raw, no BOS, 16 new tokens)

| run | oracle ids | matcher |
|---|---|---|
| P1 L=1 | `6993 2613 4906 10344 1010 1045 1429 1784 8961 1307 5498 1395 7893 2613 4906 12819` | ref 15/16, flip at step 12 |
| P1 L=2 | `6993 2613 4906 1429 42572 1034 1319 3265 8961 1307 5498 1456 1034 100416 1307 5498` | ref 4/16, flip at step 4 |
| P1 L=4 | `6993 2613 4906 1429 42572 1034 1319 56411 1456 1045 1429 1784 8961 1307 5498 1395` | ref **16/16**, CLI **16/16** |
| P2 L=1 | `2156 1486 1261 6552 8401 8876 1424 5691 1046 3264 1880 1261 38462 5759 1321 20127` | ref 15/16, flip at step 1 |
| P2 L=2 | `2156 16491 1261 6552 8401 8876 1424 5691 1046 3264 1486 4629 1394 1853 61549 1321` | ref **16/16** |
| P2 L=4 | same as P2 L=2 | ref **16/16** |

Prompts: P1 `"The capital of France is"` → `[1784,8961,1307,5498,1395]`; P2 `"Once upon a time, in a small village by the sea,"` → `[23322,6610,1261,2142,1044,1294,1261,3709,11525,1536,1278,11196,1044]`.

## 3. Exactness result and why the 3 mismatches are fragile-only

CPU reference vs oracle (`compare_final.md`):

| case | ids | first mismatch | oracle top1−top2 margin there | prefill top1 | prefill max|Δ| / rms | row max / rms |
|---|---|---|---|---|---|---|
| P1_L1 | 15/16 | step 12: oracle 7893 vs ref 10874 | **0.040** (fragile) | ✓ | 0.554 / 0.112 | 6.14 / 0.305 |
| P1_L2 | 4/16 | step 4: oracle 42572 vs ref 1784 | **0.111** (fragile) | ✓ | 0.651 / 0.151 | 27.0 / 3.20 |
| P1_L4 | **16/16** | — (matched fragile step 7 margin 0.029) | — | ✓ | 0.617 / 0.167 | 0.744 / 0.128 |
| P2_L1 | 15/16 | step 1: oracle 1486 vs ref 16491 | **0.054** (fragile) | ✓ | 0.763 / 0.254 | 9.31 / 0.858 |
| P2_L2 | **16/16** | — (matched fragile steps 1:0.095, 10:0.197) | — | ✓ | 0.547 / 0.112 | 0.775 / 0.120 |
| P2_L4 | **16/16** | — (matched fragile step 10:0.223) | — | ✓ | 0.592 / 0.112 | 0.711 / 0.109 |

- **Total 82/96 ids, 4/6 runs exact, 6/6 prefill top1; no mismatch at a confident-margin step** (all first mismatches are at oracle-declared fragile steps; after a flip the context diverges so later steps cascade).
- **Q8_K/f16 emulation is required for the reference**: pure f32 gives P1_L1 3/16 (flips fragile step 3, margin 0.170). Default emulates the fork's CPU numerics (`Q8_K` activation quant for Q4_K/Q6_K matmuls incl. lm_head, f16 KV, f16 attention q, f16 lm_head activation); `INF_DORY_PURE_F32=1` disables (diagnostic). Residual logit gap is low-bit kernel/repack noise: oracle's own default-repack vs `--no-repack` differs by prefill max 0.571 / rms 0.117, rows 0.751 / 0.127; the ref sits ~equidistant from both (P1_L4 ids 16/16 against both).
- Oracle fragile steps (top1−top2 < 0.25): P1_L1 (2:0.227, 3:0.170, 12:0.040), P1_L2 (4:0.111, 9:0.028, 11:0.143, 12:0.040), P1_L4 (7:0.029), P2_L1 (1:0.054, 10:0.189), P2_L2 (1:0.095, 10:0.197), P2_L4 (10:0.223). P2_L2 vs P2_L4 ids are identical while row0 logits differ by 1.085 — natural L2/L4 variation exceeds the ref's logit error.
- `last_loop`: implemented in `dory2_cpu`; P1_L2 prefill logits **bitwise equal** to per_loop (matching oracle); full last_loop id comparison is a follow-up.

## 4. Speed / memory (reference only; GPU engine next)

Inf CPU f32 ref (8 threads; scalar row-dequant, no AVX2): P1 prefill **1.51 / 2.90 / 4.66 s** at L=1/2/4; P2 **4.22 / 6.18 / 10.00 s**; decode **755 / 1136 / 1831 ms/tok** (P2 787 / 1143 / 1829). Flat CLI run P1_L4: prefill 3.94 s, decode 1.89 s/tok, ids exact. Oracle CPU: prefill 0.11/0.18/0.27 s, decode 12.1/8.1/5.4 tok/s (83/124/186 ms/tok); inf ref is ~9–10× slower (expected; GPU target). Memory: weights stay mmap-quantized 2.69 GB; f32 state at L4 ≈ 44 MB GDP + 7.6 MB conv + 7.9 MB KV (max_ctx 64) + few MB activations. Oracle peak RSS 3.8–4.0 GiB with repack (2.8 GiB `--no-repack`), fits 8 GB.

## 5. Knobs / files

- CLI: `inferdna2 run <dory.gguf> --raw --prompt TEXT --max-new N --token-ids --loops L` (or `--prompt-ids`/`--ids-file`); omit `--raw` to render the Dory chat template (`--think` selects thinking); `--dump-logits` prints top-5 and writes first-step f32 logits to `INF_LOGITS_OUT`; `INF_DORY_LOOPS`, `INF_DORY_KV_MODE=per_loop|last_loop`, `INF_DORY_THREADS`.
- Engine env: `INF_DORY_PURE_F32=1` (pure f32), `INF_DORY_EMU_QUANT|EMU_KV|EMU_Q=0`, `INF_DORY_EMU_ACT=1..4`, `INF_DORY_GGUF` (default niruai path), `INF_DORY_CASES`/`INF_DORY_GEN`/`INF_DORY_OUT`/`INF_DORY_RESULTS` for the ignored validation test (`cargo test -p inferdna2-engine --release --lib dory2_ref_validate -- --ignored --nocapture`).
- Core files: `crates/inferdna2-engine/src/dory2_cpu.rs` (~84 KB), `crates/inferdna2-engine/src/lib.rs`, `crates/inferdna2-model/src/lib.rs`, `crates/inferdna2-tokenizer/src/lib.rs`, `crates/inferdna2-cli/src/main.rs`.
- Reports/artifacts: oracle `tools/ref/scan_work/dory_oracle/`, tokenizer `tools/ref/scan_work/dory_tok/`, CPU ref `tools/ref/scan_work/dory_ref/`, tests `tools/ref/scan_work/dory_round_tests.log`, `dory_cli_build2.log`, `dory_ref/cli_p1_l4.log`, `cli_chat_l1.log`.
- Note: `tools/ref/scan_work/` is gitignored; the durable summaries are this report, `round139_handoff.md`, and `DELIVERABLES.md`.

## 6. Remaining (next rounds)

1. **Vulkan GPU engine** (`dory2`): the primary remaining deliverable; reuse dense quant GEMV/GEMM/RMSNorm, add NoPE GQA, GDP, relu2, FiLM/adapter/gate/conditioning, loop seams and state carry; validate against the oracle table + fragile-margin rule; then prefill batching and perf vs CPU oracle (and handoff's Ada reference context). Plan and VRAM budget in `round139_handoff.md`.
2. `last_loop` full id comparison; `--override-kv`-style runtime loop/KV control (already `--loops`/env); serve/chat tools (`inferdna2 serve`/`chat` Dory path).
3. Repack/low-bit exactness policy: target is fork default (repack ON); no confident-margin id mismatch accepted. Fragile steps are documented; report both logits and ids.
4. Update docs/capability lists that enumerate tokenizer `pre` values (now includes `pixtral`).
