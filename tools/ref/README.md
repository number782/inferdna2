# tools/ref — handoffs, research, helpers

Engineering notes and research artefacts that support the docs. This directory
is **local/working material**: only `tools/ref/*.md` and `tools/ref/*.py` are
tracked by git (see `.gitignore`); subdirectories (`femto_work/`,
`femto_upstream/`, `femto_oracle_work/`, vendored tools, model/log dumps) are
local-only. Active docs: [docs/INDEX.md](../../docs/INDEX.md); current state:
[docs/STATUS.md](../../docs/STATUS.md); round index:
[docs/HISTORY/ROUNDS.md](../../docs/HISTORY/ROUNDS.md).

## Per-round handoffs

The detailed engineering record for each round. Rounds 24–68 and 70–112 have
`roundNN_handoff.md` (88 files); round 69 only has `round69_wip_handoff.md`.
Rounds 1–23 are covered by `docs/HISTORY/M6_ROUNDS.md` + `M6_VALIDATION.txt`
(no handoff files); many rounds 24–66 also have `roundNN_m6.md` notes.

| Rounds | Files | Notes |
|---|---|---|
| 1–23 | `docs/HISTORY/M6_ROUNDS.md` §2.1–2.23; `m6_r4/r6/r31/r34`, `m6_sec227` | early M6 optimisation notes; README_OLD round summaries |
| 24–31 | `round24_m6.md` … `round31_m6.md`, `round24_matrix.md` | speculation, state snapshots, qwen35 CPU/Vulkan bring-up |
| 32–38 | `round32_m6.md` … `round38_m6.md` | qwen35/qwen35moe, host arena, cache |
| 39–58 | `round39_m6.md` … `round58_m6.md` | qwen35moe tuning, MTP, Muse pre-work |
| 59–69 | `round59_m6.md` … `round66_m6.md`, `round69_wip_handoff.md` | Muse bring-up, engine flow (round 67), imported arena (round 68) |
| 70–79 | `docs/HISTORY/MUSE_OFFLOAD.md`; `round72_spec_probe.md`, `round72_vision_probe.md`, `r75_*` | Muse text/vision/DFlash2; no per-round handoff files for some rounds |
| 80–94 | `round80_handoff.md` … `round94_handoff.md` | Muse tiled prompt/parity, Qwen4 bring-up/CPU/GPU |
| 95–107 | `round95_handoff.md` … `round107_handoff.md` | Muse layer offload + Qwen4 GPU optimisation |
| 108–112 | `round108_handoff.md` … `round112_handoff.md` | QSA K/V f16/q8, GQA experiment + sparse validation, Qwen4 prefix snapshots, femto-mini phase 1 |
| 113–134 | `round113_handoff.md` … `round134_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest, 8k e2e, row-oriented QSA, tools/function calling, JSON grammar fuzz, prefetch replay, femto PTQ1_0+FWHT, batch/MTP/DFlash2 assessment, buffered streaming tool-call deltas, `logit_bias`, rows default on + quiet 4k/8k/16k/32k e2e, batch_project primitive, json_schema subset, Qwen4 live tools/prose, held-out prefetch replay, Qwen4 batch e2e (`INF_QWEN4_BATCH`), Qwen3 cache tuning (`--expert-cache-mib 6144`/`INF_MOE_CACHE_FIT`), OpenAI `n` choices, femto GPU forward prototype, incremental tool-call streaming, assistant token-id history, femto GPU engine + expert cache (`--femto-gpu`), Muse opt-in GPU verify/prefill, Qwen4 QSA/mHC batch experiments (negative; r130 retained), Qwen4 batch default-on + device-local scratch, femto GPU speed round (merged submit, pool 3072, 121–124 ms/tok), Muse prefill m≤16 gate (LDS variant negative), Qwen3 cache default 6144 (Q4_K_M validated), JSON Schema const/length/exact numeric bounds/property counts, streaming logprobs, token-history non-canonical demo, Qwen4 QSA fast path (2058 −7.8 %, 4096 −10.3 %), femto upload overlap + default GPU (Hello16 −16.3 %), Muse packed Q4_K DFlash draft (−22 % draft, −8.2 % 16-gen, 2.5 GiB), serving n>1 streaming, tool_choice enforcement, echo, tool-call history, JSON Schema pattern/format/multipleOf/uniqueItems/scalar unions + 32-byte whitespace cap (live 53/53), Qwen3 128-gen cache validation, Qwen35 MTP rollback fix (batched verify negative), Muse verify default-on + near-tie rollback fallback (19/19 exact; p2 −10.8 % gen/−14.7 % verify), completions echo+logprobs prompt-position logprobs (token-by-token replay; drift ≤0.036/≤0.002, greedy/top-1 equal), Qwen3 think-turn raw full-turn history (ON cached 168 vs OFF 22; Qwen4/Qwen3.5 excluded), JSON Schema object/array anyOf/oneOf/allOf + `\p{...}`/`\b` (live 54/54 + 16/16), donor sharing measured not worth it, femto 64-gen/pool 4096 validation (4096 unsafe; keep 3072), Qwen35 batched-MTP retry negative (+7.6 % aggregate; patch saved) |

Each handoff states: what changed, exact commands/results (ids/logits/perf),
tests, files touched and limits. For rounds 1–79 the detailed record is
`docs/HISTORY/M6_ROUNDS.md`, `MUSE_OFFLOAD.md`, `QWEN4_ORACLE.md` and
`README_OLD.md`; the handoff files fill in the later rounds.

## Research reports and reference specs

- `femto_oracle.md` — exact `inkling2_loop` (femto-mini-1.0_26B) semantics,
  patched-llama.cpp oracle, captured ids/logits, caveats (round 112).
- `femto_upstream/` (local, ignored) — upstream llama.cpp `70138320` source
  dumps, oracle outputs (`oracle_logits_*.f32`, `oracle_chat.txt`,
  `oracle_probe_prompt1.txt`, `golden_ptq1_prism.txt`), `oracle_patch.diff`.
- `engine_list_scan.md` + `engine_list_source.md` — round-116 scan of the
  104-item `list_of_llm_inference_engines.md` attachment: coverage table,
  ~25 new adjacent engines, actionable follow-ups, doc-gap fixes. List claims
  only (no repo fetches); integrated into `docs/PRIOR_ART.md` §6.
- `scan_qwen4_prefill_spec.md`, `scan_magnitude_llama.md`, `scan_femto_prior.md`
  — round-117 verified deep reads of the top P7 clusters (pinned commits, file
  refs, quote-level evidence; reframes the list claims; clones in local
  `scan_work/`). Read together with `PRIOR_ART.md` §6.
- `investigate_femto_mini.md` — initial femto-mini audit (817+ lines:
  architecture, quant, prism, tokenizer, template, effort estimate).
- `investigate_kv_compression.md` — KV-cache compression survey (KIVI,
  SealKV, QSA history); why SealKV/`seal2` is not portable here and what is
  practical on RX 6600M.
- `r75_dflash_asset.md`, `r75_vision_ref_facts.md` — Muse DFlash2 draft and
  vision reference facts.
- `r81_reddit_scout.md`, `r99_research_*.md` — field notes / prior-art
  research (AIDE-VGEN, ds4, llm.asm, prior art) that informed late rounds.
- `round72_spec_probe.md`, `round72_vision_probe.md` — early Muse spec/vision
  probes.

## Helper scripts and scratch

- `*.py` — analysis/comparison scripts used across rounds (`smoke_models.py`
  cross-model smoke, `check_links.py`, `dump_chat_template.py`,
  `compare_logits.py`,
  `probe_diff.py`, `ref_golden.py` under `femto_oracle_work/`; doc-sweep
  scripts `r*_docs.py`; model dumps `dump_meta.py`, etc.). Most are ad hoc;
  read the header for usage.
- `femto_work/`, `femto_oracle_work/` — local scratch: logs, oracle build
  (`llama_build/bin/llama-completion.exe`), helper binaries, patched llama
  sources. Not tracked; rebuild/regenerate from handoffs if needed.
- `tools/glslang/` — vendored GLSL compiler used by the build.

## Conventions

- Handoffs are written at the end of a round: outcome first (ids/logits/perf),
  then files, tests, limits. New rounds: add
  `tools/ref/roundNN_handoff.md`, update `docs/STATUS.md` + model page +
  `docs/HISTORY/ROUNDS.md` (and M6 section if detailed), and (for a major
  decision) `docs/DECISIONS.md`.
- Numbers are same-window measurements on RX 6600M 8 GiB with a loaded
  desktop; quote conditions when comparing.
- Historical notes are not rewritten; active docs are the source of truth.
