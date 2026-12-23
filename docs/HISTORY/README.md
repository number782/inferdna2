# History archive — index and old→new path map

> **ARCHIVED (historical record, rounds 1–112).** Current state lives in
> [STATUS.md](../STATUS.md) and [MODELS/](../MODELS/); the map of all docs is
> [INDEX.md](../INDEX.md). This directory preserves the old monolithic docs,
> milestone reports and round logs. It is useful for "why/how did we get
> here", not for what works today. Start with [ROUNDS.md](ROUNDS.md) for the
> one-line-per-round timeline.

## What this archive is

The project accumulated 112 engineering/optimization rounds plus the M0–M5
milestone reports in a growing set of long documents. The docs were then
reorganised into **active docs** (rewritten, current state) and this
**archive** (preserved originals). Active docs are the source of truth:

- [../INDEX.md](../INDEX.md) — documentation map;
- [../STATUS.md](../STATUS.md) — what works today, current numbers, limits, next steps;
- [../MODELS/](../MODELS/) — per-model pages (qwen3, qwen35, qwen4, muse, femto);
- [../OPERATIONS.md](../OPERATIONS.md) — build/run/serve, flags, env vars, troubleshooting;
- [../ARCHITECTURE.md](../ARCHITECTURE.md), [../DECISIONS.md](../DECISIONS.md),
  [../ENGINE_FLOW.md](../ENGINE_FLOW.md), [../REQUIREMENTS.md](../REQUIREMENTS.md),
  [../IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md), [../PRIOR_ART.md](../PRIOR_ART.md).

The archive keeps original wording and measurements. Some files still use
pre-restructure paths, old names (`inf` before the round-29 rename,
`M6_RESULTS.md`, `MUSE_LAYER_OFFLOAD.md`, …) and old baselines; use the mapping
below. Where an archive file disagrees with an active doc, the active doc wins.

## Reading paths — when to use what

| If you want to… | Read |
|---|---|
| see what happened in a round, or when a feature landed | [ROUNDS.md](ROUNDS.md) — one row per round (1–112), grouped by era, with detail links |
| read one round's full narrative, flags, kernels and measurements | [M6_ROUNDS.md](M6_ROUNDS.md) §2 (rounds 1–68, 70–112); [MUSE_OFFLOAD.md](MUSE_OFFLOAD.md) and [QWEN4_ORACLE.md](QWEN4_ORACLE.md) for rounds 82–112 |
| see raw command output / ids / logits / timing evidence | [M6_VALIDATION.txt](M6_VALIDATION.txt); M0–M5 logs in [milestones/](milestones/) |
| read one round's engineering handoff (outcome first: ids/logits/perf, files, tests, limits) | `tools/ref/roundNN_handoff.md` (index: [tools/ref/README.md](../../tools/ref/README.md)) |
| understand the Muse-Glimmer layer offload and shared GPU work (rounds 95–112) | [MUSE_OFFLOAD.md](MUSE_OFFLOAD.md) (M6 §2.99–2.116 has shorter versions) |
| understand Qwen4-35B-A3B oracle, parity gate and per-round results | [QWEN4_ORACLE.md](QWEN4_ORACLE.md) |
| read the old overview, usage, model notes and flags | [README_OLD.md](README_OLD.md) |
| read the old requirements / plan / flow/capability design | [REQUIREMENTS_OLD.md](REQUIREMENTS_OLD.md), [PLAN_OLD.md](PLAN_OLD.md), [ENGINE_FLOW_OLD.md](ENGINE_FLOW_OLD.md) |
| see why a design decision was made | [ADR_LOG.md](ADR_LOG.md) (full ADR-1…48); compact table: [../DECISIONS.md](../DECISIONS.md) |
| read the M0–M5 milestone reports and validation logs | [milestones/](milestones/) |
| read research reports and reference specs | `tools/ref/femto_oracle.md`, `investigate_femto_mini.md`, `investigate_kv_compression.md`, `r99_research_*.md`, … (see [tools/ref/README.md](../../tools/ref/README.md)) |

## Files and directories

| Path in `docs/HISTORY/` | What it contains | Use when |
|---|---|---|
| [ROUNDS.md](ROUNDS.md) | Master timeline/index of rounds 1–112: one row per round (area/title, headline outcome, detail links), grouped into 8 eras, with a "how to read history" intro. New file from the docs restructure; not a renamed old doc. | First stop for any "when/which round" question. |
| [M6_ROUNDS.md](M6_ROUNDS.md) | Detailed optimization-round log, rounds 1–112 (formerly `docs/M6_RESULTS.md`; ~634 KB). §2.N section per round (rounds 1–21 = §2.1–2.24, r22 = §2.26, r23 = §2.27, r24–68 = §2.28–2.72, r70–112 = §2.74–2.116; r69 absent; §2.73 = defaults/flags), §3 results tables, §4 analysis, §5 next, §6 files changed. | Deepest round-by-round record for rounds 1–68 and 70–81; also a condensed record for 82–112 alongside MUSE/QWEN4. |
| [M6_VALIDATION.txt](M6_VALIDATION.txt) | Raw validation append log (rounds 1–112; 4,150 lines): session output, benchmark tables, ids/logits, one-time preload, head-to-head llama runs. Formerly `docs/m6_validation.txt`; the file was renamed to uppercase `M6_VALIDATION.txt`. | Exact raw evidence behind a headline number. |
| [MUSE_OFFLOAD.md](MUSE_OFFLOAD.md) | Combined record for the Muse-Glimmer-1.5-30B layer offload and the GPU work around it: rounds 95–112, including shared IQ3_XXS/Q4_K kernels and the Qwen4 GPU rounds 102–111, QSA K/V f16/q8 + sparse/GQA validation + Qwen4 prefix snapshots (108–111), and the femto-mini r112 section. Formerly `docs/MUSE_LAYER_OFFLOAD.md`. | Detailed design/measurements for rounds 95–112 (especially Muse offload, GPU attention/KV, Qwen4 GPU). |
| [QWEN4_ORACLE.md](QWEN4_ORACLE.md) | Qwen4-35B-A3B llama.cpp reference oracle (captured round 82), parity gate, and round-by-round Qwen4 results r83–111 with timing and logits. Formerly `docs/QWEN4_ORACLE.md`. | Qwen4 correctness/parity/baseline questions; note the round-88 baseline correction (best llama is CPU-only). |
| [STRETCH_STATUS.md](STRETCH_STATUS.md) | Old stretch-objective tracker as of round 112 (MTP, qwen4exp, qwen35moe cache/snapshot, Muse, femto). Formerly `docs/STRETCH_STATUS.md`. | What the old stretch goals were and how they closed. Superseded by [../STATUS.md](../STATUS.md) and [../IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md). |
| [README_OLD.md](README_OLD.md) | Old monolithic README (formerly root `README.md`; 1,498 lines): status, round summaries, llama.cpp baseline tables, model notes, flags/env, quick start, old documents list. | Old overview / usage / model notes; not current instructions — use [../OPERATIONS.md](../OPERATIONS.md). |
| [ADR_LOG.md](ADR_LOG.md) | Full architecture decision record text: ADR-1…48 with rationale (formerly `docs/ARCHITECTURE.md` §14). | Why a design choice was made; compact summary in [../DECISIONS.md](../DECISIONS.md). |
| [REQUIREMENTS_OLD.md](REQUIREMENTS_OLD.md) | Old agreed requirements: target/constraints, workload and model scope, memory/context policy, product shape, performance priorities, hardware facts, VRAM budget envelope, acceptance targets (formerly `docs/REQUIREMENTS.md`). | Historical requirements/acceptance targets; current version is [../REQUIREMENTS.md](../REQUIREMENTS.md). |
| [PLAN_OLD.md](PLAN_OLD.md) | Old implementation plan: M0–M6 status, round-by-round summaries (r24–112), validation methodology, risk register, definition of done, next actions (formerly `docs/IMPLEMENTATION_PLAN.md`). | Historical plan/roadmap and the concise r24–112 round summaries. Current plan: [../IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md). |
| [ENGINE_FLOW_OLD.md](ENGINE_FLOW_OLD.md) | Old feature → capability → reusable-module design (from round 67): design thesis, status vocabulary, worked examples (qwen35moe, qwen4exp, muse), rules for adding work, sequence (formerly `docs/ENGINE_FLOW.md`). | Historical flow/refactor context; current version: [../ENGINE_FLOW.md](../ENGINE_FLOW.md). |
| [milestones/](milestones/) | M0–M5 result reports + raw validation logs: [M0_RESULTS.md](milestones/M0_RESULTS.md) (hardware/toolchain spike), [M1_RESULTS.md](milestones/M1_RESULTS.md) (GGUF/tokenizer/dense bring-up), [M2_RESULTS.md](milestones/M2_RESULTS.md) (attention/KV), [M3_RESULTS.md](milestones/M3_RESULTS.md) (MoE expert streaming), [M4_RESULTS.md](milestones/M4_RESULTS.md) (prefill performance + long context), [M5_RESULTS.md](milestones/M5_RESULTS.md) (CLI/server/calibration); `m1_validation.txt`–`m5_validation.txt`. The M0 raw run log stays at [m0_run.txt](milestones/m0_run.txt). | Milestone history before/around the M6 rounds. M6 has no milestone report — it became ROUNDS/M6_ROUNDS. |
| [notes/](notes/) | Pre-build assessments: [QWEN4_BRINGUP_PLAN.md](notes/QWEN4_BRINGUP_PLAN.md) (round 81 bring-up plan; updated with r94 progress), [QWEN4_MTP_PREFILL_ASSESSMENT.md](notes/QWEN4_MTP_PREFILL_ASSESSMENT.md) (r94 MTP `blk.40`/prompt-batching feasibility), [QWEN3.8_FLASH_NEXT.md](notes/QWEN3.8_FLASH_NEXT.md) (Qwen3.8-Flash-Next assessment). | Why an architecture was/wasn't built and what it would take. |

## Old path → archive path

| Old path | Now | Notes |
|---|---|---|
| `docs/M6_RESULTS.md` | [docs/HISTORY/M6_ROUNDS.md](M6_ROUNDS.md) | Same content, renamed + archived. |
| `docs/m6_validation.txt` | [docs/HISTORY/M6_VALIDATION.txt](M6_VALIDATION.txt) | Also uppercase now; old links `m6_validation.txt` work on Windows but not on case-sensitive hosts. |
| `docs/MUSE_LAYER_OFFLOAD.md` | [docs/HISTORY/MUSE_OFFLOAD.md](MUSE_OFFLOAD.md) | Renamed to reflect the widened scope (Muse offload + Qwen4 GPU rounds 95–112). |
| `docs/QWEN4_ORACLE.md` | [docs/HISTORY/QWEN4_ORACLE.md](QWEN4_ORACLE.md) | Same name, now in HISTORY. |
| `docs/STRETCH_STATUS.md` | [docs/HISTORY/STRETCH_STATUS.md](STRETCH_STATUS.md) | Same name, now in HISTORY. |
| `docs/M0_RESULTS.md` … `docs/M5_RESULTS.md` | [docs/HISTORY/milestones/](milestones/) `M0_RESULTS.md` … `M5_RESULTS.md` | Same names. |
| `docs/m1_validation.txt` … `docs/m5_validation.txt` | [docs/HISTORY/milestones/](milestones/) `m1_validation.txt` … `m5_validation.txt` | Same names. `docs/m0_run.txt` stays at [docs/HISTORY/milestones/m0_run.txt](milestones/m0_run.txt). |
| `docs/QWEN4_BRINGUP_PLAN.md`, `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`, `docs/QWEN3.8_FLASH_NEXT.md` | [docs/HISTORY/notes/](notes/) | Same names, now under notes/. |
| `docs/ARCHITECTURE.md` §14 (ADR log) | [docs/HISTORY/ADR_LOG.md](ADR_LOG.md) | Full ADR-1…48 text; compact table now in [docs/DECISIONS.md](../DECISIONS.md). The rest of the old ARCHITECTURE content was reorganised into the active [../ARCHITECTURE.md](../ARCHITECTURE.md). |
| old `docs/REQUIREMENTS.md` | [docs/HISTORY/REQUIREMENTS_OLD.md](REQUIREMENTS_OLD.md) | Superseded by the rewritten active [../REQUIREMENTS.md](../REQUIREMENTS.md). |
| old `docs/IMPLEMENTATION_PLAN.md` | [docs/HISTORY/PLAN_OLD.md](PLAN_OLD.md) | Superseded by the rewritten active [../IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md). |
| old `docs/ENGINE_FLOW.md` | [docs/HISTORY/ENGINE_FLOW_OLD.md](ENGINE_FLOW_OLD.md) | Superseded by the rewritten active [../ENGINE_FLOW.md](../ENGINE_FLOW.md). |
| old root `README.md` | [docs/HISTORY/README_OLD.md](README_OLD.md) | Current landing page is [../../README.md](../../README.md). |
| `tools/ref/round*_handoff.md` | unchanged | Outside docs; see below. |
| `docs/PRIOR_ART.md` | unchanged, active | Not archived: [../PRIOR_ART.md](../PRIOR_ART.md). |

Old links inside archive files may still say `docs/...` (from the old repo-root
README) or point at the old names above; use this table (or [../INDEX.md](../INDEX.md))
to translate. Historical prose also mentions old paths in backticks/code — those
are preserved as written and are not rewritten.

## Per-round notes, research and reference material (`tools/ref/`)

Detailed engineering material sits outside `docs`; [tools/ref/README.md](../../tools/ref/README.md)
is its index. Highlights:

- **Handoffs (`round*_handoff.md`, 89 files):** `round24_handoff.md` …
  `round68_handoff.md` and `round70_handoff.md` … `round112_handoff.md`
  (88 files), plus `round69_wip_handoff.md` for the aborted round 69. Rounds
  1–23 have no handoffs (use M6_ROUNDS §2.1–2.27 + M6_VALIDATION). Handoffs
  are the most detailed record for rounds 24–112 (outcome, files, commands,
  tests, limits); many also have supporting `roundNN_m6.md` notes
  (rounds 24–66, with gaps) and `round24_matrix.md`, `m6_r4.md`, `m6_r6.md`,
  `m6_r31.md`, `m6_r34.md`, `m6_sec227.md`.
- **Research / reference specs:** `investigate_femto_mini.md`,
  `femto_oracle.md`, `round112_femto.md` (femto-mini / `inkling2_loop`),
  `investigate_kv_compression.md` (KIVI/SealKV/QSA survey),
  `r75_vision_ref_facts.md` + `r75_dflash_asset.md` (Muse vision/DFlash2),
  `r81_reddit_scout.md`, `r99_research_llm_asm.md`, `r99_research_aidevgen.md`,
  `r99_research_ds4.md`, `r99_research_prior_art.md`, and the round-72 probes
  `round72_spec_probe.md` / `round72_vision_probe.md`.
- **Local-only working material:** subdirectories (`femto_upstream/`,
  `femto_work/`, `femto_oracle_work/`, `gufo/`, `r72_vision_*`, `r75_vdump*`,
  `dbg/`) plus many `.err`/`.out`/`.txt`/`.py`/`.json` logs and scripts. Per
  [tools/ref/README.md](../../tools/ref/README.md) only `tools/ref/*.md` and
  `tools/ref/*.py` are tracked by git; the rest is local scratch and can be
  regenerated from the handoffs.

## Link and naming notes

- Archive files are preserved originals; they keep old names and historical
  wording (e.g. `inf` before round 29, crate names, old llama.cpp baselines).
- A few links inside preserved originals still point at pre-restructure
  targets (`M6_RESULTS.md`, `MUSE_LAYER_OFFLOAD.md`, root-relative `docs/...`,
  old milestone locations, etc.). Use the mapping table above; the active
  docs and [ROUNDS.md](ROUNDS.md) use only current paths.
- Round numbering: "round 1–112" are M6 engineering/optimization rounds;
  M0–M5 are milestones (in [milestones/](milestones/)). Round 69 was an
  unverified WIP (no M6 section); its grouped-MoE work was fixed/enabled in
  round 81.
