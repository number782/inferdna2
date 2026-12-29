# Documentation index

This is the map of the inferdna2 documentation. The project accumulated
round-by-round notes over 112 rounds; the docs are now split into **active
reference docs** (kept current, read these) and **an archive** (historical
record, useful for "why/how did we get here", not for current state).

## Start here

| If you want to… | Read |
|---|---|
| know what works today, how fast, what's missing | [STATUS.md](STATUS.md) |
| build/run/serve models, flags, env vars, troubleshooting | [OPERATIONS.md](OPERATIONS.md) |
| see every CLI option in one place | [CLI_OPTIONS.md](CLI_OPTIONS.md) |
| follow the exact build/run/verify steps | [IMPLEMENTATION.md](IMPLEMENTATION.md) |
| understand one model family | [MODELS/qwen3.md](MODELS/qwen3.md), [MODELS/qwen35.md](MODELS/qwen35.md), [MODELS/qwen4.md](MODELS/qwen4.md), [MODELS/muse.md](MODELS/muse.md), [MODELS/femto.md](MODELS/femto.md) |
| understand the engine internals | [ARCHITECTURE.md](ARCHITECTURE.md) (+ [DECISIONS.md](DECISIONS.md)) |
| add a new architecture / reusable component | [ENGINE_FLOW.md](ENGINE_FLOW.md) |
| know the agreed constraints and acceptance targets | [REQUIREMENTS.md](REQUIREMENTS.md) |
| know what's planned next and the risks | [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) |
| see prior art / research that informed decisions | [PRIOR_ART.md](PRIOR_ART.md) |
| find a round's detailed work | [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md) → [HISTORY/](HISTORY/README.md) |
| read the per-round engineering notes | `tools/ref/round*_handoff.md` (rounds 80–112 detailed), research in `tools/ref/investigate_*.md` |

## Active docs (source of truth)

| Doc | What it owns | Update when |
|---|---|---|
| [../README.md](../README.md) | landing page: what the engine is, model matrix, quick start, docs map | a new model family or major capability lands |
| [STATUS.md](STATUS.md) | current model/capability matrix, performance table, known limitations, recent milestones, next steps | every round that changes models/perf/limits |
| [OPERATIONS.md](OPERATIONS.md) | build prerequisites, CLI command reference, serving API, defaults, model paths, environment variables, troubleshooting | flags/env/endpoints change |
| [CLI_OPTIONS.md](CLI_OPTIONS.md) | standalone reference of every CLI command, category help and flag/env var | flags/help change |
| [IMPLEMENTATION.md](IMPLEMENTATION.md) | concrete build/run/verify steps for current implementations (Qwen4, MTP, long prompts) | implementation steps change |
| [MODELS/](MODELS/) | per-model architecture, usage, measured performance, memory, correctness/oracle, limits, source map | a model's numbers, flags or limits change |
| [ARCHITECTURE.md](ARCHITECTURE.md) | stable engine design: crates, Vulkan layer, expert cache/scheduler, KV/attention, kernels, server/CLI, performance model | structural/design change |
| [DECISIONS.md](DECISIONS.md) | compact ADR table (ADR-1…48): decision + outcome + link | a new ADR |
| [ENGINE_FLOW.md](ENGINE_FLOW.md) | feature → capability → reusable-module paradigm, model recipes, rules for adding work | a new capability/architecture is added |
| [REQUIREMENTS.md](REQUIREMENTS.md) | agreed constraints, hardware facts, VRAM/KV budgets, acceptance targets | requirements/targets change |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | milestones, current roadmap/next actions, risks, validation methodology | priorities change |
| [PRIOR_ART.md](PRIOR_ART.md) | survey of related engines/papers and attribution | new research |

## Archive (historical, not current)

Everything in [HISTORY/](HISTORY/) is a preserved record. See
[HISTORY/README.md](HISTORY/README.md) for the full file table; the main pieces:

- [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md) — scannable index of rounds 1–112
  (title, outcome, link to details).
- [HISTORY/M6_ROUNDS.md](HISTORY/M6_ROUNDS.md) — detailed optimization-round
  log (rounds 1–112, formerly `M6_RESULTS.md`); [HISTORY/M6_VALIDATION.txt](HISTORY/M6_VALIDATION.txt)
  — raw validation log.
- [HISTORY/MUSE_OFFLOAD.md](HISTORY/MUSE_OFFLOAD.md) — Muse layer-offload /
  attention / KV round detail (rounds 95–112).
- [HISTORY/QWEN4_ORACLE.md](HISTORY/QWEN4_ORACLE.md) — Qwen4 oracle,
  parity and round results (rounds 82–112).
- [HISTORY/STRETCH_STATUS.md](HISTORY/STRETCH_STATUS.md) — old stretch-objective tracker.
- [HISTORY/README_OLD.md](HISTORY/README_OLD.md) — old monolithic README
  (round summaries + usage notes).
- [HISTORY/milestones/](HISTORY/milestones/) — M0–M5 result reports and
  validation logs; [HISTORY/notes/](HISTORY/notes/) — Qwen4 bring-up/MTP
  assessments, Qwen3.8 notes; [HISTORY/ADR_LOG.md](HISTORY/ADR_LOG.md) — full
  ADR-1…48 text; [HISTORY/REQUIREMENTS_OLD.md](HISTORY/REQUIREMENTS_OLD.md),
  [HISTORY/PLAN_OLD.md](HISTORY/PLAN_OLD.md),
  [HISTORY/ENGINE_FLOW_OLD.md](HISTORY/ENGINE_FLOW_OLD.md) — superseded
  long-form plans/flow docs.

Historical notes keep their original wording and sometimes reference old
paths. Old path → new path mapping:

| Old path | Now |
|---|---|
| `docs/M6_RESULTS.md` | `docs/HISTORY/M6_ROUNDS.md` |
| `docs/m6_validation.txt` | `docs/HISTORY/M6_VALIDATION.txt` |
| `docs/MUSE_LAYER_OFFLOAD.md` | `docs/HISTORY/MUSE_OFFLOAD.md` |
| `docs/QWEN4_ORACLE.md` | `docs/HISTORY/QWEN4_ORACLE.md` |
| `docs/STRETCH_STATUS.md` | `docs/HISTORY/STRETCH_STATUS.md` |
| `docs/M0..M5_RESULTS.md`, `docs/m0..m5_validation.txt` | `docs/HISTORY/milestones/…` |
| `docs/QWEN4_BRINGUP_PLAN.md`, `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`, `docs/QWEN3.8_FLASH_NEXT.md` | `docs/HISTORY/notes/…` |
| `docs/ARCHITECTURE.md` §14 (ADR log) | `docs/HISTORY/ADR_LOG.md` (summary: `docs/DECISIONS.md`) |
| old `docs/REQUIREMENTS.md` / `IMPLEMENTATION_PLAN.md` / `ENGINE_FLOW.md` / `README.md` | `docs/HISTORY/{REQUIREMENTS_OLD,PLAN_OLD,ENGINE_FLOW_OLD,README_OLD}.md` |
| `tools/ref/round*_handoff.md` | unchanged (per-round engineering record) |

## Conventions

- **Current state** lives only in the active docs listed above; if an active
  doc disagrees with a handoff/archive, the active doc wins (and should be
  fixed). Latest round numbers/measurements: `docs/STATUS.md` and the model
  pages.
- **Performance numbers** are from the dev machine (RX 6600M 8 GiB, loaded
  desktop, Windows/Adrenalin) unless stated otherwise; comparisons note the
  measurement window. Treat ±5–10 % as noise and check the history/handoff
  for exact conditions.
- **Correctness** wording: "ids exact" = greedy token ids equal to the
  reference (llama.cpp/oracle) on the stated prompts; "logits drift X" = max
  absolute difference from the reference for the stated path; host fallbacks
  are the bit-exact/reference modes.
- **Round notes:** each optimization round has `tools/ref/roundNN_handoff.md`
  (rounds ~80–112) and a section in `docs/HISTORY/M6_ROUNDS.md`; add new round
  details under HISTORY and update only the summary tables in active docs.
- **Docs changes** should update `STATUS.md`/model page + `HISTORY/ROUNDS.md`
  when a round changes behaviour, and keep links in this file valid.
