# Round 113 handoff — Goal 6: documentation restructure + two audit fixes

Follow-up to round 112 (`912b303`). This round is mostly documentation, plus
two small code fixes found during the audit.

## What changed

### Active docs (new, concise, source of truth)

| File | Before | After |
|---|---|---|
| `README.md` | 1433 lines / 132 KB (monolith: overview + usage + 112 round summaries + model notes) | **124 lines**: what the engine is, model matrix, quick start, serving summary, perf snapshot, docs map, repo layout |
| `docs/INDEX.md` | — | **85 lines**: reading guide, active-doc ownership table, archive map, old→new path table, conventions |
| `docs/STATUS.md` | — | **158 lines**: canonical current state — model matrix, capability matrix, performance, memory/capacity, correctness, limitations, recent milestones, ranked next steps |
| `docs/OPERATIONS.md` | — | **219 lines**: build, model paths, full command reference, serve API/limits, common/model flags, env-var reference, troubleshooting, verification commands |
| `docs/MODELS/{qwen3,qwen35,qwen4,muse,femto}.md` | — | Five current-state model pages (~66–113 lines each): at-a-glance, architecture, running, performance, memory, correctness/oracle, limits, source map. Written by docs subagents and reviewed; facts verified against code/runtime (see "Corrections" below) |
| `docs/ENGINE_FLOW.md` | 521 lines (paradigm + long round examples) | **98 lines**: feature→capability→module model, layers, status vocabulary, current recipes, adding-an-architecture checklist, rules |
| `docs/REQUIREMENTS.md` | 673 lines / 130 KB (requirements + append-only M5/round logs) | **105 lines**: constraints, hardware facts, scope, memory/context policy, product shape, priorities, acceptance targets, measured status |
| `docs/IMPLEMENTATION_PLAN.md` | 838 lines / 96 KB (plan + all rounds) | **115 lines**: milestone table, ranked roadmap (P1–P6), risk register, validation methodology, definition of done |
| `docs/DECISIONS.md` | — (was ADR §14 inside ARCHITECTURE, ~1000 lines) | **62 lines**: compact ADR-1…48 table, grouped, with outcomes |
| `docs/ARCHITECTURE.md` | 2123 lines incl. ADR log | **~1140 lines**: design sections 1–13 kept; title/header refreshed; workspace layout and stale `M6_RESULTS`/milestone links fixed; §14 → pointer to DECISIONS + ADR_LOG |
| `docs/PRIOR_ART.md` | 277 lines | unchanged (active research doc) |
| `tools/ref/README.md` | — | **~65 lines**: handoffs by era, research reports, oracle artefacts, conventions |

### Archive (`docs/HISTORY/`, historical, not current)

Moved with `git mv` (history preserved) and given archive banners:

- `M6_RESULTS.md` → `HISTORY/M6_ROUNDS.md` (7985 lines); `m6_validation.txt` → `HISTORY/M6_VALIDATION.txt`
- `MUSE_LAYER_OFFLOAD.md` → `HISTORY/MUSE_OFFLOAD.md`; `QWEN4_ORACLE.md` → `HISTORY/QWEN4_ORACLE.md`; `STRETCH_STATUS.md` → `HISTORY/STRETCH_STATUS.md`
- old `README.md` → `HISTORY/README_OLD.md`; old `REQUIREMENTS.md` → `REQUIREMENTS_OLD.md`; old `IMPLEMENTATION_PLAN.md` → `PLAN_OLD.md`; old `ENGINE_FLOW.md` → `ENGINE_FLOW_OLD.md`
- `M0..M5_RESULTS.md`, `m0_run.txt`, `m1..m5_validation.txt` → `HISTORY/milestones/`
- `QWEN4_BRINGUP_PLAN.md`, `QWEN4_MTP_PREFILL_ASSESSMENT.md`, `QWEN3.8_FLASH_NEXT.md` → `HISTORY/notes/`
- old `ARCHITECTURE.md` §14 ADR text (997 lines) → `HISTORY/ADR_LOG.md`
- new `HISTORY/ROUNDS.md` — scannable timeline of **all 112 rounds** in 8 era tables (title, headline outcome, links to M6/MUSE/Q4/handoff; 112/112, no missing/duplicate rows) + "Round 113 (goal 6)" note.
- new `HISTORY/README.md` — archive index, reading paths, old→new path map.
- archive internal links patched; all 36 markdown docs pass `tools/ref/check_links.py --all`.

Net: active docs went from ~2.5 MB/8,000 lines of mixed status+history to
~500 KB of concise reference + ~1.9 MB clearly marked archive.

### Code fixes found by the docs audit

1. **`reasoning_effort` injection regression (round 112)** —
   `crates/inferdna2-tokenizer/src/lib.rs`: `render_chat` injected
   `reasoning_effort => 0.9` (Inkling-2 default) into **every** template.
   Muse's GGUF template validates `reasoning_effort ∈ {low, medium, high,
   xhigh}` and raised `Unsupported reasoning_effort: 0.9`, so non-`--raw`
   Muse runs, `chat`, `serve /v1/chat/completions` and vision were broken.
   Fix: inject `0.9` only when `pre == "inkling2"`; other templates get the
   context without `reasoning_effort` (Muse defaults to `xhigh`).
   Verified: `tok --chat` on Muse renders 157 tokens; `run <muse> --prompt
   "The capital of France is" --max-new 1 --token-ids` (non-`--raw`) exit 0,
   prompt 9.0 s (17.4 tok/s), id `[328]` ("to"); Qwen4 `tok --chat` still
   uses the built-in ChatML fallback (its template still hits `message.get` at
   `chat:129` — pre-existing, documented); femto `tok --chat` still renders
   Inkling `Thinking effort level: 0.9`.
2. **Stale Qwen4 startup log** — `crates/inferdna2-serve/src/session.rs`:
   `(stateful GDN/QSA: no prompt-prefix reuse yet)` → `(stateful GDN/QSA;
   prefix snapshots when GPU MoE+QSA active, else full replay)`.

### Corrections/notes captured in model pages (from code/runtime verification)

- Qwen35 dense/MoE hybrid engines do **not** use `--kv`/`--yarn*` (f32 KV,
  plain partial RoPE; only `theta` passed to kernels); STATUS/README wording
  in docs describes shared flags accordingly.
- Qwen35-MoE has a separate Q6_K `output.weight` head (vocab 248320), not
  tied `token_embd`.
- Qwen3-30B IQ3_XXS native context is 32768 (Q4_K_M 40960); auto-YaRN trigger
  differs by file.
- Serve `--think` default is off unless flag/request asks; help text is stale.
- `INF_MUSE_BATCH` code default 64 (clamp 1..128) vs help saying 16.
- Muse chat-template effort is fixed/default (`xhigh`); no CLI selector yet.
- Qwen4 `open_qwen4` log fixed; ignored Qwen4 oracle tests still hardcode an
  old model path (pre-existing; not touched).
- The Qwen4 turn-2 total appears as 1256 ms in round111_handoff vs 1264 ms in
  M6/QWEN4_ORACLE; the Muse page says "~1.26 s vs fresh 2057 ms".

## Verification

- `cargo build --release` ok; `cargo test --release --workspace` green:
  engine 58 passed + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2.
- `python tools/ref/check_links.py` → active: 18 files, 0 problems;
  `--all` → 36 files, 0 problems (anchors checked for `.md` targets too).
- `tok --chat` verified on Muse (157 tokens), Qwen4 (ChatML fallback), femto
  (Inkling effort 0.9); Muse non-`--raw` `run` verified exit 0.
- Link checker: `tools/ref/check_links.py` (new; used by docs rounds).

## Files

- Code: `crates/inferdna2-tokenizer/src/lib.rs`, `crates/inferdna2-serve/src/session.rs`.
- Docs: README + `docs/{INDEX,STATUS,OPERATIONS,ARCHITECTURE,DECISIONS,ENGINE_FLOW,REQUIREMENTS,IMPLEMENTATION_PLAN}.md`, `docs/MODELS/*` (5 new), `docs/HISTORY/*` (moves + new README/ROUNDS/ADR_LOG), `tools/ref/README.md`.
- Scripts: `tools/ref/r113_{docs,arch,muse}.py`, `tools/ref/check_links.py`.
- Not touched: `tools/ref/round*_handoff.md` (except this new one), model files, crates other than the two one-line fixes.

## Remaining / follow-ups

- `inferdna2 flow` capability table is still generic/not femto-aware; `README`/`STATUS` say so.
- Archived docs keep stale plain-text path mentions (banners + index map cover them; links are fixed).
- Qwen4 GGUF Jinja template still falls back to built-in ChatML (`message.get` at `chat:129`); either add generic `.get` rewrite or document as intended.
- Optional: add a tokenizer regression test for `reasoning_effort` injection (currently live-verified only; constructing `Tokenizer` in unit tests needs a fixture).
- ROUNDS.md is hand-curated; update it (and STATUS/model page) when new rounds land.
