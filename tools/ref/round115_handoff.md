# Round 115 handoff — long-prefix real-template reuse, Qwen4 test path, cross-model smoke

Follow-up to round 114 (`ae84fef`, addendum `404df44`). Completes the
remaining validation/tooling items from `round114_handoff.md`.

## 1. Qwen4 long-prefix reuse with the real chat template

Serve (ctx 4096, q8, temp 0, `INF_SNAP_DEBUG=1`), user1 is a 72-token prompt
(this includes the 11-token real-template system/user header; raw user text is
the six-fact Europe paragraph "The capital of France is Paris…Sweden is
Stockholm."), assistant reply to 6 generated tokens = `"These are all correct! Here"`,
then turn 2 adds user `"The capital of Italy is"` (95-token prompt):

| Run | Time | prompt | cached | restore | content |
|---|---:|---:|---:|---|---|
| turn 1 | 3207 ms | 72 | 0 | — | `These are all correct! Here` |
| turn 2 (warm session) | **989 ms** | 95 | **77** | pos=77, 15.2 ms | `The capital of Italy is **Rome` (8-token limit) |
| turn 2 fresh full replay | **3864 ms** | 95 | 0 | — | identical |

- Snapshot log: prefill save pos=72 40.0 ms (67,101,024 B); end save pos=77
  38.9 ms (67,163,764 B); turn-2 restore pos=77 15.2 ms; prefill/end saves
  pos=95 39.9 ms / pos=102 39.0 ms.
- Exercises QSA K/V cells 0..77 + ~19 pooled blocks + raw ring + GDN/PLE
  state, i.e. the long-prefix path; content identical to fresh replay.
- Round-111 fallback-prompt equivalent was `cached_tokens=64/90`, 1060 vs
  3400 ms; the real-template numbers are 77/95, 989 vs 3864 ms (system prompt
  adds tokens; boundary at turn-1 end snapshot pos=77).
- Short-template reuse (round 114): identical prompt 28/28 (1548 → 297 ms);
  short turn 2 35/53 (971 vs 2430 ms).

## 2. Ignored Qwen4 oracle test model path

`qwen4_cpu.rs` `mod tests`: added `qwen4_oracle_model_path()`: `INF_QWEN4_MODEL`
if set, else `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
(current), else the old `S:\qwen4\...` path. Both ignored oracle tests
(`qwen4_cpu_oracle_matches_llama`, `qwen4_gpu_oracle_matches_llama`) use it.
Tests remain `#[ignore]` (they load the 34.7 GiB model); not re-run this round.

## 3. Cross-model smoke script

New `tools/ref/smoke_models.py` (tracked):
- default (fast, ~5 s): tokenizer ids (Qwen4/femto), `tok --chat` token counts
  (Qwen3 17, Qwen35 17, Muse 157, Qwen4 28 real-template/no-fallback, femto
  20 + effort 0.9), `flow` checks (Qwen4 3 gaps + fast engine/QSA/cache/
  snapshot; femto loop/prism/shortconv/rel + gaps + no unresolved module;
  Qwen35-MoE grouped fast/no partial-missing; Qwen3/Muse gaps none).
- `--gen`: short raw 8-token greedy ids for Qwen3-0.6B
  `[12095,13,576,6722,315,9625,374,1083]`, Qwen35-4B
  `[11751,13,198,32,13,2912,198,33]`, Qwen4
  `[11751,13,561,6511,314,9338,369,11751]`.
- `--heavy`: Qwen3-30B IQ3 `[12095,13,15920,315,279,2701,374,279]`, Muse
  `[13796,26,589,7963,323,26049,373,30827]`, femto
  `[152717,13,68014,371,151451,149879,151194,149884]`.
- Missing local files are SKIPped, not failed.
- Run: `python tools/ref/smoke_models.py --gen` → **all PASS (32 checks),
  0 failures**; `--heavy` also run → **all PASS** (raw8 `qwen30b`, `muse`,
  `femto` exact ids, including femto prompt1 8/8).

## 4. Docs

Updated `MODELS/qwen4.md` (long-prefix real-template table, oracle test path
note, handoff list), `STATUS.md` (reuse bullets, milestones reordered
108–115 + 115 entry, next steps), `OPERATIONS.md` (long-prefix reuse numbers,
smoke command, `INF_QWEN4_MODEL`), `IMPLEMENTATION_PLAN.md` (P3/P6 status),
`README.md` status, `HISTORY/ROUNDS.md` (round 115), `tools/ref/README.md`
(handoffs 113–115, smoke script). `check_links.py --all` → 36 files, 0 issues.

Tests unchanged: engine 60 passed + 13 ignored, gguf 10, model 3, serve 6,
tokenizer 4 (the Qwen4 test-file edit only changes the ignored tests' path
helper; `cargo test --release --workspace` compiled/ran green).

## Files changed

- `crates/inferdna2-engine/src/qwen4_cpu.rs` (ignored-test model path helper)
- `tools/ref/smoke_models.py` (new)
- docs: `README.md`, `docs/STATUS.md`, `docs/OPERATIONS.md`,
  `docs/IMPLEMENTATION_PLAN.md`, `docs/MODELS/qwen4.md`,
  `docs/HISTORY/ROUNDS.md`, `tools/ref/README.md`, `tools/ref/round115_handoff.md`
- scripts: `tools/ref/r115_docs.py`

## Remaining / follow-ups

- Qwen4 template tool-call/JSON branches: they render through the generic
  map-get rewrite, but are unvalidated end-to-end (server has no tools API);
  ERNIE template likewise (model absent).
- Stale plain-text old doc paths inside archived prose (links fixed; map in
  `docs/INDEX.md`).
- Ignored Qwen4 oracle tests: run them explicitly with `INF_QWEN4_MODEL` when
  touching Qwen4 math/arena paths (long GPU runs).
- Rim/other untested model files remain out of scope (see `STATUS.md`).
