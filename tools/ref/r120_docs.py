def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('`cargo test --release --workspace` (round 119: engine 60 passed + 13 ignored, gguf 10, model 3, serve 9, tokenizer 4).',
     '`cargo test --release --workspace` (round 120: engine 60 passed + 13 ignored, gguf 10, model 3, serve 10, tokenizer 4).'),
    ('`GET /metrics` exposes the same as Prometheus counters/gauges (live: 84 prompt tokens, 44 cached, 24 generated, last cached 28, last decode 190.752 ms).',
     '`GET /metrics` exposes the same as Prometheus counters/gauges (live: 84 prompt tokens, 44 cached, 24 generated, last cached 28, last decode 190.752 ms).\n- **Persisted snapshots (round 120, `INF_SNAP_DIR`):** prefill/end snapshots are written to `<dir>/snap-<hash>.bin` (`INFSNP01` header: canonical model key, arch, ctx, kind, pos, tokens, logits, state data); boundary checkpoints stay RAM-only. At startup `Session` loads matching files, validates model/arch/ctx (incompatible files are skipped, not deleted; newest mtime wins duplicates), applies the same LRU caps and deletes files of evicted entries; `reset()` is memory-only (remove the directory to purge). Live two-process test (ctx 1024, q8): run 1 A/B persisted **4 files / 270,296,292 B** (A+B prefill+end); fresh process loaded 4 (266,322,168 B) and A repeat restored pos=28 → **`cached_tokens=28/28`**, B repeat **28/28**, A turn-2 **`cached_tokens=35/53`**, all content identical (`Paris`/`Rome`/`Berlin`); `/slots` showed 8 entries / 533,748,040 B after the turn; restores ~16 ms, prefill/end saves ~37–47 ms (plus the file write).'),
    ('Multi-track state is RAM-only (lost on process restart), LRU-capped by `INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`; with a draft model loaded, only snapshots along the current KV sequence are eligible.',
     'Multi-track state is RAM + optional persisted prefill/end snapshots via `INF_SNAP_DIR` (boundary checkpoints are not persisted; LRU-capped by `INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`); with a draft model loaded, only snapshots along the current KV sequence are eligible. Persisted files are keyed by canonical model path+arch+ctx+kind+tokens; a different model/ctx/version skips them rather than deleting.'),
    ('- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, self-keyed multi-track snapshot pool + LRU, `snapshot_slots`/pool limits, snapshot arms;',
     '- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, self-keyed multi-track snapshot pool + LRU, optional `INF_SNAP_DIR` persistence, `snapshot_slots`/pool limits, snapshot arms;'),
    ('[118](../../tools/ref/round118_handoff.md), [119](../../tools/ref/round119_handoff.md);',
     '[118](../../tools/ref/round118_handoff.md), [119](../../tools/ref/round119_handoff.md), [120](../../tools/ref/round120_handoff.md);'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('**Round 118:** multi-track self-keyed snapshot pool (LRU `INF_SNAP_CACHE_MIB` 2048 / `INF_SNAP_MAX` 48) — tracks coexist and restore across switches (A 28/28 298 ms; B 16/28 704 ms; A turn-2 35/53 873 ms; B turn-2 35/52 715 ms).',
     '**Round 118:** multi-track self-keyed snapshot pool (LRU `INF_SNAP_CACHE_MIB` 2048 / `INF_SNAP_MAX` 48) — tracks coexist and restore across switches (A 28/28 298 ms; B 16/28 704 ms; A turn-2 35/53 873 ms; B turn-2 35/52 715 ms). **Round 120:** optional `INF_SNAP_DIR` persists prefill/end snapshots (4 files / ~270 MB for A+B) and reloads them after restart (A 28/28, B 28/28, A turn-2 35/53 cached).'),
    ('3. **Qwen4 serving usability:** multi-track prefix cache **done round 118** and\n   `/slots`+`/metrics` diagnostics **done round 119**; next: token-id history\n   for better multi-turn `cached_tokens`, optional snapshot persistence, trim\n   GDN snapshot cost, optional OpenAI tools/JSON mode.',
     '3. **Qwen4 serving usability:** multi-track prefix cache **done round 118**,\n   `/slots`+`/metrics` diagnostics **done round 119**, snapshot persistence\n   **done round 120**; next: token-id history for better multi-turn\n   `cached_tokens`, trim GDN snapshot cost, optional OpenAI tools/JSON mode.'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  view test).

Full round index:'''
new = '''  view test).
- **120:** optional **snapshot persistence** (`INF_SNAP_DIR`): `store_snapshot`
  writes prefill/end snapshots to `snap-<hash>.bin` (magic `INFSNP01`,
  canonical model key + arch + ctx + kind/pos/tokens/logits/data); boundary
  checkpoints stay RAM-only. Startup loads matching files (incompatible/other-
  config files skipped, not deleted; newest mtime wins duplicates), LRU caps
  apply and evicted files are deleted; `reset()` memory-only. Live two-process
  Qwen4 test (ctx 1024): run 1 A/B → 4 files / 270,296,292 B; fresh process
  loaded 4 (266,322,168 B); A repeat **28/28 cached**, B repeat **28/28**, A
  turn-2 **35/53**, same content; `/slots` 8 entries / 533,748,040 B; restores
  ~16 ms, saves ~37–47 ms. Unit test for file round-trip + header validation
  (model/arch/ctx/magic/truncation) + content-keyed file names. Tests: engine
  60+13 ignored, gguf 10, model 3, **serve 10**, tokenizer 4.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–119)', '## Recent milestones (rounds 108–120)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round119_handoff.md`; details for
114–119: `tools/ref/round114_handoff.md` … `round119_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round120_handoff.md`; details for
114–120: `tools/ref/round114_handoff.md` … `round120_handoff.md`; research:''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('  and `cache entries=… bytes=…` (with `INF_SNAP_DEBUG=1` it adds one line per\n  stored snapshot).',
     '  and `cache entries=… bytes=…` (with `INF_SNAP_DEBUG=1` it adds one line per\n  stored snapshot). **Round 120 persistence:** set `INF_SNAP_DIR=<dir>` to\n  persist prefill/end snapshots as `<dir>/snap-<hash>.bin` and reload matching\n  ones at startup (boundary checkpoints stay RAM-only). Files carry canonical\n  model path, arch, ctx, kind, pos, tokens, logits and state bytes; other\n  model/ctx/versions are skipped (not deleted); newest mtime wins duplicates;\n  LRU-evicted files are deleted; `reset()` is memory-only. Live two-process\n  test: run 1 A+B → 4 files / 270,296,292 B; fresh process loaded 4 and A\n  repeat restored 28/28, B repeat 28/28, A turn-2 35/53 cached, same content;\n  restores ~16 ms, saves ~37–47 ms.'),
    ('- `INF_SNAP_STRIDE` (16; 0 = off), `INF_SNAP_KEEP` (8, 1–16),\n  `INF_SNAP_DEBUG=1` — hybrid/Qwen4/Qwen35/Muse prefix snapshots (logs\n  save/restore and multi-track cache entries/bytes). `INF_SNAP_CACHE_MIB`\n  (default 2048) and `INF_SNAP_MAX` (default 48) bound the multi-track\n  snapshot pool; least-recently-used entries are evicted (at least one is\n  kept, even if it alone exceeds the byte budget).',
     '- `INF_SNAP_STRIDE` (16; 0 = off), `INF_SNAP_KEEP` (8, 1–16),\n  `INF_SNAP_DEBUG=1` — hybrid/Qwen4/Qwen35/Muse prefix snapshots (logs\n  save/restore and multi-track cache entries/bytes). `INF_SNAP_CACHE_MIB`\n  (default 2048) and `INF_SNAP_MAX` (default 48) bound the multi-track\n  snapshot pool; least-recently-used entries are evicted (at least one is\n  kept, even if it alone exceeds the byte budget). `INF_SNAP_DIR=<dir>` —\n  optionally persist prefill/end snapshots to disk and reload matching ones at\n  startup (see prefix-reuse notes; boundary checkpoints stay RAM-only; remove\n  the dir to purge).'),
])

# ------------------------------------------------------------------ README / IMPLEMENTATION_PLAN / PRIOR_ART
rw('README.md', [
    ('**Status: M0–M5 functionally complete; optimization rounds 1–119 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–120 done; docs restructured (goal 6).**'),
])
rw('docs/PRIOR_ART.md', [
    ('Still open: grammar/JSON-constrained decoding (~1–2 wk), optional snapshot\n   RAM/NVMe persistence, token-id history for assistant-boundary reuse.',
     'Still open: grammar/JSON-constrained decoding (~1–2 wk), token-id history\n   for assistant-boundary reuse; optional snapshot persistence landed round 120\n   (`INF_SNAP_DIR`, our own format; no KV-cell sharing).'),
])
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('recent rounds (108–119) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108119).',
     'recent rounds (108–120) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108120).'),
    ('  counters/gauges. Next: optional disk persistence, token-id history for\n  assistant-boundary matches, grammar/JSON decoding; donor-slot sharing remains\n  prior art only.',
     '  counters/gauges. Snapshot persistence **done round 120** (`INF_SNAP_DIR`:\n  prefill/end files reloaded after restart; boundary checkpoints RAM-only). Next:\n  token-id history for assistant-boundary matches, grammar/JSON decoding;\n  donor-slot sharing remains prior art only.'),
    ('   119. Still open: optional RAM/NVMe persistence, token-id history, grammar/JSON,\n   and (only if snapshot copy cost matters) donor slot sharing as in llama.cpp\n   PR #32358 / Magnitude worth formula. Watch Qwen4',
     '   119; snapshot persistence done round 120 (`INF_SNAP_DIR`). Still open:\n   token-id history, grammar/JSON, and (only if snapshot copy cost matters)\n   donor slot sharing as in llama.cpp PR #32358 / Magnitude worth formula.\n   Watch Qwen4'),
])

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–119 | `round113_handoff.md` … `round119_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics |',
     '| 113–120 | `round113_handoff.md` … `round120_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 120' not in s:
    s = s.rstrip() + '''

## Round 120 — persisted snapshots (`INF_SNAP_DIR`)

- **Code (`crates/inferdna2-serve/src/session.rs`):** `StateSnapshot.file`;
  `INF_SNAP_DIR` env (created if missing); prefill/end snapshots written to
  `<dir>/snap-<fnv>.bin` on store, boundary checkpoints RAM-only. File format:
  `INFSNP01` magic, canonical model key, arch, ctx, kind, pos, tokens, f32
  logits, state bytes; `load_persisted_snapshots` at Session open validates
  model/arch/ctx (incompatible files skipped, not deleted; newest mtime wins
  duplicates), applies LRU caps and deletes files of evicted entries;
  `reset()`/`reset_state()` clear memory only; LRU eviction deletes files.
  Tests: file round-trip + wrong model/arch/ctx/magic/truncation rejection +
  content-keyed filenames → serve tests 9→10.
- **Live two-process Qwen4 test** (ctx 1024, q8, real template, `INF_SNAP_DEBUG=1`):
  run 1 A `"The capital of France is"` → 28/0 Paris; B `"The capital of Italy
  is"` → 16/28 Rome; persisted **4 files / 270,296,292 B** (A+B prefill+end).
  Fresh process loaded 4 snapshots (266,322,168 B); A repeat restored pos=28
  **28/28 cached**, same Paris; B repeat **28/28 cached**, same Rome; A turn-2
  **35/53 cached** (`"The capital of Germany is **Berlin**."`); `/slots` after:
  8 entries / 533,748,040 B; restores ~16 ms; prefill/end saves ~37–47 ms.
- **Docs:** qwen4 (persistence format/results/limits), STATUS milestone 120 +
  row/next steps, OPERATIONS env + reuse notes, PLAN P3/P7, PRIOR_ART §6,
  README rounds 1–120, tools/ref README, handoff `round120_handoff.md`. Tests:
  engine 60+13 ignored, gguf 10, model 3, serve 10, tokenizer 4; links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–119',
                  '# Round index — rounds 1–112 + follow-ups 113–120', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 120 docs updated')
