def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('`cargo test --release --workspace` (round 117: engine 60 passed + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4).',
     '`cargo test --release --workspace` (round 118: engine 60 passed + 13 ignored, gguf 10, model 3, serve 8, tokenizer 4).'),
    ('Snapshots (`Q4SN` v1): GDN delta 60 MiB + conv 2.9 MiB + PLE ~0.1 MiB + QSA K/V cells `0..pos` + pooled blocks + raw ring. **~67 MiB** short prefixes (pos 17/64/93), **~270 MiB** at a full 16k q8 prefix; save **~40 ms**, restore **~15 ms**; staged via a 16 MiB buffer. Session keeps prefill, end and ≤8 boundary snapshots.',
     'Snapshots (`Q4SN` v1): GDN delta 60 MiB + conv 2.9 MiB + PLE ~0.1 MiB + QSA K/V cells `0..pos` + pooled blocks + raw ring. **~67 MiB** short prefixes (pos 17/64/93), **~270 MiB** at a full 16k q8 prefix; save **~40 ms**, restore **~15 ms**; staged via a 16 MiB buffer. Session keeps a **multi-track** LRU pool (round 118) of prefill/end/boundary snapshots keyed by token prefix, capped by `INF_SNAP_CACHE_MIB` (default 2048) and `INF_SNAP_MAX` (default 48).'),
    ('- **Snapshots with the real template (round 114, serve, ctx 4096, q8):**',
     '- **Multi-track prefix cache (round 118, serve, ctx 1024, q8, real template):** snapshots are now self-keyed by their token prefix (`tokens = 0..pos`), so several conversation tracks coexist in one LRU pool. A new request restores the longest matching snapshot from *any* retained track and keeps previously seen tracks warm for a switch back (previously the next different prompt discarded the old track). `INF_SNAP_DEBUG=1` logs `[snap] restore pos=… (N tracked)` and `[snap] cache entries=… bytes=…`; LRU bounds are `INF_SNAP_CACHE_MIB` (default 2048) and `INF_SNAP_MAX` (default 48), keeping at least one snapshot even if a single one exceeds budget. Live run: conversation A `"The capital of France is"` cold 28/0 **1477 ms**; B `"The capital of Italy is"` 28 prompt tokens **16 cached** (restored A\'s periodic pos-16 checkpoint on the shared system/header prefix; 12 new tokens) **704 ms**, content `"**Rome** (Roma).\\n\\n"` (new completion, not stale A); A again **28/28 cached, 298 ms**, same `"The capital of France is **Paris**."`; A turn 2 **35/53 cached, 873 ms**, `"The capital of Germany is **Berlin**."`; B again **28/28, 298 ms**, same Rome; B turn 2 **35/52, 715 ms**. The pool grew to 15 entries / ~954 MiB over the 7-request run. Draft-attached sessions only restore snapshots along the live KV sequence (draft KV is rewound with `set_pos`).\n- **Snapshots with the real template (round 114, serve, ctx 4096, q8):**'),
    ('- **Snapshots only on the full GPU path**: `HOST_MOE`, `HOST_QSA`, `GPU_TRACE`, `GPU=0` replay fully. Multi-turn `cached_tokens` stops at the assistant-header boundary when re-tokenized assistant text differs from generated ids; matching ids would need the server to keep token ids with messages.',
     '- **Snapshots only on the full GPU path**: `HOST_MOE`, `HOST_QSA`, `GPU_TRACE`, `GPU=0` replay fully. Multi-turn `cached_tokens` stops at the assistant-header boundary when re-tokenized assistant text differs from generated ids; matching ids would need the server to keep token ids with messages. Multi-track state is RAM-only (lost on process restart), LRU-capped by `INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`; with a draft model loaded, only snapshots along the current KV sequence are eligible.'),
    ('- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, snapshot arms; open log says prefix snapshots when GPU MoE+QSA active),',
     '- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, self-keyed multi-track snapshot pool + LRU, snapshot arms; open log says prefix snapshots when GPU MoE+QSA active),'),
    ('[117](../../tools/ref/round117_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6 (round-116 scan + round-117 verified deep reads: Citri Vulkan Qwen4/DFlash2, QSA prefill, Magnitude, PrismML); [scan_qwen4_prefill_spec.md](../../tools/ref/scan_qwen4_prefill_spec.md);',
     '[117](../../tools/ref/round117_handoff.md), [118](../../tools/ref/round118_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6 (round-116 scan + round-117 verified deep reads: Citri Vulkan Qwen4/DFlash2, QSA prefill, Magnitude, PrismML); [scan_qwen4_prefill_spec.md](../../tools/ref/scan_qwen4_prefill_spec.md);'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('Identical prompts: full reuse; multi-turn: LCP/assistant-header boundary. Round 114/115 with the real Qwen4 template: identical prompt 1548 → 297 ms (`cached_tokens=28`); short turn-2 `cached_tokens=35/53` (971 vs 2430 ms); long-prefix turn `cached_tokens=77/95` (989 vs 3864 ms). Round-111 17/17, 13/40, 64/90 used the earlier ChatML fallback prompt. |',
     'Identical prompts: full reuse; multi-turn: LCP/assistant-header boundary. Round 114/115 with the real Qwen4 template: identical prompt 1548 → 297 ms (`cached_tokens=28`); short turn-2 `cached_tokens=35/53` (971 vs 2430 ms); long-prefix turn `cached_tokens=77/95` (989 vs 3864 ms). **Round 118:** multi-track self-keyed snapshot pool (LRU `INF_SNAP_CACHE_MIB` 2048 / `INF_SNAP_MAX` 48) — tracks coexist and restore across switches (A 28/28 298 ms; B 16/28 704 ms; A turn-2 35/53 873 ms; B turn-2 35/52 715 ms). Round-111 17/17, 13/40, 64/90 used the earlier ChatML fallback prompt. |'),
    ('96.5 ms. Cold serve request (17-token chat + 8 gen) ≈ 1.0 s; repeat identical\n  prompt (snapshot reuse) ≈ 0.3 s.',
     '96.5 ms. Cold serve request (17-token chat + 8 gen) ≈ 1.0 s; repeat identical\n  prompt (snapshot reuse) ≈ 0.3 s. Multi-track (round 118): switching back to a\n  previous conversation restores its snapshots (A 28/28 298 ms; B 16/28 704 ms;\n  A turn-2 35/53 873 ms; B turn-2 35/52 715 ms).'),
    ('Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these\nrounds: `tools/ref/round108_handoff.md` … `round117_handoff.md`; details for\n114–117: `tools/ref/round114_handoff.md` … `round117_handoff.md`; research:\n[PRIOR_ART.md](PRIOR_ART.md) §6 + `tools/ref/engine_list_scan.md` + round-117\nverified deep reads `tools/ref/scan_{qwen4_prefill_spec,magnitude_llama,femto_prior}.md`.',
     'Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these\nrounds: `tools/ref/round108_handoff.md` … `round118_handoff.md`; details for\n114–118: `tools/ref/round114_handoff.md` … `round118_handoff.md`; research:\n[PRIOR_ART.md](PRIOR_ART.md) §6 + `tools/ref/engine_list_scan.md` + round-117\nverified deep reads `tools/ref/scan_{qwen4_prefill_spec,magnitude_llama,femto_prior}.md`.'),
    ('3. **Qwen4 serving usability:** token-id history for better multi-turn\n   `cached_tokens`; trim GDN snapshot cost; optional OpenAI tools/JSON mode.',
     '3. **Qwen4 serving usability:** multi-track prefix cache **done round 118**;\n   next: `/slots`+`/metrics` introspection, token-id history for better\n   multi-turn `cached_tokens`, trim GDN snapshot cost, optional OpenAI\n   tools/JSON mode.'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  P7; tests unchanged/green (60+13, 10, 3, 6, 4).

Full round index:'''
new = '''  P7; tests green (60+13, 10, 3, 6, 4).
- **118:** **multi-track prefix cache** in `Session` (serve tests 6→8): snapshots
  are self-keyed by their token prefix and kept in one LRU pool
  (`INF_SNAP_CACHE_MIB` default 2048, `INF_SNAP_MAX` default 48), so several
  conversation tracks coexist; a new request restores the longest matching
  snapshot from any track and switching back stays warm. Live Qwen4 serve
  (ctx 1024, real template): A cold 28/0 1477 ms; B 16/28 cached 704 ms (shared
  pos-16 periodic checkpoint; new Rome completion); A again 28/28 298 ms; A
  turn-2 35/53 873 ms; B again 28/28 298 ms; B turn-2 35/52 715 ms; 15 entries /
  ~954 MiB retained. Draft-attached sessions only restore along the live KV.
  Tests: engine 60+13 ignored, gguf 10, model 3, **serve 8**, tokenizer 4.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–117)', '## Recent milestones (rounds 108–118)', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('- `INF_SNAP_STRIDE` (16; 0 = off), `INF_SNAP_KEEP` (8, 1–16),\n  `INF_SNAP_DEBUG=1` — hybrid/Qwen4/Qwen35/Muse prefix snapshots.',
     '- `INF_SNAP_STRIDE` (16; 0 = off), `INF_SNAP_KEEP` (8, 1–16),\n  `INF_SNAP_DEBUG=1` — hybrid/Qwen4/Qwen35/Muse prefix snapshots (logs\n  save/restore and multi-track cache entries/bytes). `INF_SNAP_CACHE_MIB`\n  (default 2048) and `INF_SNAP_MAX` (default 48) bound the multi-track\n  snapshot pool; least-recently-used entries are evicted (at least one is\n  kept, even if it alone exceeds the byte budget).'),
])
# append multi-track note to reuse bullet via unique anchor
s = open('docs/OPERATIONS.md', encoding='utf-8').read()
old = '''  snapshot, restore 15.2 ms. Round-111 numbers (17/17, 13/40, 64/90) were
  measured with the built-in ChatML fallback prompt.'''
new = '''  snapshot, restore 15.2 ms. Round-111 numbers (17/17, 13/40, 64/90) were
  measured with the built-in ChatML fallback prompt. **Round 118 multi-track:**
  snapshots are keyed by token prefix in one LRU pool
  (`INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`); several conversation tracks stay warm
  and switching back restores them. Live run (ctx 1024): A cold 28/0 1477 ms;
  B 16/28 704 ms; A again 28/28 298 ms; A turn-2 35/53 873 ms; B again 28/28
  298 ms; B turn-2 35/52 715 ms. Draft-attached sessions only restore snapshots
  along the live KV sequence. `INF_SNAP_DEBUG=1` logs `restore pos=… (N tracked)`
  and `cache entries=… bytes=…` (with `INF_SNAP_DEBUG=1` it adds one line per
  stored snapshot).'''
assert old in s
s = s.replace(old, new, 1)
old = '''990 ms with `cached_tokens=77/95` vs 3864 ms fresh. Round-117 headless Qwen4'''
new = '''990 ms with `cached_tokens=77/95` vs 3864 ms fresh. Round-118 multi-track:
A cold 1477 ms; B 16/28 704 ms; A again 28/28 298 ms; A turn-2 35/53 873 ms;
B again 28/28 298 ms; B turn-2 35/52 715 ms (ctx 1024). Round-117 headless Qwen4'''
if old in s:
    s = s.replace(old, new, 1)
else:
    # the earlier text uses 989 ms
    old2 = '''989 ms with `cached_tokens=77/95` vs 3864 ms fresh. Round-117 headless Qwen4'''
    assert old2 in s, 'OPERATIONS typical timings anchor'
    s = s.replace(old2, old2.replace('Round-117 headless Qwen4', 'Round-118 multi-track: A cold 1477 ms; B 16/28 704 ms; A again 28/28 298 ms; A turn-2 35/53 873 ms; B again 28/28 298 ms; B turn-2 35/52 715 ms (ctx 1024). Round-117 headless Qwen4'), 1)
open('docs/OPERATIONS.md', 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ PLAN
p = 'docs/IMPLEMENTATION_PLAN.md'
s = open(p, encoding='utf-8').read()
s = s.replace('recent rounds (108–117) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108117).',
              'recent rounds (108–118) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108118).', 1)
old = '''- **Better multi-turn `cached_tokens`:** retain generated token ids/history so
  assistant text re-tokenisation does not stop LCP at the header boundary;
  validate against identical-prompt + canonical chat cases. (Qwen4 real
  template — round 114–115 — validated: identical 28/28, short turn-2 35/53,
  long-prefix 77/95 with 989 vs 3864 ms; old 17/17, 13/40, 64/90 were the
  ChatML-fallback prompt.)'''
new = old + '''
- **Multi-track prefix cache (done round 118):** `Session` retains full-state
  snapshots self-keyed by token prefix in one LRU pool
  (`INF_SNAP_CACHE_MIB` 2048 / `INF_SNAP_MAX` 48), so several conversation
  tracks coexist and switching back restores them (A 28/28 298 ms, B 16/28
  704 ms, A turn-2 35/53 873 ms, B turn-2 35/52 715 ms). Next: `/slots` +
  `/metrics` introspection, optional disk persistence, token-id history for
  assistant-boundary matches; donor-slot sharing remains prior art only.'''
assert old in s
s = s.replace(old, new, 1)
old = '''4. **Multi-track prefix cache** (P3): llama.cpp PR #32358 shared-prefix slots
   (`copy_prefix_to`, donor sharing, wait only if ≥256 tokens saved) + global
   `server_prompt_cache`; Magnitude path-keyed tree with shared rows,
   2048-token checkpoints, worth `saved_tokens·(hits+1)/(lookups+2)`; Q4SN
   snapshots stay. 3–5 d experiment; watch Qwen4 QSA checkpoint/cell-order
   drift and logits-change warning on shared cell frees.'''
new = '''4. **Multi-track prefix cache** (P3): **done round 118** — self-keyed snapshot
   pool across tracks + LRU caps (`INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`); live
   serve: A/B switch-back restored 28/28 298 ms, B 16/28 704 ms, A turn-2 35/53
   873 ms, B turn-2 35/52 715 ms. Still open: `/slots` + `/metrics` introspection,
   optional RAM/NVMe persistence, and (only if snapshot copy cost matters) donor
   slot sharing as in llama.cpp PR #32358 / Magnitude worth formula. Watch Qwen4
   QSA checkpoint/cell-order drift and the logits-change warning on shared cell
   frees if sharing lands.'''
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ README / tools README
rw('README.md', [
    ('**Status: M0–M5 functionally complete; optimization rounds 1–117 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–118 done; docs restructured (goal 6).**'),
])
rw('tools/ref/README.md', [
    ('| 113–117 | `round113_handoff.md` … `round117_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads + Qwen4 headless prefill |',
     '| 113–118 | `round113_handoff.md` … `round118_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 118' not in s:
    s = s.rstrip() + '''

## Round 118 — multi-track prefix cache (Session snapshots across tracks)

- **Code (`crates/inferdna2-serve/src/session.rs`):** `StateSnapshot` now stores
  `tokens` (prefix `0..pos`), `kind` (End/Prefill/Boundary) and an LRU stamp.
  Replaced the single-track `prefill_snapshot`/`end_snapshot`/`boundary_snapshots`
  fields with one self-keyed `snapshots` pool (+ `snap_clock`). On each request
  `snapshot_candidates` lists matching snapshots from any retained track
  (longest prefix; ties End > Prefill > Boundary, newer first; pos==prompt.len
  requires logits; draft-attached sessions only along the live KV); restore
  keeps the pool intact and touches LRU. New prefill/end/boundary snapshots are
  deduped by `(kind, tokens)` and LRU-pruned by `INF_SNAP_CACHE_MIB` (default
  2048) and `INF_SNAP_MAX` (default 48), keeping ≥1 entry. `reset()`/
  `reset_state()` still clear the cache. Unit tests for candidate ordering
  (prefix/match/kind/draft filter, boundary-no-logits at prompt length) and LRU
  prune (entry cap, byte cap, tiny-budget keep-one): serve tests 6→8.
- **Live Qwen4 serve** (ctx 1024, q8, real template, `INF_SNAP_DEBUG=1`):
  A `"The capital of France is"` cold 28/0 1477 ms, `"The capital of France is
  **Paris**."`; B `"The capital of Italy is"` 28 prompt **16 cached** 704 ms
  (restored A's periodic pos-16 checkpoint on the shared prefix; new content
  `"**Rome** (Roma).\\n\\n"`); A again **28/28 298 ms** (same Paris); A turn-2
  **35/53 873 ms** (`"The capital of Germany is **Berlin**."`); B again
  **28/28 298 ms** (same Rome); B turn-2 **35/52 715 ms**. Pool: 15 entries /
  ~954 MiB after 7 requests; nothing evicted under 2 GiB. Snapshot saves ~40 ms,
  restores ~15 ms (unchanged).
- **Docs:** qwen4 (multi-track behavior, env, live numbers, limits), STATUS
  (milestone 118, reuse row, performance, next steps), OPERATIONS (env + timings),
  PLAN P3/P7 #4 done, README rounds 1–118, tools/ref README, handoff
  `round118_handoff.md`. Tests: engine 60+13 ignored, gguf 10, model 3, serve 8,
  tokenizer 4; links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–117',
                  '# Round index — rounds 1–112 + follow-ups 113–118', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 118 docs updated')
