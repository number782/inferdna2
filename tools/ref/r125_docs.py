def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:110]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('| 2058-token prompt, ctx 4096 | prefill **52.6 s** (r122 split QSA; 56.9 s split-off, 60.5 s pre-r117), decode **32.7 ms/step** (36.7 split-off) | 62.6 s, 37.4 ms/step | 127.3 s, 96.5 ms/step |\n| 2058-token prompt, GQA opt-in |',
     '| 2058-token prompt, ctx 4096 | prefill **52.6 s** (r122 split QSA; 56.9 s split-off, 60.5 s pre-r117), decode **32.7 ms/step** (36.7 split-off) | 62.6 s, 37.4 ms/step | 127.3 s, 96.5 ms/step |\n| 4096-token prompt, ctx 8192 | prefill **110.4 s** (r125; 113.7 s radix-off), decode **31.3 ms/step** (34.8 radix-off) | — (not measured) | — (not measured) |\n| 2058-token prompt, GQA opt-in |'),
    ('Round-111/114 pre-r117 60.5 s baseline used the per-token head path.',
     'Round-111/114 pre-r117 60.5 s baseline used the per-token head path. **Round-125 4096-token A/B (ctx 8192, full GPU QSA):** prefill **113,675.3 → 110,364.3 ms** (−3.31 s, −2.9 %), decode **34.8 → 31.3 ms/step** (−10.1 %), both 2-gen `" is Paris"`; 2058-token prompt radix-off/on 52,766.3 → 52,558.1 ms, decode 32.7 → 32.3 ms, both `" The capital"`. Transient `vkAllocateMemory`/CPU/host-QSA fallbacks during retries were discarded; final runs used `GPU dense+MoE+head` + `QSA GPU attention: ctx=8192, 100 MiB`.'),
    ('Production end-to-end A/B at 4k+ was **not** run this round: Qwen4 `vkAllocateMemory` failed at test time (host CPU fallback 0.7 tok/s) for both `serve` and `run`; the 2058 path itself is unaffected except the last ~7 sparse tokens.',
     '**Round-125 production A/B:** 2058-token prompt radix-off 52,766.3 ms → on 52,558.1 ms (−208 ms, −0.4 %; only the last ~7 sparse tokens take the new path), decode 32.7 → 32.3 ms, both `" The capital"`; 4096-token prompt (ctx 8192) radix-off 113,675.3 ms → on 110,364.3 ms (−3.31 s, −2.9 %), decode 34.8 → 31.3 ms (−10.1 %), both `" is Paris"`. Final runs used full GPU QSA (`ctx=8192, 100 MiB`); attempts that fell back to host QSA/CPU during transient `vkAllocateMemory` pressure were discarded.'),
    ('tiled scorer + radix top-k `qsa_select` for ≥4k **landed round 124** (bench 6.2× at 4096 pools; end-to-end 4k A/B pending a healthy GPU).',
     'tiled scorer + radix top-k `qsa_select` for ≥4k **landed round 124** (bench 6.2× at 4096 pools; r125 4096-token A/B: prefill 113.7→110.4 s, decode 34.8→31.3 ms, identical output).'),
    ('Sparse selection is now O(n_pool) radix instead of O(n_pool²) rank: bench select 0.33 ms/layer at 1024 pools, 0.62 at 2048, 0.79 at 4096, 3.32 at 8192 (bench host-visible pool; production device-local) — still a material long-context cost at 32k, and attention itself remains row-oriented work.',
     'Sparse selection is now O(n_pool) radix instead of O(n_pool²) rank: bench select 0.33 ms/layer at 1024 pools, 0.62 at 2048, 0.79 at 4096, 3.32 at 8192 (bench host-visible pool; production device-local) — still a material long-context cost at 32k, and attention itself remains row-oriented work. Round-125 measured e2e: 4096-token prompt prefill 110.4 s / decode 31.3 ms with radix on (full GPU QSA).'),
    ('`response_format: json_object` constrained decoding since round 123 (BPE byte grammar, streaming, syntax-only; not with logprobs/stop/spec; Qwen4 GPU live run at round 123 hit `vkAllocateMemory` and fell back to CPU — first CPU-fallback JSON request was valid); no tools/`json_schema`; no image/vision',
     '`response_format: json_object` constrained decoding since round 123 (BPE byte grammar, streaming, syntax-only; not with logprobs/stop/spec); Qwen4 live retested round 125 on full GPU: `{"capital": "Paris", "country": "France"}` (2.19 s), Japanese `{"city": "東京", "country": "日本", "greeting": "こんにちは"}` (1.80 s), nested 3-item `items` array with prices (3.94 s); no tools/`json_schema`; no image/vision'),
    ('`cargo test --release --workspace` (round 124: engine 60 passed + 14 ignored, gguf 10, model 3, serve 15, tokenizer 4).',
     '`cargo test --release --workspace` (round 125: engine 60 passed + 14 ignored, gguf 10, model 3, serve 15, tokenizer 4).'),
    ('[124](../../tools/ref/round124_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[124](../../tools/ref/round124_handoff.md), [125](../../tools/ref/round125_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('json+logprobs/json+stop; plain chat unchanged. Qwen4 GPU live run at test\n  time hit `vkAllocateMemory` failures (host fallback 0.7 tok/s); its first\n  CPU-fallback request still returned valid `{"capital": "Paris", "country":\n  "France"}` (72 s), so 248k-vocab behaviour is covered by unit tests + Qwen3\n  live rather than a healthy Qwen4 GPU run.',
     'json+logprobs/json+stop; plain chat unchanged. Qwen4 live retested round 125\n  on the full GPU path (248,320 vocab): `{"capital": "Paris", "country":\n  "France"}` (2.19 s), `{"city": "東京", "country": "日本", "greeting":\n  "こんにちは"}` (1.80 s), nested `items` of 3 `{name, price}` objects (3.94 s)\n  — all valid JSON, finish `stop` (round-123 attempt had hit transient\n  `vkAllocateMemory`; retries that fall back to CPU/host QSA are not valid\n  measurements).'),
    ('  `INF_QWEN4_QSA_RADIX=0` disables the\n  round-124 tiled scorer + radix top-k sparse selection (default on for\n  `n_pool >= 512`, i.e. contexts above 2048 cells; bench 0.64→0.33 ms/layer at\n  1024 pools and 4.89→0.79 ms at 4096 pools, host-visible bench pool).',
     '  `INF_QWEN4_QSA_RADIX=0` disables the\n  round-124 tiled scorer + radix top-k sparse selection (default on for\n  `n_pool >= 512`, i.e. contexts above 2048 cells; bench 0.64→0.33 ms/layer at\n  1024 pools and 4.89→0.79 ms at 4096 pools, host-visible bench pool; round-125\n  4096-token prompt A/B: prefill 113.68→110.36 s, decode 34.8→31.3 ms, output\n  identical; 2058: 52.77→52.56 s).'),
    ('Round-122 split-K q8 QSA attention (default on for n_sel>=64): 2058 prompt\n56.94→52.56 s (decode 36.7→32.7 ms/step), 512 prompt 13.46→13.16 s, outputs\nidentical.',
     'Round-122 split-K q8 QSA attention (default on for n_sel>=64): 2058 prompt\n56.94→52.56 s (decode 36.7→32.7 ms/step), 512 prompt 13.46→13.16 s, outputs\nidentical. Round-124/125 tiled scorer + radix select (sparse n_pool>=512):\n4096-token prompt (ctx 8192) 113.68→110.36 s prefill, decode 34.8→31.3 ms,\nboth `" is Paris"`; 2058 prompt radix off→on 52.77→52.56 s, decode 32.7→32.3 ms,\nboth `" The capital"` (final runs full GPU QSA; transient alloc fallbacks\ndiscarded).'),
])

# ------------------------------------------------------------------ README.md
rw('README.md', [
    ('| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 32.7 ms/step, prefill 52.6 s (r122 split-K QSA; 60.5 s pre-r117; host QSA: 96.5 ms / 127.3 s) |',
     '| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 32.7 ms/step, prefill 52.6 s (r122 split-K QSA; 60.5 s pre-r117; host QSA: 96.5 ms / 127.3 s); 4096-tok ctx8192: 31.3 ms/step, prefill 110.4 s (r125 radix select; 113.7 s off) |'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–124 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–125 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('  37.4 ms (no split for f16); host f32 QSA 127.3 s / 96.5 ms. Cold serve request',
     '  37.4 ms (no split for f16); host f32 QSA 127.3 s / 96.5 ms. 4096-token prompt\n  (ctx 8192): prefill **110.4 s** (113.7 s radix-off), decode **31.3 ms/step**\n  (34.8 radix-off), output `" is Paris"` identical (round-125 A/B, full GPU QSA;\n  2058 radix off/on 52.77→52.56 s, 32.7→32.3 ms, `" The capital"`). Cold serve request'),
    ('   tiled scorer + radix top-k `qsa_select` **done round 124** for sparse\n   `n_pool >= 512` (bench 0.64→0.33 ms/layer at 1024 pools, 4.89→0.79 at 4096;\n   4k e2e A/B pending healthy GPU); then MTP/DFlash2 batched verify (MTP first',
     '   tiled scorer + radix top-k `qsa_select` **done round 124** for sparse\n   `n_pool >= 512`, **validated round 125** (4096-token A/B radix off→on:\n   prefill 113.7→110.4 s, decode 34.8→31.3 ms, output identical; bench\n   0.64→0.33 ms/layer at 1024 pools, 4.89→0.79 at 4096); remaining 8k/32k e2e\n   runs; then MTP/DFlash2 batched verify (MTP first'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  Docs: qwen4/STATUS/OPERATIONS/PLAN/P7/PRIOR_ART §6/README/ROUNDS/handoff.

Full round index:'''
new = '''  Docs: qwen4/STATUS/OPERATIONS/PLAN/P7/PRIOR_ART §6/README/ROUNDS/handoff.
- **125:** **round-124 radix select validated end-to-end + Qwen4 JSON retest**
  (GPU allocation recovered; transient `vkAllocateMemory`/CPU/host-QSA attempts
  discarded, final runs full GPU QSA): 2058 prompt radix off→on **52,766.3 →
  52,558.1 ms**, decode 32.7→32.3 ms, both `" The capital"`; **4096-token prompt
  ctx 8192: prefill 113,675.3 → 110,364.3 ms (−3.31 s, −2.9 %), decode 34.8 →
  31.3 ms (−10.1 %), both `" is Paris"`**. Qwen4 `response_format: json_object`
  live on full GPU (248k vocab): capital `{"capital":"Paris","country":
  "France"}` 2.19 s; Japanese `{"city":"東京","country":"日本","greeting":
  "こんにちは"}` 1.80 s; nested 3-item price array 3.94 s. Tests unchanged/green:
  engine 60+14 ignored, gguf 10, model 3, serve 15, tokenizer 4. Docs:
  qwen4/STATUS/OPERATIONS/PLAN/P7/PRIOR_ART §6/README/ROUNDS/handoff +
  round124 addendum.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–124)', '## Recent milestones (rounds 108–125)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round124_handoff.md`; details for
114–124: `tools/ref/round114_handoff.md` … `round124_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round125_handoff.md`; details for
114–125: `tools/ref/round114_handoff.md` … `round125_handoff.md`; research:''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('recent rounds (108–124) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108124).',
     'recent rounds (108–125) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108125).'),
    ('  CPU-validated; production 4k A/B blocked by `vkAllocateMemory` at test\n  time). Remaining: row-oriented 8-heads/KV geometry (16 cells × 16 residues)',
     '  CPU-validated; round-125 4096-token A/B radix off→on: prefill 113.68→\n  110.36 s (−2.9 %), decode 34.8→31.3 ms (−10.1 %), output identical; 2058:\n  52.77→52.56 s). Remaining: row-oriented 8-heads/KV geometry (16 cells × 16 residues)'),
    ('  for sparse `n_pool >= 512` (bench 4.89→0.79 ms/layer at 4096 pools; 2058\n  prompt last ~7 sparse tokens; 4k e2e pending GPU availability). Next: batch',
     '  for sparse `n_pool >= 512` (bench 4.89→0.79 ms/layer at 4096 pools; r125\n  4096-token A/B prefill 113.7→110.4 s, decode 34.8→31.3 ms, same output).\n  Next: batch'),
    ('   for sparse `n_pool >= 512` (bench 0.64→0.33 ms/layer at 1024 pools,\n   4.89→0.79 at 4096, 15.28→3.32 at 8192; host-visible bench pool; 4k e2e\n   pending GPU availability). Next: batched prefill B=8..32 on existing',
     '   for sparse `n_pool >= 512` (bench 0.64→0.33 ms/layer at 1024 pools,\n   4.89→0.79 at 4096, 15.28→3.32 at 8192; host-visible bench pool; r125\n   4096-token A/B: prefill 113.7→110.4 s, decode 34.8→31.3 ms, same output).\n   Next: batched prefill B=8..32 on existing'),
])

# ------------------------------------------------------------------ PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('   (host-visible bench pool; production pool device-local); default for sparse\n   `n_pool >= 512`; end-to-end 4k+ A/B pending a healthy GPU (Qwen4 alloc\n   failed at test time). Strix "QSA',
     '   (host-visible bench pool; production pool device-local); default for sparse\n   `n_pool >= 512`; **round-125 e2e:** 4096-token prompt prefill 113.68→\n   110.36 s (−2.9 %), decode 34.8→31.3 ms, output identical; 2058\n   52.77→52.56 s, identical. Strix "QSA'),
    ('   `qsa_select` (sparse `n_pool >= 512`; bench 0.64→0.33 ms/layer at 1024,\n   4.89→0.79 at 4096, 15.28→3.32 at 8192; sets CPU-validated; 4k e2e pending\n   GPU). *Next:* batched Qwen4 prefill B=8..32 on',
     '   `qsa_select` (sparse `n_pool >= 512`; bench 0.64→0.33 ms/layer at 1024,\n   4.89→0.79 at 4096, 15.28→3.32 at 8192; sets CPU-validated; r125 4096 e2e\n   prefill 113.7→110.4 s, decode 34.8→31.3 ms, same output). *Next:* batched Qwen4 prefill B=8..32 on'),
])

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–124 | `round113_handoff.md` … `round124_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select` |',
     '| 113–125 | `round113_handoff.md` … `round125_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 125' not in s:
    s = s.rstrip() + '''

## Round 125 — radix-select end-to-end validation + Qwen4 JSON retest

- **Context:** round 124 could not run Qwen4 end-to-end because
  `vkAllocateMemory` failed; round 123's Qwen4 JSON live test hit the same.
  GPU allocations recovered during this round (transient failures still
  occurred on individual attempts: `state alloc failed` → host QSA, or CPU
  fallback; those attempts were detected/aborted and discarded; final runs are
  full `GPU dense+MoE+head` + `QSA GPU attention`).
- **2058-token prompt, ctx 4096, greedy 2-gen:** radix off prefill 52,766.3 ms,
  decode 32.7 ms/step; radix on **52,558.1 ms** (−208 ms, −0.4 %), decode
  32.3 ms; both output `" The capital"`. Only the last ~7 sparse tokens take
  the new select path.
- **4096-token prompt, ctx 8192, greedy 2-gen:** radix off prefill 113,675.3 ms,
  decode 34.8 ms/step; radix on **110,364.3 ms** (−3.31 s, **−2.9 %**), decode
  **31.3 ms/step** (**−10.1 %**); both output `" is Paris"`. Full GPU QSA state
  (`ctx=8192, 100 MiB`) in both final runs.
- **Qwen4 JSON retest (full GPU, 248k vocab, ctx 1024):** `capital` 2.19 s
  `{"capital": "Paris", "country": "France"}`; `unicode` 1.80 s
  `{"city": "東京", "country": "日本", "greeting": "こんにちは"}`; `nested` 3.94 s
  `{"items": [{"name": "Widget", "price": 9.99}, ...]}`; all valid, finish stop.
  Closes the round-123 caveat in docs.
- **Tests:** unchanged/green — engine 60 passed + 14 ignored, gguf 10, model 3,
  serve 15, tokenizer 4. Docs: qwen4/STATUS/OPERATIONS/PLAN P2/P7/PRIOR_ART §6/
  README/ROUNDS/tools README/handoff + round-124 addendum; links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–124',
                  '# Round index — rounds 1–112 + follow-ups 113–125', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ round124 addendum
p = 'tools/ref/round124_handoff.md'
s = open(p, encoding='utf-8').read()
if '## Addendum (round 125)' not in s:
    s = s.rstrip() + '''

## Addendum (round 125) — end-to-end validation done

GPU allocations recovered; transient `vkAllocateMemory`/CPU/host-QSA attempts
were discarded and final runs used full GPU QSA:

- 2058-token prompt ctx 4096: radix off 52,766.3 ms → on **52,558.1 ms**
  (−0.4 %), decode 32.7→32.3 ms, both `" The capital"`.
- 4096-token prompt ctx 8192: radix off 113,675.3 ms → on **110,364.3 ms**
  (−3.31 s, −2.9 %), decode 34.8→31.3 ms (−10.1 %), both `" is Paris"`.

No code change in round 125; see `round125_handoff.md`.
'''
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 125 docs updated')
