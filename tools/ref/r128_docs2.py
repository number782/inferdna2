def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–127 | `round113_handoff.md` … `round127_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest, 8k e2e, row-oriented QSA, tools/function calling, JSON grammar fuzz, prefetch replay, femto PTQ1_0+FWHT, batch/MTP/DFlash2 assessment, buffered streaming tool-call deltas, `logit_bias` |',
     '| 113–128 | `round113_handoff.md` … `round128_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest, 8k e2e, row-oriented QSA, tools/function calling, JSON grammar fuzz, prefetch replay, femto PTQ1_0+FWHT, batch/MTP/DFlash2 assessment, buffered streaming tool-call deltas, `logit_bias`, rows default on + quiet 4k/8k/16k/32k e2e |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 128' not in s:
    s = s.rstrip() + '''

## Round 128 — row-oriented QSA default on + quiet 4k/8k/16k/32k e2e

- **Quiet-window A/B (rows off → on; radix on; full GPU QSA; identical outputs):**
  - 2058 (r126): prefill 52,134.3 → 50,905.1 ms (−2.4 %), decode 30.1 → 29.4 ms
    (−2.3 %), `" The capital"`.
  - 4096 (ctx 8192): prefill **109,150.0 → 104,811.6 ms** (−4,338 ms, −4.0 %),
    decode **31.4 → 30.2 ms**, `" is Paris"`.
  - 8000 (ctx 8192): off **224,055.5 / 223,951.6 / 224,306.0 ms** (decode
    33.2/34.0/33.0; 0.16 % spread) → on **213,265.6 ms** (37.5 tok/s), decode
    **32.2 ms**, `" The capital"`; −10.84 s prefill (−4.8 %). A first on sample
    (251,941.8 ms) was under external host load; rerun quiet gave 213.3 s (r126
    quiet mismatch: 299.2 s was under external load).
- **Default change:** `qsa_rows_on()` default true (`qwen4_gpu.rs` comment
  updated); `INF_QWEN4_QSA_ROWS=0` disables; `=1` still enables;
  `INF_QWEN4_QSA_ROWS_SPLITS=2..32` unchanged. Rows still q8 only,
  `n_sel>=256`; GQA/f16 paths unchanged.
- **Long prompts (rows default on + radix on):**
  - 16000 tokens, ctx 16384 (`QSA GPU attention: ctx=16384, 200 MiB state`):
    prefill **451,849.3 ms** (35.4 tok/s; 2.12× the 8k 213.3 s), decode
    **34.5 ms/step**, output `" The capital"`.
  - 32000 tokens, ctx 32768 (`ctx=32768, 400 MiB state`): **__T32_ROUNDS__**;
    output `" The capital"`.
- **Tests/build:** `cargo test --release --workspace` green — engine **61
  passed + 19 ignored**, gguf 10, model 3, serve 37, tokenizer 7 (**118 passed
  / 19 ignored**); release rebuilt. Logs `tools/ref/r128_tests.txt`,
  `r128_build.txt`, runs `tools/ref/scan_work/r128_*`.
- **Docs/files:** `crates/inferdna2-engine/src/qwen4_gpu.rs` (rows default on +
  comments only); README/STATUS/OPERATIONS/PRIOR_ART/PLAN/qwen4/ROUNDS/tools
  README + `round128_handoff.md`. No prefetch/code changes beyond rows default.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–127',
                  '# Round index — rounds 1–112 + follow-ups 113–128', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 128 docs part 2 updated (__T32__ placeholders)')
