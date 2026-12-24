def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ STATUS
rw('docs/STATUS.md', [
    ('| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, non-streaming `logprobs`/`top_logprobs` (round 121), `response_format: json_object` constrained decoding (round 123), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls`/tool round-trips (round 126), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no `json_schema`/streaming tool-call deltas, one model per process |',
     '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, non-streaming `logprobs`/`top_logprobs` (round 121), `response_format: json_object` constrained decoding (round 123), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls`/tool round-trips + buffered streaming `delta.tool_calls` (rounds 126/127), `logit_bias` (round 127), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no `json_schema`/incremental tool-call deltas, one model per process |'),
    ('''    ops. Artifacts: `tools/ref/prefetch_replay.{py,md}`,
    `tools/ref/qwen4_batch_mtp_assessment.md`, `femto_gpu.rs` + shaders.

Full round index:''',
     '''    ops. Artifacts: `tools/ref/prefetch_replay.{py,md}`,
    `tools/ref/qwen4_batch_mtp_assessment.md`, `femto_gpu.rs` + shaders.
- **127 — serving polish; Qwen4 validation blocked by VRAM:**
  - **Streaming tools:** `stream:true` + active `tools` now works (previously 400):
    generation is buffered (markup parseable only at end), then SSE role chunk,
    one `delta.tool_calls` chunk per call (`index/id/type/function{name,arguments}`),
    finish chunk (`finish_reason:"tool_calls"` + usage), `[DONE]`; plain content
    is one content delta + original finish reason; no raw `<tool_call>` markup
    on the wire. Live Qwen3-0.6B: weather stream gave `get_weather` Paris
    arguments + finish `tool_calls`; plain-with-tools content equal to
    non-stream; no-tools stream still real per-token deltas; `tool_choice:"none"`
    normal stream; `json_object`+tools still 400.
  - **`logit_bias`:** chat/completions accept token-id→bias object in
    `-100..100`, added to raw logits before logprobs/JSON masking/sampling;
    invalid keys/values/range 400; rejected with speculation. Live Qwen3-0.6B:
    baseline `"The capital of France is **Paris**"`; ban `"Paris"`(59604) and
    `" Paris"`(12095) → `"**Borde"`; boost +100 → `"ParisParis..."`; completions
    ban → `"…? A) Rome B) Rome"`; stream+ban and logprobs+ban consistent.
  - **Qwen4 rows A/B and 16k/32k e2e not run:** Qwen4 GPU init failed
    `vkAllocateMemory` even at `--ctx 512` (desktop/game apps held VRAM); the
    row kernel remains default OFF and 16k/32k remain pending.
  - **Prefetch follow-up not delivered:** the longer multi-prompt trace /
    held-out replay teammate did not produce a new trace (GPU contention);
    round-126 TUNE/do-not-wire verdict stands.
  - Tests now engine **61+19 ignored**, gguf 10, model 3, **serve 37**,
    tokenizer 7 (**118 passed total**); release rebuilt.

Full round index:'''),
    ('rounds: `tools/ref/round108_handoff.md` … `round126_handoff.md`; details for\n114–126: `tools/ref/round114_handoff.md` … `round126_handoff.md`; research:',
     'rounds: `tools/ref/round108_handoff.md` … `round127_handoff.md`; details for\n114–127: `tools/ref/round114_handoff.md` … `round127_handoff.md`; research:'),
    ('   row-oriented `qsa_attend_rows` done behind env (1.1–1.3× attention dispatch,\n   e2e A/B pending); `qsa_select` radix done r124/125; MTP first (blk.40 30',
     '   row-oriented `qsa_attend_rows` done behind env (1.1–1.3× attention dispatch;\n   2058 e2e −2.4 % prefill/−2.3 % decode; 4096/8k A/B + 16k/32k **blocked by\n   GPU `vkAllocateMemory` failures** in r127, rerun when VRAM free); `qsa_select`\n   radix done r124/125; MTP first (blk.40 30'),
    ('3. **Qwen4 serving usability:** tools/function-calling **done round 126**\n   (non-streaming `tools`/`tool_choice`, tool history, Qwen3 JSON + Qwen4 XML\n   `<tool_call>` parsing, tool-result round-trip; 400 for stream+tools);\n   JSON-object mode + FSM fuzz done r123/126; remaining: `json_schema`/tool-call\n   grammar, streaming tool-call deltas, token-id history, GDN snapshot cost.',
     '3. **Qwen4 serving usability:** tools/function-calling **done r126**, **buffered\n   streaming tool deltas + `logit_bias` done r127**; JSON-object mode + FSM\n   fuzz done r123/126; remaining: `json_schema`/tool-call grammar, incremental\n   (non-buffered) tool deltas, `tool_choice` enforcement, token-id history,\n   GDN snapshot cost.'),
    ('   + MTP verify; Magnitude prefetch offline replay **done round 126 → TUNE/do\n   not wire yet** (41% useful precision; need longer traces/better predictors);',
     '   + MTP verify; Magnitude prefetch offline replay **done round 126 → TUNE/do\n   not wire yet** (41% useful precision; need longer traces/better predictors;\n   round-127 longer-trace follow-up blocked by GPU contention, verdict unchanged);'),
])

# ------------------------------------------------------------------ PLAN P7
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('   (see [prefetch_replay.md](../tools/ref/prefetch_replay.md)). Next: longer\n   multi-prompt traces, token/bigram/span predictors, cache/hot-set tuning.',
     '   (see [prefetch_replay.md](../tools/ref/prefetch_replay.md)). Next: longer\n   multi-prompt traces, token/bigram/span predictors, cache/hot-set tuning.\n   Round-127 longer-trace follow-up was blocked by GPU/VRAM contention; r126\n   verdict stands.'),
])

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–126 | `round113_handoff.md` … `round126_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest, 8k e2e, row-oriented QSA, tools/function calling, JSON grammar fuzz, prefetch replay, femto PTQ1_0+FWHT, batch/MTP/DFlash2 assessment |',
     '| 113–127 | `round113_handoff.md` … `round127_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest, 8k e2e, row-oriented QSA, tools/function calling, JSON grammar fuzz, prefetch replay, femto PTQ1_0+FWHT, batch/MTP/DFlash2 assessment, buffered streaming tool-call deltas, `logit_bias` |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 127' not in s:
    s = s.rstrip() + '''

## Round 127 — serving polish (streaming tool deltas + logit_bias); Qwen4 validation blocked

- **Streaming tools (`stream:true` + active `tools`)**: no longer 400. Because
  `<tool_call>` markup is parseable only at completion, tool-active streams
  buffer the generation, then emit SSE: role chunk `delta:{"role":"assistant",
  "content":null}`, one `delta.tool_calls` chunk per call (`index`, `id`, `type`,
  `function:{name,arguments}`), finish chunk `finish_reason:"tool_calls"` + usage,
  `[DONE]`; plain content is emitted as one content delta + original finish
  reason; errors while buffering use the SSE error event + `[DONE]`; raw
  markup never reaches the wire. `tool_choice:"none"` takes the normal
  per-token streaming path; `json_object`+tools still 400; no-tools stream
  unchanged. Live Qwen3-0.6B Q4: weather stream gave `get_weather`
  `{"city":"Paris"}` + finish `tool_calls` (19 gen tok); plain-with-tools
  content equals non-stream; no-tools stream 30 real token deltas.
- **`logit_bias`**: chat/completions accept object mapping token-id strings to
  biases `-100..100`; entries added to raw logits before logprobs / JSON-mask /
  sampling (`apply_logit_bias`); unknown ids ignored; invalid key/type/range
  400; works with streaming, `json_object`, `tools`, non-stream `logprobs`;
  rejected with speculative decoding (500, `--spec off`). Live Qwen3-0.6B Q4:
  baseline `"The capital of France is **Paris**"`; ban `"Paris"` (59604) and
  `" Paris"` (12095) -> `"The capital of France is **Borde"`; boost 59604 +100
  -> `"ParisParisParisParisParisParisParisParis"`; completions baseline
  `" Paris. The capital of France is also"`, ban -> `"...? A) Rome B) Rome"`;
  stream+ban and logprobs+ban consistent (`logprobs` count 8); 5 bad shapes 400.
- **Tests:** `cargo test --release --workspace` green: engine **61 passed + 19
  ignored**, gguf 10, model 3, **serve 37** (30+5 streaming +2 logit_bias),
  tokenizer 7; **118 passed / 19 ignored**; release rebuilt. Logs
  `tools/ref/r127_tests.txt`, `r127_build.txt`.
- **Blocked / not done:** Qwen4 rows 4096/8k A/B and 16k/32k e2e could not run:
  Qwen4 GPU init failed `vkAllocateMemory` even at `--ctx 512` (desktop/game
  held VRAM); row kernel stays default off, 16k/32k pending. Longer prefetch
  trace/held-out follow-up did not complete (GPU contention); r126 TUNE verdict
  stands. No prefetch/rows code changes this round.
- **Files:** `crates/inferdna2-serve/src/server.rs` (buffered tool SSE +
  `logit_bias` parse/build; +5 tests from streaming tools, +1 test), 
  `crates/inferdna2-serve/src/session.rs` (`GenParams.logit_bias`,
  `apply_logit_bias`, spec rejection, +1 test); docs README/STATUS/OPERATIONS/
  ARCHITECTURE/PLAN/qwen3/qwen4/ROUNDS/tools README + `round127_handoff.md`.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–126',
                  '# Round index — rounds 1–112 + follow-ups 113–127', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 127 docs part 3 updated')
