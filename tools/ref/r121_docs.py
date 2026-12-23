def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('- `usage` includes `prompt_tokens`, `completion_tokens`, `total_tokens`,\n  `prompt_tokens_details.cached_tokens`; `finish_reason` is `stop` or `length`.\n- Error responses:',
     '- `usage` includes `prompt_tokens`, `completion_tokens`, `total_tokens`,\n  `prompt_tokens_details.cached_tokens`; `finish_reason` is `stop` or `length`.\n- **Logprobs (round 121):** chat accepts `logprobs: true` and optional\n  `top_logprobs: 0..20`; completions accepts `logprobs: N` (0 = off; N top\n  alternatives). Non-streaming only: `stream: true` + logprobs returns 400\n  (`logprobs is not supported with stream=true`). Chat response\n  `choices[0].logprobs = {"content":[{token, logprob, bytes:null,\n  top_logprobs:[{token, logprob, bytes:null}]}]}`; completions response\n  `choices[0].logprobs = {"tokens":[...], "token_logprobs":[...],\n  "top_logprobs":[{token: logprob}]}`. Values are log-softmax of the **raw\n  model logits** (before temperature/penalties), so a greedy top-1 logprob\n  need not be 0 (e.g. Qwen4 `The` = −0.0741); `bytes` is always `null`.\n  Speculative decoding + logprobs is rejected (`--spec off` required).\n- Error responses:'),
    ('- **Not implemented:** tools/function-calling API (`tools`/`tool_calls`),\n  `response_format`/JSON mode, logprobs, multi-user auth/rate limiting.',
     '- **Not implemented:** tools/function-calling API (`tools`/`tool_calls`),\n  `response_format`/JSON mode, streaming logprobs, multi-user auth/rate limiting.'),
])

# ------------------------------------------------------------------ README.md
rw('README.md', [
    ('`POST /v1/completions`, diagnostics `GET /slots` (prefix-snapshot pool and\nrequest counters, JSON) and `GET /metrics` (Prometheus text), SSE streaming,\nsampling (`temperature`, `top_p`,',
     '`POST /v1/completions`, diagnostics `GET /slots` (prefix-snapshot pool and\nrequest counters, JSON) and `GET /metrics` (Prometheus text), SSE streaming,\nnon-streaming `logprobs`/`top_logprobs` (chat; `logprobs: N` for completions),\nsampling (`temperature`, `top_p`,'),
    ('`cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), and Muse vision\n`image_url` (data/file/local; no HTTP fetch). It is a **single-flight worker**\n(one request at a time) with no auth, no tool-calling/JSON-mode API and no\nbatching; one model per process.',
     '`cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), non-streaming\n`logprobs`/`top_logprobs`, and Muse vision `image_url` (data/file/local; no HTTP\nfetch). It is a **single-flight worker** (one request at a time) with no auth,\nno tool-calling/JSON-mode API and no batching; one model per process.'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–120 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–121 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ ARCHITECTURE.md
rw('docs/ARCHITECTURE.md', [
    ('  (SSE streaming + non-stream), `/v1/completions` (SSE streaming + non-stream),\n  and diagnostics `/slots` (snapshot pool + counters, JSON) / `/metrics`\n  (Prometheus text; last published worker state, no queue round-trip); `usage`',
     '  (SSE streaming + non-stream), `/v1/completions` (SSE streaming + non-stream),\n  and diagnostics `/slots` (snapshot pool + counters, JSON) / `/metrics`\n  (Prometheus text; last published worker state, no queue round-trip); `usage`\n  with prompt/completion token counts; non-streaming `logprobs`/`top_logprobs`\n  (raw-logit log-softmax; streaming logprobs unsupported); `usage`'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no tools/JSON-mode/logprobs, one model per process |',
     '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, non-streaming `logprobs`/`top_logprobs` (round 121), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no tools/JSON-mode, one model per process |'),
    ('3. **Qwen4 serving usability:** multi-track prefix cache **done round 118**,\n   `/slots`+`/metrics` diagnostics **done round 119**, snapshot persistence\n   **done round 120**; next: token-id history for better multi-turn\n   `cached_tokens`, trim GDN snapshot cost, optional OpenAI tools/JSON mode.',
     '3. **Qwen4 serving usability:** multi-track prefix cache **done round 118**,\n   `/slots`+`/metrics` diagnostics **done round 119**, snapshot persistence\n   **done round 120**, non-streaming `logprobs` **done round 121**; next:\n   token-id history for better multi-turn `cached_tokens`, trim GDN snapshot\n   cost, optional OpenAI tools/JSON mode.'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  (new diagnostics view test).

Full round index:'''
new = '''  (new diagnostics view test).
- **121:** **non-streaming `logprobs`/`top_logprobs`** (chat: `logprobs: true`
  + `top_logprobs: 0..20`; completions: `logprobs: N`). `GenParams`/`GenResult`
  carry `logprobs`/`top_logprobs`; baseline loop computes raw-logit log-softmax
  (`log_softmax_topk`, chosen logprob + top-N alternatives) only when requested;
  spec+logprobs rejected (`--spec off`); stream+logprobs → 400. Chat returns
  `choices[].logprobs.content[{token,logprob,bytes:null,top_logprobs}]`;
  completions returns `{tokens,token_logprobs,top_logprobs:[map]}`. Live Qwen4
  (ctx 1024, greedy): chat 4-gen `The` −0.07411 / ` capital` −6.4e-5 / ` of`
  −2.1e-4 / ` France` −1.2e-3, top-3 each, chosen = top-1 (greedy); no-top case
  `top_logprobs: []`; completions 4 tokens with 2 alternatives each; sampled
  temp 0.7 seed 7 gave chosen `The` −0.07411 (top-2 −2.92 at logit before
  sampling; chosen = top-1 on this prompt); stream+logprobs 400. Unit test for
  `log_softmax_topk` (ordering, logprob = logit − lse, probabilities sum 1,
  top_n=0/overflow). Tests: engine 60+13 ignored, gguf 10, model 3, **serve 11**,
  tokenizer 4.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–120)', '## Recent milestones (rounds 108–121)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round120_handoff.md`; details for
114–120: `tools/ref/round114_handoff.md` … `round120_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round121_handoff.md`; details for
114–121: `tools/ref/round114_handoff.md` … `round121_handoff.md`; research:''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('`cargo test --release --workspace` (round 120: engine 60 passed + 13 ignored, gguf 10, model 3, serve 10, tokenizer 4).',
     '`cargo test --release --workspace` (round 121: engine 60 passed + 13 ignored, gguf 10, model 3, serve 11, tokenizer 4).'),
    ('tool-call/JSON ordering branches are approximated (no server tools API anyway); server `logprobs` unsupported; no image/vision',
     'tool-call/JSON ordering branches are approximated (no server tools API anyway); server `logprobs`/`top_logprobs` supported since round 121 (non-streaming only, raw-logit log-softmax, not with speculative decoding); no image/vision'),
    ('[119](../../tools/ref/round119_handoff.md), [120](../../tools/ref/round120_handoff.md);',
     '[119](../../tools/ref/round119_handoff.md), [120](../../tools/ref/round120_handoff.md), [121](../../tools/ref/round121_handoff.md);'),
])

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('recent rounds (108–120) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108120).',
     'recent rounds (108–121) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108121).'),
    ('- **Optional OpenAI API surface:** tools/function-calling messages pass-through,\n  JSON mode, logprobs; keep single-flight serving contract documented.',
     '- **Optional OpenAI API surface:** **non-streaming `logprobs`/`top_logprobs`\n  done round 121** (chat + completions, raw-logit log-softmax, rejects\n  stream/spec combinations); remaining: tools/function-calling messages\n  pass-through, JSON mode / constrained decoding; keep single-flight contract\n  documented.'),
])

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–120 | `round113_handoff.md` … `round120_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots |',
     '| 113–121 | `round113_handoff.md` … `round121_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 121' not in s:
    s = s.rstrip() + '''

## Round 121 — non-streaming `logprobs`/`top_logprobs`

- **Code (`session.rs`, `server.rs`, CLI GenParams literals):** `GenParams`
  gains `logprobs: bool` + `top_logprobs: usize`; `GenResult` gains
  `Vec<TokenLogprob>` (token, chosen logprob, top alternatives). Helper
  `log_softmax_topk` computes raw-logit log-softmax + top-N; baseline loop
  records one entry per emitted token (including stop-string-trimmed tokens,
  excluding EOS/stop tokens that don't enter `tokens`). Speculative decoding +
  logprobs rejected (`--spec off`); `stream: true` + logprobs → 400. Chat
  response `choices[].logprobs.content`; completions
  `tokens`/`token_logprobs`/`top_logprobs` maps. `build_params` parses chat
  bool/`top_logprobs` and completions numeric `logprobs`.
- **Live Qwen4 test** (ctx 1024, greedy): chat 4 tokens `The`/` capital`/` of`/
  ` France` with logprobs −0.07411/−6.4e-5/−2.1e-4/−1.2e-3 and 3 alternatives
  each (chosen = top-1); `logprobs: true` without `top_logprobs` → empty top
  list; completions 4 tokens ` Paris`/`.`/` The`/` capital`, logprobs
  −1.098/−0.496/−1.610/−0.236, 2 alternatives per token; `stream: true` +
  logprobs → 400; temp 0.7 seed 7 request returned logprobs as well.
- **Tests:** `log_softmax_topk_orders_and_normalizes` (ordering, logprob =
  logit − lse, probabilities sum 1, top_n=0/overflow). Serve tests 10→11.
- **Docs:** OPERATIONS (request/response semantics, raw-logit caveat,
  non-stream/spec limits), README, ARCHITECTURE, qwen4, STATUS milestone/row/
  next steps, PLAN P3, tools/ref README, handoff `round121_handoff.md`.
  Tests: engine 60+13 ignored, gguf 10, model 3, serve 11, tokenizer 4;
  links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–120',
                  '# Round index — rounds 1–112 + follow-ups 113–121', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 121 docs updated')
