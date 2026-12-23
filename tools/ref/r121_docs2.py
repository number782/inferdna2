def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  60+13 ignored, gguf 10, model 3, **serve 10**, tokenizer 4.

Full round index:'''
new = '''  60+13 ignored, gguf 10, model 3, **serve 10**, tokenizer 4.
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
  temp 0.7 seed 7 request returned logprobs as well (chosen still top-1 on this
  prompt); stream+logprobs 400. Unit test for `log_softmax_topk` (ordering,
  logprob = logit − lse, probabilities sum 1, top_n=0/overflow). Tests: engine
  60+13 ignored, gguf 10, model 3, **serve 11**, tokenizer 4.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–120)', '## Recent milestones (rounds 108–121)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round120_handoff.md`; details for
114–120: `tools/ref/round114_handoff.md` … `round120_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round121_handoff.md`; details for
114–121: `tools/ref/round114_handoff.md` … `round121_handoff.md`; research:''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

rw('docs/MODELS/qwen4.md', [
    ('`cargo test --release --workspace` (round 120: engine 60 passed + 13 ignored, gguf 10, model 3, serve 10, tokenizer 4).',
     '`cargo test --release --workspace` (round 121: engine 60 passed + 13 ignored, gguf 10, model 3, serve 11, tokenizer 4).'),
    ('tool-call/JSON ordering branches are approximated (no server tools API anyway); server `logprobs` unsupported; no image/vision',
     'tool-call/JSON ordering branches are approximated (no server tools API anyway); server `logprobs`/`top_logprobs` supported since round 121 (non-streaming only, raw-logit log-softmax, not with speculative decoding); no image/vision'),
    ('[119](../../tools/ref/round119_handoff.md), [120](../../tools/ref/round120_handoff.md);',
     '[119](../../tools/ref/round119_handoff.md), [120](../../tools/ref/round120_handoff.md), [121](../../tools/ref/round121_handoff.md);'),
])

rw('docs/IMPLEMENTATION_PLAN.md', [
    ('recent rounds (108–120) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108120).',
     'recent rounds (108–121) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108121).'),
    ('- **Optional OpenAI API surface:** tools/function-calling messages pass-through,\n  JSON mode, logprobs; keep single-flight serving contract documented.',
     '- **Optional OpenAI API surface:** **non-streaming `logprobs`/`top_logprobs`\n  done round 121** (chat + completions, raw-logit log-softmax, rejects\n  stream/spec combinations); remaining: tools/function-calling messages\n  pass-through, JSON mode / constrained decoding; keep single-flight contract\n  documented.'),
])

rw('tools/ref/README.md', [
    ('| 113–120 | `round113_handoff.md` … `round120_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots |',
     '| 113–121 | `round113_handoff.md` … `round121_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs |'),
])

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
print('round 121 docs part 2 updated')
