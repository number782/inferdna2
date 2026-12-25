def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('README.md', [
    ('sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,\n`stop_token_ids`), `logit_bias` (round 127),',
     'sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,\n`stop_token_ids`), `n` choices (round 130; non-streaming chat/completions), `logit_bias` (round 127),'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–129 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–130 done; docs restructured (goal 6).**'),
])

rw('docs/OPERATIONS.md', [
    ('`response_format` (`{"type":"json_object"}`, `{"type":"json_schema",...}` or `{"type":"text"}`; see below), `tools`/`tool_choice` and `logit_bias` (below).',
     '`response_format` (`{"type":"json_object"}`, `{"type":"json_schema",...}` or `{"type":"text"}`; see below), `tools`/`tool_choice`, `logit_bias` and `n` (below).'),
    ('- `POST /v1/completions` — `prompt`, same sampling/stop/stream fields; also\n  accepts `response_format`.',
     '- `POST /v1/completions` — `prompt`, same sampling/stop/stream fields; also\n  accepts `response_format` and `n`.'),
    ('- **Logit bias (round 127):** chat and completions accept `logit_bias`: a JSON',
     '''- **`n` choices (round 130):** non-streaming chat and completions accept
  `n` in `1..=8` (default 1) and return `choices` with `index` `0..n-1`, each
  with its own `message`/`text`, `logprobs` and `finish_reason`. Choices are
  generated sequentially from the same prompt (prefix cache is reused);
  `temperature > 0` seeds choices `seed`, `seed+1`, …; `temperature 0` yields
  identical choices. Tools/JSON-constrained modes/`logit_bias` apply per choice.
  `usage` counts `prompt_tokens` once, sums `completion_tokens` across choices,
  and reports `prompt_tokens_details.cached_tokens` from the first choice.
  `n>1` with `stream:true` returns **400** (non-streaming only); invalid `n`
  (0, >8, non-integer) returns 400. Live Qwen3-0.6B: chat n=2 (indices 0/1;
  temp 0.8 seed 42; usage 21 prompt + 2 completion), chat n=2+logprobs (per-
  choice logprobs), completions n=2, n=1 unchanged, stream+n/invalid n 400.
- **Logit bias (round 127):** chat and completions accept `logit_bias`: a JSON'''),
])

rw('docs/ARCHITECTURE.md', [
    ('  `max_tokens`, `stream`);\n  `Connection: close` per response;',
     '  `max_tokens`, `stream`, `n` (1..=8 non-streaming choices, round 130));\n  `Connection: close` per response;'),
])

rw('docs/MODELS/qwen3.md', [
    ('only one is served; `model` is ignored.',
     'only one is served; `model` is ignored. `n` choices (1..=8) are supported non-streaming for chat/completions (round 130; `stream:true`+`n>1` 400).'),
])

print('n docs updated')
