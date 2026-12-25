def read(p):
    return open(p, encoding='utf-8').read()


def write(p, s):
    open(p, 'w', encoding='utf-8', newline='').write(s)


def rw(p, pairs):
    s = read(p)
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:110]!r}'
        s = s.replace(old, new, 1)
    write(p, s)


rw('tools/ref/README.md', [
    ('| 113–130 | `round113_handoff.md` … `round130_handoff.md` |',
     '| 113–131 | `round113_handoff.md` … `round131_handoff.md` |'),
    ('batch_project primitive, json_schema subset, Qwen4 live tools/prose, held-out prefetch replay, Qwen4 batch e2e (`INF_QWEN4_BATCH`), Qwen3 cache tuning (`--expert-cache-mib 6144`/`INF_MOE_CACHE_FIT`), OpenAI `n` choices, femto GPU forward prototype |',
     'batch_project primitive, json_schema subset, Qwen4 live tools/prose, held-out prefetch replay, Qwen4 batch e2e (`INF_QWEN4_BATCH`), Qwen3 cache tuning (`--expert-cache-mib 6144`/`INF_MOE_CACHE_FIT`), OpenAI `n` choices, femto GPU forward prototype, incremental tool-call streaming, assistant token-id history, femto GPU engine + expert cache (`--femto-gpu`), Muse opt-in GPU verify/prefill, Qwen4 QSA/mHC batch experiments (negative; r130 retained) |'),
])

rw('docs/ARCHITECTURE.md', [
    ('GPU/CPU engines (qwen35, qwen4_gpu, muse, femto_cpu), Runner,',
     'GPU/CPU engines (qwen35, qwen4_gpu, muse/muse_gpu, femto_cpu/femto_gpu), Runner,'),
    ('''  pass-through to the GGUF template, tool-message history, and non-streaming
  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`
  (round 126; `stream:true`+tools buffers generation then emits SSE
  `delta.tool_calls` chunks, round 127; round-129 prose outside blocks kept as
  `content`, emitted as a content delta before tool deltas); SSE
  `data:` chunks + `data: [DONE]`; sampling
  and stop options (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`,
  `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `stop_token_ids`,
  `max_tokens`, `stream`, `n` (1..=8 non-streaming choices, round 130));
  `Connection: close` per response; 400/404 JSON errors. v1 limits: single loaded model
  (no hot-swap), no keep-alive/chunked encoding, no client-disconnect cancellation
  (a dropped client's worker still finishes its token loop), `n=1`, no arbitrary JSON Schema beyond the documented subset (only
  `json_object`/`text` or schema subset), no incremental tool-call deltas
  (streaming tools are buffered). Sampling also accepts `logit_bias` (added to
  raw logits before logprobs/masking/sampling; baseline loop only, rejected with
  speculation).''',
     '''  pass-through to the GGUF template, tool-message history, and non-streaming
  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`
  (round 126; **round-131 incremental streaming**: prose `delta.content` as
  generated, Qwen3 JSON start chunk when `"name"` parses + canonical argument
  fragments at argument/top-level close, Qwen4 XML each call at `</tool_call>`
  close, lazy role chunk, malformed raw-content fallback; round-129 prose
  outside blocks kept as `content`); SSE
  `data:` chunks + `data: [DONE]`; **assistant token-id history (round 131,
  `history.rs`):** plain assistant history before the last user is rewritten to
  PUA sentinels, the template is rendered, and `Tokenizer::encode_with_overrides`
  splices recorded generated content ids back (qwen3*/qwen35*/qwen4exp/
  ernie4_5-moe only; `INF_TOKEN_HISTORY` cap 64, 0 disables; helps only when
  generated ids differ from re-tokenizing the text — live delta 0 on canonical
  generations); sampling
  and stop options (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`,
  `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `stop_token_ids`,
  `max_tokens`, `stream`, `n` (1..=8 non-streaming choices, round 130));
  `Connection: close` per response; 400/404 JSON errors. v1 limits: single loaded model
  (no hot-swap), no keep-alive/chunked encoding, no client-disconnect cancellation
  (a dropped client's worker still finishes its token loop), `n=1`, no arbitrary JSON Schema beyond the documented subset (only
  `json_object`/`text` or schema subset), streaming tool JSON args arrive at
  argument/top-level close (XML at block close), first prose piece's leading
  whitespace kept raw. Sampling also accepts `logit_bias` (added to
  raw logits before logprobs/masking/sampling; baseline loop only, rejected with
  speculation).'''),
])
print('r131 docs part 3 updated')
