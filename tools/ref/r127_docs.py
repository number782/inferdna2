def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ README
rw('README.md', [
    ('`stop_token_ids`), `usage` with `cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), OpenAI `tools` /\n`tool_choice` pass-through with non-streaming `<tool_call>` parsing into\n`message.tool_calls` + tool-result round-trips (round 126), and Muse vision',
     '`stop_token_ids`), `logit_bias` (round 127), `usage` with `cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), OpenAI `tools` /\n`tool_choice` pass-through with `<tool_call>` parsing into `message.tool_calls`\n+ tool-result round-trips (non-streaming; round-127 streaming tools buffered\ninto SSE `delta.tool_calls` chunks), and Muse vision'),
    ('`json_schema`/streaming tool-call deltas and no batching; one model per process.',
     '`json_schema`/incremental tool-call deltas (streaming tools are buffered) and no batching; one model per process.'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–126 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–127 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ OPERATIONS
rw('docs/OPERATIONS.md', [
    ('`response_format` (`{"type":"json_object"}` or `{"type":"text"}`; see below).',
     '`response_format` (`{"type":"json_object"}` or `{"type":"text"}`; see below), `tools`/`tool_choice` and `logit_bias` (below).'),
    ('- **Tools / function calling (round 126):** chat accepts OpenAI `tools`',
     '''- **Logit bias (round 127):** chat and completions accept `logit_bias`: a JSON
  object mapping token-id strings to additive biases in `-100..100` (e.g.
  `{"59604": -100}`). Entries are added to the raw logits before logprobs /
  JSON-constraint masking / sampling; unknown token ids are ignored; invalid
  keys (non-u32), non-numeric values or out-of-range values return **400**.
  Works with streaming, `json_object`, `tools` and non-streaming `logprobs`;
  rejected when speculative decoding is active (500; use `--spec off`). Live
  Qwen3-0.6B: baseline `"The capital of France is **Paris**"`; banning both
  `"Paris"` (59604) and `" Paris"` (12095) -> `"The capital of France is
  **Borde"`; boosting 59604 +100 -> `"ParisParisParis..."`; completions ban ->
  `"...? A) Rome B) Rome"`; stream+ban and logprobs+ban (`logprobs` count 8)
  consistent; bad shapes/values 400.
- **Tools / function calling (round 126, streaming round 127):** chat accepts OpenAI `tools`'''),
    ('  Non-streaming responses with tools parse model output in both forms:',
     '  Responses with tools parse model output in both forms:'),
    ('  plain content. **400:** `stream:true`+tools, `json_object`+tools (unless',
     '''  plain content. **Streaming with tools (round 127):** `stream:true` + active
  tools is supported; generation is buffered (markup is only parseable at end)
  and then emitted as SSE: role chunk (`delta:{"role":"assistant",
  "content":null}`), one `delta.tool_calls` chunk per call (`index`, `id`,
  `type`, `function:{name,arguments}`), finish chunk (`finish_reason:
  "tool_calls"` + `usage`), then `[DONE]`; no raw markup is emitted. Plain
  content is emitted as one content delta + original finish reason; errors while
  buffering become SSE error events + `[DONE]`; `tool_choice:"none"` takes the
  normal real-token stream path. **400:** `json_object`+tools (unless'''),
    ('  **Limits:** no streaming tool-call deltas; `required`/named tool_choice not',
     '  **Limits:** streaming tool calls are **buffered** (no incremental tool-call\n  deltas; first chunk arrives only after full generation; plain tools+stream is\n  one content delta); `required`/named tool_choice not'),
    ('- **Not implemented:** `response_format: json_schema` / arbitrary grammar /\n  tool-call grammar, streaming tool-call deltas, `tool_choice` enforcement,\n  streaming logprobs, multi-user auth/rate limiting. `json_object` object mode\n  (round 123) and non-streaming `tools`/`tool_calls` (round 126) are supported\n  (see above).',
     '- **Not implemented:** `response_format: json_schema` / arbitrary grammar /\n  tool-call grammar, incremental tool-call deltas, `tool_choice` enforcement,\n  streaming logprobs, multi-user auth/rate limiting. `json_object` object mode\n  (round 123), `tools`/`tool_calls` non-stream + buffered stream (rounds\n  126/127) and `logit_bias` (round 127) are supported (see above).'),
])

# ------------------------------------------------------------------ ARCHITECTURE
rw('docs/ARCHITECTURE.md', [
    ('  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; no `json_schema`/streaming deltas); SSE',
     '  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; `stream:true`+tools buffers generation then emits SSE\n  `delta.tool_calls` chunks, round 127); SSE'),
    ('  `json_schema`/arbitrary grammar (only `json_object`/`text`), no streaming tool-call deltas.',
     '  `json_schema`/arbitrary grammar (only `json_object`/`text`), no incremental\n  tool-call deltas (streaming tools are buffered). Sampling also accepts\n  `logit_bias` (added to raw logits before logprobs/masking/sampling; baseline\n  loop only, rejected with speculation).'),
])

# ------------------------------------------------------------------ qwen3
rw('docs/MODELS/qwen3.md', [
    ('`response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only), and `tools`/`tool_choice` (round 126: pass-through to the GGUF template, non-streaming `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips). Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no `json_schema`/streaming tool-call deltas/streaming-logprobs/auth.',
     '`response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only), `tools`/`tool_choice` (round 126: pass-through to the GGUF template, `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips; round-127 `stream:true`+tools buffers then emits SSE `delta.tool_calls` chunks), and `logit_bias` (round 127: token-id additive bias -100..100 before logprobs/masking/sampling). Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no `json_schema`/incremental tool-call deltas/streaming-logprobs/auth.'),
    ('7. **Serve limitations:** single-flight, one model per process, no `json_schema`/streaming tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object` constrained decoding and non-streaming `tools` (Qwen3 JSON `<tool_call>` form) are supported; Qwen3-0.6B live weather tool + tool-result round trip validated round 126; `/v1/models` lists siblings though only one is served; `model` is ignored.',
     '7. **Serve limitations:** single-flight, one model per process, no `json_schema`/incremental tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object` constrained decoding, `logit_bias`, and `tools` (Qwen3 JSON `<tool_call>` form; non-stream + buffered stream) are supported; Qwen3-0.6B live weather tool + tool-result round trip validated round 126; streaming tool deltas/live Qwen3 validated round 127; `/v1/models` lists siblings though only one is served; `model` is ignored.'),
])

# ------------------------------------------------------------------ qwen4
rw('docs/MODELS/qwen4.md', [
    ('decode **30.1 → 29.4 ms**, both `" The capital"` (single pair; default stays off pending a 4096 A/B).',
     'decode **30.1 → 29.4 ms**, both `" The capital"` (single pair; default stays off pending a 4096 A/B). Round-127 4096/8k A/B and 16k/32k e2e were **blocked**: Qwen4 GPU init failed `vkAllocateMemory` even at ctx 512 while desktop/game apps held VRAM (no valid full-GPU run); rerun when the GPU is free.'),
    ('`cargo test --release --workspace` (round 126: engine **61 passed + 19 ignored**, gguf 10, model 3, serve 30, tokenizer 7; 111 passed total).',
     '`cargo test --release --workspace` (round 127: engine **61 passed + 19 ignored**, gguf 10, model 3, serve **37**, tokenizer 7; 118 passed total).'),
    ('[124](../../tools/ref/round124_handoff.md), [125](../../tools/ref/round125_handoff.md), [126](../../tools/ref/round126_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[124](../../tools/ref/round124_handoff.md), [125](../../tools/ref/round125_handoff.md), [126](../../tools/ref/round126_handoff.md), [127](../../tools/ref/round127_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  `<tool_call>` parsing, tool-result round-trip; 400 stream+tools/json_object+\n  tools); remaining: `json_schema`, streaming tool-call deltas, `tool_choice`\n  enforcement, token-id history; keep single-flight contract documented.',
     '  `<tool_call>` parsing, tool-result round-trip; buffered `stream:true`+tools\n  SSE `delta.tool_calls`, round 127; 400 json_object+tools); `logit_bias`\n  added round 127; remaining: `json_schema`, incremental tool-call deltas,\n  `tool_choice` enforcement, token-id history; keep single-flight contract\n  documented.'),
])

print('round 127 docs part 1 updated')
