def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ README
rw('README.md', [
    ('`response_format: {"type":"json_object"}` constrained JSON-object decoding\n(byte grammar + token mask; streaming supported; syntax-only, no `json_schema`),',
     '`response_format: {"type":"json_object"}` constrained JSON-object decoding and\n`response_format: {"type":"json_schema"}` schema-constrained decoding for a\ndocumented subset (round 129; byte/NFA grammar + token mask; streaming;\norder-preserving properties; syntax/schema-constrained, no general JSON Schema),\n'),
    ('`tool_choice` pass-through with `<tool_call>` parsing into `message.tool_calls`\n+ tool-result round-trips (non-streaming; round-127 streaming tools buffered\ninto SSE `delta.tool_calls` chunks), and Muse vision',
     '`tool_choice` pass-through with `<tool_call>` parsing into `message.tool_calls`\n+ tool-result round-trips (non-streaming; round-127 streaming tools buffered\ninto SSE `delta.tool_calls` chunks; round-129 prose around `<tool_call>` kept as\n`content`), and Muse vision'),
    ('`json_schema`/incremental tool-call deltas (streaming tools are buffered) and no batching; one model per process.',
     'general JSON Schema beyond the documented subset/incremental tool-call deltas\n(streaming tools are buffered) and no batching; one model per process.'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–128 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–129 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ OPERATIONS
rw('docs/OPERATIONS.md', [
    ('`response_format` (`{"type":"json_object"}` or `{"type":"text"}`; see below), `tools`/`tool_choice` and `logit_bias` (below).',
     '`response_format` (`{"type":"json_object"}`, `{"type":"json_schema",...}` or `{"type":"text"}`; see below), `tools`/`tool_choice` and `logit_bias` (below).'),
    ('  `--spec off` required. Rejected with **400**: `json_schema`/unknown\n  `response_format.type`; `logprobs` + `json_object`; `stop`/`stop_token_ids` +\n  `json_object`.',
     '  `--spec off` required. Rejected with **400**: unknown `response_format.type`;\n  `logprobs` + `json_object`; `stop`/`stop_token_ids` + `json_object`\n  (`json_schema` is supported for a subset; see round-129 bullet below).'),
    ('- **Logit bias (round 127):** chat and completions accept `logit_bias`: a JSON',
     '''- **Schema-constrained JSON (round 129):** `response_format: {"type":
  "json_schema","json_schema":{"name":str?,"schema":{...},"strict":bool?}}`
  decodes only bytes allowed by a schema-compiled NFA over JSON (same token
  mask loop as `json_object`; streaming chat+completions). Supported subset:
  root/nested `object` or `array`/`string`/`number`/`integer`/`boolean`/`null`;
  object `properties` (ALWAYS emitted in schema declaration order),
  `required`, boolean `additionalProperties` (extras never emitted); array
  single `items`, `minItems`/`maxItems` (unbounded if absent); `enum` of
  scalar string/number/bool/null values (canonical JSON; escape-equivalent keys
  or enum values rejected); `title`/`description` ignored. `required` absent =>
  all declared props are mandatory (documented deviation); optional props under
  `required` may be skipped in order. Rejected **400** (clear
  `response_format.json_schema.schema:` message): `oneOf`/`anyOf`/`allOf`/
  `not`/`$ref`/`$defs`/`format`/`pattern`/numeric/length/`uniqueItems`/`const`/
  `nullable`/tuple items/schema-valued `additionalProperties`/unknown keywords;
  missing `type`; array without `items`; enum+object/array; nesting >32;
  missing/null/invalid wrapper. Also 400: `tools`+json_schema,
  `logprobs`+json_schema, `stop`/`stop_token_ids`+json_schema; greedy
  `--spec`+schema => 500 `--spec off` error (same convention as `json_object`;
  non-greedy `--spec prompt` works). No trailing whitespace after the completed
  root in schema mode (EOS/EOT only; avoids completions looping), leading
  whitespace between tokens allowed. Live Qwen3-0.6B Q4: basic
  `{\\n  "capital": "Paris",\\n  "country": "France",\\n  "population": 67000000\\n}`;
  order `country,capital,population`; nested array/enum/optional object; enum
  `{"sentiment":"positive","confidence":1}`; optional skip; completions and
  streaming finish `stop`; 20 bad-schema/wrapper 400s; regressions
  `json_object`/text unchanged. Limits: fixed declaration order, canonical
  keys/enums, no `format`/`pattern`/numeric/length etc.; same value-layer gaps
  as `json_object` (raw UTF-8/surrogates/f64 overflow not validated).
- **Logit bias (round 127):** chat and completions accept `logit_bias`: a JSON'''),
    ('  (Qwen4/Qwen3.5 template) into `choices[0].message = {"role":"assistant",\n  "content":null,"tool_calls":[{"id":"call_<hex>","type":"function",\n  "function":{"name":…,"arguments":"<json string>"}}]}` with\n  `finish_reason:"tool_calls"`; text outside/malformed markup falls back to\n  plain content.',
     '''  (Qwen4/Qwen3.5 template) into `choices[0].message = {"role":"assistant",
  "content":prose_or_null,"tool_calls":[{"id":"call_<hex>","type":"function",
  "function":{"name":…,"arguments":"<json string>"}}]}` with
  `finish_reason:"tool_calls"`. **Round 129 prose:** non-whitespace text
  outside `<tool_call>` blocks is preserved as `content` (trimmed pieces joined
  with `\n`; pure markup => `content:null`; never raw markup in content);
  malformed block/no parsable block falls back to plain content. Qwen4 emits
  leading prose (`"I'll check the weather in Paris for you right away."`) before
  its XML call; live Qwen4 now returns `tool_calls` `get_weather`/`{"city":"Paris"}` + that prose; tool-result follow-up -> `"The weather in Paris is
  currently 15°C with cloudy conditions."` (192/53 prompt cached); buffered
  stream = role + prose content delta + `delta.tool_calls` + finish; no-tools
  chat `"The capital of France is **Paris**."`.'''),
    ('  and then emitted as SSE: role chunk (`delta:{"role":"assistant",\n  "content":null}`), one `delta.tool_calls` chunk per call (`index`, `id`,',
     '  and then emitted as SSE: role chunk (`delta:{"role":"assistant",\n  "content":null}`), optional one content delta with prose (round 129), one\n  `delta.tool_calls` chunk per call (`index`, `id`,'),
    ('  **Limits:** streaming tool calls are **buffered** (no incremental tool-call\n  deltas; first chunk arrives only after full generation; plain tools+stream is\n  one content delta); `required`/named tool_choice not\n  enforced; emitted names not validated; no `json_schema`; a template failure\n  with tools errors (500) instead of falling back.',
     '  **Limits:** streaming tool calls are **buffered** (no incremental tool-call\n  deltas; first chunk arrives only after full generation; plain tools+stream is\n  one content delta); `required`/named tool_choice not enforced; emitted names\n  not validated; `json_schema`+tools 400; a template failure with tools errors\n  (500) instead of falling back.'),
    ('- **Not implemented:** `response_format: json_schema` / arbitrary grammar /\n  tool-call grammar, incremental tool-call deltas, `tool_choice` enforcement,\n  streaming logprobs, multi-user auth/rate limiting. `json_object` object mode\n  (round 123), `tools`/`tool_calls` non-stream + buffered stream (rounds\n  126/127) and `logit_bias` (round 127) are supported (see above).',
     '- **Not implemented:** general JSON Schema beyond the documented subset\n  (arbitrary property order, regex/numeric/length constraints, `$ref`, unions),\n  arbitrary grammar / tool-call grammar, incremental tool-call deltas,\n  `tool_choice` enforcement, streaming logprobs, multi-user auth/rate limiting.\n  `json_object` (round 123), `json_schema` subset (round 129), `tools`/\n  `tool_calls` non-stream + buffered stream (rounds 126/127) and `logit_bias`\n  (round 127) are supported (see above).'),
])

# ------------------------------------------------------------------ ARCHITECTURE
rw('docs/ARCHITECTURE.md', [
    ('  the root object closes; streaming supported); OpenAI `tools`/`tool_choice`',
     '  the root object closes; streaming supported); round-129 schema mode compiles\n  `json_schema` subset to an order-preserving byte NFA (required/optional\n  props, types, enums, arrays) sharing the same allowed-token mask cache; OpenAI `tools`/`tool_choice`'),
    ('  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; `stream:true`+tools buffers generation then emits SSE\n  `delta.tool_calls` chunks, round 127); SSE',
     '  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; `stream:true`+tools buffers generation then emits SSE\n  `delta.tool_calls` chunks, round 127; round-129 prose outside blocks kept as\n  `content`, emitted as a content delta before tool deltas); SSE'),
    ('  `json_schema`/\n  arbitrary grammar (only `json_object`/`text`), no incremental tool-call deltas\n  (streaming tools are buffered). Sampling also accepts `logit_bias` (added to',
     '  arbitrary JSON Schema beyond the documented subset (only `json_object`/\n  `text` or schema subset), no incremental tool-call deltas (streaming tools\n  are buffered). Sampling also accepts `logit_bias` (added to'),
])

# ------------------------------------------------------------------ qwen3
rw('docs/MODELS/qwen3.md', [
    ('`response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only), `tools`/`tool_choice`',
     '`response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding) and `{"type":"json_schema"}` subset (round 129, schema-compiled NFA; declaration-order props/types/enums/arrays), `tools`/`tool_choice`'),
    ('`tools`/`tool_choice` (round 126: pass-through to the GGUF template, `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips; round-127 `stream:true`+tools buffers then emits SSE `delta.tool_calls` chunks),',
     '`tools`/`tool_choice` (round 126: pass-through to the GGUF template, `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips; round-127 `stream:true`+tools buffers then emits SSE `delta.tool_calls` chunks; round-129 prose outside blocks kept as `content`),'),
    ('no `json_schema`/incremental tool-call deltas/streaming-logprobs/auth.',
     'no general JSON Schema beyond the documented subset/incremental tool-call deltas/streaming-logprobs/auth.'),
    ('no `json_schema`/incremental tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object` constrained decoding, `logit_bias`, and `tools`',
     'no general JSON Schema beyond the documented subset/incremental tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object`, `json_schema` subset, `logit_bias`, and `tools`'),
])

# ------------------------------------------------------------------ qwen4
rw('docs/MODELS/qwen4.md', [
    ('- **No prompt batching**: prefill is still token-by-token;',
     '- **Batched prefill (round 129 primitive only; e2e not wired):** `qwen4_gpu.rs` now has `batch_gemm` + shape-aware `batch_project` (`BatchGemm` for Q4_K/IQ/mHC-up/shared; Q5_K forced n32; `PackedGemv` for mHC-down `[8192→260]`/BF16/F32) with 16-row host-visible scratch (1.31 MiB). Validated vs per-row GEMV on real weights: max_abs ≤1.31e-5, max_rel ≤3.75e-6 (ignored `batch_gemm_bench`; engine ignored 19→20). Fair m=16 dense cases: 16 packed GEMVs 9.40 ms → hybrid **6.92 ms (1.36×; pure batch GEMM 10.15 ms 0.93×)**; qkv 2.19×, wq 2.10×, wo 1.50× (n32), mHC-up 1.50×, ssm_out 1.0×; mHC-down stays packed GEMV. **No `INF_QWEN4_BATCH` path yet** — layer-major wiring blocked by per-token `record_moe_gpu` fixed buffers/host syncs (~480/chunk), per-row QSA prep/select/attend (~160 syncs/chunk) and unbatched mHC/PLE; dense-only saving ~2.3 ms/token (~9 %) would be eaten by those syncs. Next: grouped MoE + batched mHC/QSA (or async per-row MoE with per-row buffers) before wiring. Report: [qwen4_batch_prefill_r129.md](../../tools/ref/qwen4_batch_prefill_r129.md).\n- **No prompt batching (token path)**: prefill is still token-by-token;'),
    ('`cargo test --release --workspace` (round 128: engine **61 passed + 19 ignored**, gguf 10, model 3, serve **37**, tokenizer 7; 118 passed total).',
     '`cargo test --release --workspace` (round 129: engine **61 passed + 20 ignored**, gguf 10, model 3, serve **54**, tokenizer 7; **135 passed total**).'),
    ('[127](../../tools/ref/round127_handoff.md), [128](../../tools/ref/round128_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[127](../../tools/ref/round127_handoff.md), [128](../../tools/ref/round128_handoff.md), [129](../../tools/ref/round129_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

print('round 129 docs part 1 updated')
