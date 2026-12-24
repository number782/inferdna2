def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:100]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('- `POST /v1/chat/completions` — `messages` (OpenAI roles; Muse `image_url`\n  content parts when `--mmproj`), `max_tokens`, sampling fields, `stop`,\n  `stop_token_ids`, `stream`, `enable_thinking` / `chat_template_kwargs`.\n- `POST /v1/completions` — `prompt`, same sampling/stop/stream fields.',
     '- `POST /v1/chat/completions` — `messages` (OpenAI roles; Muse `image_url`\n  content parts when `--mmproj`), `max_tokens`, sampling fields, `stop`,\n  `stop_token_ids`, `stream`, `enable_thinking` / `chat_template_kwargs`,\n  `response_format` (`{"type":"json_object"}` or `{"type":"text"}`; see below).\n- `POST /v1/completions` — `prompt`, same sampling/stop/stream fields; also\n  accepts `response_format`.\n- **Constrained JSON object (round 123):** `response_format: {"type":\n  "json_object"}` (or `{"type":"text"}` = normal) makes the server decode by a\n  byte-level JSON grammar (`json_grammar.rs`): each step only vocabulary tokens\n  whose raw bytes keep the output a valid prefix of some JSON **object** are\n  allowed; all other logits are masked to `-∞` before sampling. The root must\n  be an object (`{}`), nested objects/arrays/strings/numbers/booleans/null and\n  escapes are supported; EOS/EOT are allowed only after the root object closes\n  (trailing whitespace is fine). Streaming works (SSE deltas assemble the JSON\n  text). Works on chat and completions; BPE tokenizers only (SPM rejected),\n  `--spec off` required. Rejected with **400**: `json_schema`/unknown\n  `response_format.type`; `logprobs` + `json_object`; `stop`/`stop_token_ids` +\n  `json_object`. It validates JSON **syntax only** (no schema/keys), and hitting\n  `max_tokens` before the root closes yields truncated (invalid) JSON with\n  `finish_reason: "length"`. Allowed-token sets are cached per distinct parser\n  state; raw token bytes are cached per process after the first JSON request.\n  Live Qwen3-0.6B Q4 (0.13–0.35 s/request): `{"name": "Alice", "age": 25,\n  "city": "New York"}`; `{\\n  "capital": "Paris"\\n}`; nested array + numbers\n  (`count/ratio/ok/nothing`); Japanese `"greeting": "こんにちは"`; streaming\n  `{"answer": "4", "confidence": 0.95}`; 400s for json_schema/yaml/\n  json+logprobs/json+stop; plain chat unchanged. Qwen4 GPU live run at test\n  time hit `vkAllocateMemory` failures (host fallback 0.7 tok/s); its first\n  CPU-fallback request still returned valid `{"capital": "Paris", "country":\n  "France"}` (72 s), so 248k-vocab behaviour is covered by unit tests + Qwen3\n  live rather than a healthy Qwen4 GPU run.'),
    ('- **Not implemented:** tools/function-calling API (`tools`/`tool_calls`),\n  `response_format`/JSON mode, streaming logprobs, multi-user auth/rate limiting.',
     '- **Not implemented:** tools/function-calling API (`tools`/`tool_calls`),\n  `response_format: json_schema` / arbitrary grammar / tool-call grammar,\n  streaming logprobs, multi-user auth/rate limiting. `json_object` object mode\n  is supported since round 123 (see above).'),
])

# ------------------------------------------------------------------ README.md
rw('README.md', [
    ('non-streaming `logprobs`/`top_logprobs` (chat; `logprobs: N` for completions),\nsampling (`temperature`, `top_p`,',
     'non-streaming `logprobs`/`top_logprobs` (chat; `logprobs: N` for completions),\n`response_format: {"type":"json_object"}` constrained JSON-object decoding\n(grammar-masked sampling; streaming supported; no `json_schema`), sampling (`temperature`, `top_p`,'),
    ('`cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), non-streaming\n`logprobs`/`top_logprobs`, and Muse vision `image_url` (data/file/local; no HTTP\nfetch). It is a **single-flight worker** (one request at a time) with no auth,\nno tool-calling/JSON-mode API and no batching; one model per process.',
     '`cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), constrained\nJSON-object mode (`response_format`; byte grammar + token mask, no schema),\nand Muse vision `image_url` (data/file/local; no HTTP fetch). It is a\n**single-flight worker** (one request at a time) with no auth, no\ntool-calling/`json_schema` API and no batching; one model per process.'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–122 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–123 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ ARCHITECTURE.md
rw('docs/ARCHITECTURE.md', [
    ('  with prompt/completion token counts; non-streaming `logprobs`/`top_logprobs`\n  (raw-logit log-softmax; streaming logprobs unsupported); `usage`\n  with prompt/completion token counts; SSE `data:` chunks + `data: [DONE]`; sampling',
     '  with prompt/completion token counts; non-streaming `logprobs`/`top_logprobs`\n  (raw-logit log-softmax; streaming logprobs unsupported); constrained JSON\n  object mode (`response_format: json_object`; `json_grammar.rs` byte FSM +\n  per-state allowed-token cache masks logits before sampling; EOS/EOT only after\n  the root object closes; streaming supported; no `json_schema`/tools); SSE\n  `data:` chunks + `data: [DONE]`; sampling'),
    ('  (a dropped client\'s worker still finishes its token loop), `n=1`, no grammar.',
     '  (a dropped client\'s worker still finishes its token loop), `n=1`, no tools or\n  `json_schema`/arbitrary grammar (only `json_object`/`text`).'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, non-streaming `logprobs`/`top_logprobs` (round 121), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no tools/JSON-mode, one model per process |',
     '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, non-streaming `logprobs`/`top_logprobs` (round 121), `response_format: json_object` constrained decoding (round 123), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no tools/`json_schema`, one model per process |'),
    ('   **done round 120**, non-streaming `logprobs` **done round 121**; next:\n   token-id history for better multi-turn `cached_tokens`, trim GDN snapshot\n   cost, optional OpenAI tools/JSON mode.',
     '   **done round 120**, non-streaming `logprobs` **done round 121**, JSON-object\n   constrained decoding **done round 123**; next: token-id history for better\n   multi-turn `cached_tokens`, trim GDN snapshot cost, optional OpenAI tools /`json_schema` mode.'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  P2+P7/PRIOR_ART §6/ROUNDS/handoff.

Full round index:'''
new = '''  P2+P7/PRIOR_ART §6/ROUNDS/handoff.
- **123:** **constrained JSON-object decoding** (`response_format: {"type":
  "json_object"}`; new `crates/inferdna2-serve/src/json_grammar.rs`): byte FSM
  over object/array/strings/escapes/numbers/literals with prefix check; per-state
  allowed-token cache (raw bytes via new `Tokenizer::token_bytes`; cached per
  Session); baseline loop masks non-allowed logits to `-∞`; EOS/EOT only after
  root object closes; `json_schema`/unknown types 400; json+logprobs 400;
  json+stop 400; stream supported; SPM/spec rejected; syntax-only, truncation
  can invalidate (`length`). Live Qwen3-0.6B Q4: person `{"name":"Alice",...}`,
  capital `{"capital":"Paris"}`, nested array, types (`count/ratio/ok/nothing`),
  Japanese greeting `こんにちは`, streaming `{"answer":"4","confidence":0.95}`,
  errors 400, plain unchanged; Qwen4 GPU run blocked by `vkAllocateMemory`
  (CPU fallback); CPU-fallback first request valid `{"capital":"Paris",
  "country":"France"}` (72 s). Tests: 4 new JSON grammar unit tests; serve
  **11 → 15**; engine 60+13 ignored, gguf 10, model 3, tokenizer 4. Docs:
  OPERATIONS/README/ARCHITECTURE/qwen4/STATUS/PLAN/PRIOR_ART/ROUNDS/handoff.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–122)', '## Recent milestones (rounds 108–123)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round122_handoff.md`; details for
114–122: `tools/ref/round114_handoff.md` … `round122_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round123_handoff.md`; details for
114–123: `tools/ref/round114_handoff.md` … `round123_handoff.md`; research:''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('`cargo test --release --workspace` (round 122: engine 60 passed + 13 ignored, gguf 10, model 3, serve 11, tokenizer 4).',
     '`cargo test --release --workspace` (round 123: engine 60 passed + 13 ignored, gguf 10, model 3, serve 15, tokenizer 4).'),
    ('server `logprobs`/`top_logprobs` supported since round 121 (non-streaming only, raw-logit log-softmax, not with speculative decoding); no image/vision',
     'server `logprobs`/`top_logprobs` supported since round 121 (non-streaming only, raw-logit log-softmax, not with speculative decoding); `response_format: json_object` constrained decoding since round 123 (BPE byte grammar, streaming, syntax-only; not with logprobs/stop/spec; Qwen4 GPU live run at round 123 hit `vkAllocateMemory` and fell back to CPU — first CPU-fallback JSON request was valid); no tools/`json_schema`; no image/vision'),
    ('[121](../../tools/ref/round121_handoff.md), [122](../../tools/ref/round122_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[121](../../tools/ref/round121_handoff.md), [122](../../tools/ref/round122_handoff.md), [123](../../tools/ref/round123_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('recent rounds (108–122) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108122).',
     'recent rounds (108–123) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108123).'),
    ('- **Optional OpenAI API surface:** **non-streaming `logprobs`/`top_logprobs`\n  done round 121** (chat + completions, raw-logit log-softmax, rejects\n  stream/spec combinations); remaining: tools/function-calling messages\n  pass-through, JSON mode / constrained decoding; keep single-flight contract\n  documented.',
     '- **Optional OpenAI API surface:** **non-streaming `logprobs`/`top_logprobs`\n  done round 121** (chat + completions, raw-logit log-softmax, rejects\n  stream/spec combinations); **`response_format: json_object` constrained\n  decoding done round 123** (byte FSM + per-state allowed-token mask; streaming;\n  syntax-only; rejects `json_schema`, logprobs/stop combos, spec); remaining:\n  tools/function-calling messages pass-through, `json_schema`/tool-call\n  grammar, token-id history; keep single-flight contract documented.'),
])

# ------------------------------------------------------------------ PRIOR_ART §6 closing status
rw('docs/PRIOR_ART.md', [
    ('   outputs identical. *Next:* batched Qwen4 prefill B=8..32 on\n   the existing 16-token GEMMs (only BF16 GEMM is missing) + grouped\n   token-expert loads (2058-token estimate ~12–20 s); row-oriented 8-head QSA\n   geometry (16 cells × 16 residues, ~8 KiB LDS) for the remaining attention\n   + verify rows; tiled/radix `qsa_select` for ≥4k.',
     '   outputs identical. *Also round 123:* `response_format: json_object`\n   constrained decoding (own byte FSM + per-state allowed-token mask; root\n   object only; streaming; syntax-only; no schema/tools; Qwen3-0.6B live).\n   *Next:* batched Qwen4 prefill B=8..32 on\n   the existing 16-token GEMMs (only BF16 GEMM is missing) + grouped\n   token-expert loads (2058-token estimate ~12–20 s); row-oriented 8-head QSA\n   geometry (16 cells × 16 residues, ~8 KiB LDS) for the remaining attention\n   + verify rows; tiled/radix `qsa_select` for ≥4k; tools/JSON-schema.'),
])

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–122 | `round113_handoff.md` … `round122_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention |',
     '| 113–123 | `round113_handoff.md` … `round123_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 123' not in s:
    s = s.rstrip() + '''

## Round 123 — constrained JSON-object decoding (`response_format: json_object`)

- **New module `crates/inferdna2-serve/src/json_grammar.rs`:** byte-level FSM
  for JSON **objects** (root `{}` only; nested objects/arrays, strings with
  `\\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX`, number grammar `-?(0|[1-9]\\d*)(\\.\\d+)?([eE][+-]?\\d+)?`,
  `true`/`false`/`null`, whitespace); every token must keep the text a valid
  prefix; `is_complete()` only after root `}`. `JsonConstraint` caches allowed
  token ids per distinct state, scans raw token bytes, skips specials, adds
  EOS/EOT only when complete. `Tokenizer::token_bytes(id)` added (inverse byte
  encoder; literal bytes for control/user-defined; BPE only, `is_spm()` rejects).
- **Session:** `GenParams.json_object`; `json_token_bytes` cached per Session;
  baseline loop masks non-allowed logits to `-inf` before `sampler.sample`,
  restricts EOS/EOT to complete root, validates emitted token via `push_token`;
  rejects spec + json, json + logprobs, json + stop strings/token ids /
  `stop_on_eos=false`; works with streaming (SSE deltas assemble valid JSON).
- **Server:** `parse_response_format` (absent/`text` = off; `json_object`; any
  other/`json_schema` → 400); `build_params` carries flag; chat + completions
  validate json+logprobs / json+stop → 400.
- **Live Qwen3-0.6B Q4** (0.13–0.35 s/request): person keys; capital; nested
  tags array; `count/ratio/ok/nothing` types; Japanese `こんにちは`; streaming
  `{"answer": "4", "confidence": 0.95}`; json_schema/yaml/json+logprobs/
  json+stop all 400; plain chat unchanged; completions JSON valid. Qwen4 GPU
  live run at test time hit `vkAllocateMemory` failures (host fallback
  0.7 tok/s); first CPU-fallback request still produced valid
  `{"capital": "Paris", "country": "France"}` (72 s) — 248k vocab covered by
  unit tests + Qwen3 live, not a healthy Qwen4 GPU run.
- **Tests:** 4 grammar unit tests (`accepts_valid_json_objects`,
  `rejects_invalid_and_incomplete`, `prefixes_are_extendable`,
  `string_escape_state_machine`); serve **11 → 15**; overall engine 60+13
  ignored, gguf 10, model 3, tokenizer 4.
- **Docs:** OPERATIONS (request/response semantics, rejects, limits, live
  evidence, not-implemented list), README, ARCHITECTURE, qwen4, STATUS
  milestone/row/next steps, PLAN P3, PRIOR_ART §6, tools/ref README, handoff
  `round123_handoff.md`; links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–122',
                  '# Round index — rounds 1–112 + follow-ups 113–123', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 123 docs updated')
