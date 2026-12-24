# Round 123 handoff — constrained JSON-object decoding (`response_format: json_object`)

Follow-up to round 122 (`c07987d`): serving/API feature, no engine math change.

## Request surface

- **Chat** (`POST /v1/chat/completions`): `response_format: {"type":"json_object"}`
  enables constrained decoding; `{"type":"text"}` or absent = normal.
- **Completions** (`POST /v1/completions`): also accepts `response_format` (same
  grammar; prompt usually asks for JSON).
- **400 errors:**
  - `response_format.type` `json_schema` or any value other than `text`/`json_object`.
  - `logprobs` + `json_object`.
  - `stop` or `stop_token_ids` + `json_object`.
- **Not supported:** `json_schema`/schema validation, arbitrary grammar, tools;
  SPM tokenizers (`is_spm()` true → generation error); speculative decoding
  (`--spec off` required; if `--spec auto|prompt|...` resolves active, generate
  errors). `stream: true` **is supported** with `json_object`.
- `max_tokens` reached before the root object closes → truncated JSON with
  `finish_reason: "length"`; the mode is syntax-only and no guarantee of
  validity on truncation.

## Grammar (`crates/inferdna2-serve/src/json_grammar.rs`)

- Byte-level FSM over raw token bytes; accepts only prefixes of JSON **objects**
  (root must be `{ ... }`; arrays/numbers/strings/true/false/null only nested).
  Handles whitespace, nested `{}`/`[]`, commas/colons, string escapes
  (`\" \\ \/ \b \f \n \r \t \uXXXX`), number grammar
  `-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?`, literals, and `Done` after root `}`
  (only trailing whitespace/EOS remain).
- `JsonConstraint`: current `JsonState` (`stack`, `mode`, `esc`), per-state cache
  `HashMap<JsonState, Vec<u32>>` of allowed token ids, `push_token` validates
  emitted token. `compute_allowed` scans token raw bytes, skips specials, and
  appends EOS/EOT only when `state.is_complete()`.
- New `Tokenizer::token_bytes(id)` (inverse byte-decoder for normal BPE tokens;
  literal bytes for control/user-defined) and `Tokenizer::is_spm()`.

## Session/server integration

- `session.rs`: `GenParams.json_object: bool` (default false); Session field
  `json_token_bytes: Option<Arc<Vec<Vec<u8>>>>` built once on first JSON
  request; generate validation (json+spec/logprobs/stop rejected); baseline
  loop builds a masked logits vector (`-inf` for disallowed, original for
  allowed), samples from it, and calls `push_token` only for emitted tokens
  (stop tokens not in `tokens` are not fed). EOS/EOT only appear in the allowed
  set when complete, so the model cannot end mid-object.
- `server.rs`: `parse_response_format`, `build_params(..., json_object)`, chat +
  completions checks returning 400 for json+logprobs / json+stop.
- Streaming: SSE deltas are produced by `stream_visible`/`stream_delta` from the
  emitted text; live test concatenated deltas parsed as valid JSON.

## Live tests (Qwen3-0.6B Q4_K_M, ctx 1024, port 18123; `tools/ref/scan_work/serve123.py`)

- person prompt (`response_format json_object`, temp 0, max_tokens 96):
  `{"name": "Alice", "age": 25, "city": "New York"}` (0.22–0.24 s, stop)
- capital prompt, temp 0.7: `{\n  "capital": "Paris"\n}` (0.13–0.15 s, stop)
- nested: `{"tags": ["apple","banana","orange"], "id": "123"}` (0.33–0.35 s)
- types: `{"count": 1, "ratio": 0.5, "ok": true, "nothing": null}` (0.32 s)
- unicode: `{"city": "Tokyo", "country": "Japan", "greeting": "こんにちは"}`
  (0.25 s; JSON parse + UTF-8 fine)
- streaming `answer/confidence`: SSE deltas concatenated =
  `{\n  "answer": "4",\n  "confidence": 0.95\n}` (valid; finish stop)
- errors: `json_schema` 400, `yaml` 400, json+logprobs 400, json+stop 400
- plain chat `Hi!` 200 unchanged; completions with json_object returned valid
  JSON (trailing whitespace/newlines are valid JSON; it filled max_tokens with
  whitespace in that prompt, so check `finish_reason` there).

**Qwen4 note:** the Qwen4 GPU live run at test time failed `vkAllocateMemory`
(11 KB/64 MB/132 KB allocations; host fallback CPU ~0.7 tok/s) — apparently
transient GPU memory pressure, not a code failure. The first CPU-fallback
request returned valid `{"capital": "Paris", "country": "France"}` (72 s);
248k-vocab behavior is therefore covered by the tokenizer-level FSM/unit tests
and Qwen3 live rather than a healthy Qwen4 GPU run. Re-test Qwen4 when VRAM is
free (same `serve123b.py`).

## Tests

- New unit tests in `json_grammar.rs`: valid objects (escapes, numbers,
  whitespace, unicode), rejects/incomplete (root array/number, leading zero,
  trailing comma, bad escapes, `\u` short, raw control in string, trailing
  garbage), prefix extendability (including `is_complete` only after `}` and
  trailing whitespace), string escape state machine.
- `cargo test --release --workspace`: engine 60 passed + 13 ignored, gguf 10,
  model 3, **serve 15**, tokenizer 4 — green.
- Release binary rebuilt and live-tested above.

## Files changed

- `crates/inferdna2-serve/src/json_grammar.rs` (new)
- `crates/inferdna2-serve/src/lib.rs`, `session.rs`, `server.rs`
- `crates/inferdna2-tokenizer/src/lib.rs` (`token_bytes`, `is_spm`)
- `crates/inferdna2-cli/src/main.rs` — no change needed (`..Default::default()`
  already fills `json_object`)
- docs: `docs/OPERATIONS.md`, `README.md`, `docs/ARCHITECTURE.md`,
  `docs/STATUS.md`, `docs/MODELS/qwen4.md`, `docs/IMPLEMENTATION_PLAN.md`,
  `docs/PRIOR_ART.md`, `docs/HISTORY/ROUNDS.md`, `tools/ref/README.md`,
  `tools/ref/round123_handoff.md`
- scripts/scratch: `tools/ref/r123_docs*.py`, `tools/ref/scan_work/serve123*.py`
  (ignored logs)

## Limits / next

- Syntax-only; no `json_schema`, no tool-call grammar, no prompt+JSON combined
  constraints. `json_schema`/tools pass-through remains the next OpenAI API gap.
- Qwen4 GPU live JSON validation should be repeated when VRAM is available.
- `token_bytes` for SPM returns nothing useful by design (JSON mode rejects SPM).
- No test for `json_object` with a healthy Qwen4 GPU; no fuzz/property test of
  the FSM against `serde_json` prefix sets yet (candidate follow-up).
