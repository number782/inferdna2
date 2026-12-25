# Round 132 — Streaming `logprobs` for chat + completions (serve-logprobs, task-23)

Status: implemented + unit/synthetic tests green + live Qwen3-0.6B validated (chat + completions).
Owned files (only these edited): `crates/inferdna2-serve/src/session.rs`, `crates/inferdna2-serve/src/server.rs` (plus tests inside them).
Live script: `tools/ref/scan_work/r132_streamlogprobs_live.py`. Report: this file.

## Outcome

`stream: true` + `logprobs` now streams the same per-token log probabilities as the
non-streaming response for the baseline (non-spec) generation path, for both endpoints:

- `POST /v1/chat/completions`: each content SSE chunk carries
  `choices[0].logprobs = {"content":[{token, logprob, bytes:null, top_logprobs:[{token,logprob,bytes:null}]}]}`,
  matching non-stream `chat_logprobs` entry-for-entry (same `token` text, same logprobs).
  `top_logprobs: N` (0..20) is honored; role chunk has `logprobs: null`; finish chunk has
  `logprobs: null`; finish chunk `usage` is unchanged.
- `POST /v1/completions`: each content SSE chunk carries
  `choices[0].logprobs = {"tokens":[...], "token_logprobs":[...], "top_logprobs":[{token:logprob,...}]}`
  (the non-stream `completion_logprobs` shape); `logprobs: N` is honored (0/absent = off,
  >20 clamps to 20); finish chunk has `logprobs: null` and `usage`.
- One logprob entry per **generated token**, even when visible text deltas merge (held-back
  U+FFFD multi-byte characters) or are empty (stop-string trim): entries are buffered and
  emitted with the next content chunk; leftover entries are emitted in a final empty-delta
  content chunk ("chat") / empty-text content chunk ("completions") before the finish chunk.
- Non-stream `logprobs` results are unchanged: `chat_logprobs` / `completion_logprobs` now
  delegate to the exact same value builders the streamed chunks use.
- Streams **without** `logprobs` keep their previous chunk shape: chat chunks have no
  `logprobs` key at all; completions chunks keep `"logprobs": null`.
- Still rejected (all 400, same code paths as before except the tools+stream case):
  tools + `stream:true` + logprobs; constrained JSON (`json_object`/`json_schema`) + logprobs
  (stream and non-stream); `n>1` + `stream:true`; speculative decoding + logprobs
  (existing `Session::generate` error, see matrix).

## Code changes

### `session.rs`

- New `Session::generate_with_logprobs(prompt, params, on_token: &mut dyn FnMut(u32, &str, Option<&TokenLogprob>))`
  containing the previous `generate` body.
- `Session::generate` keeps its public 2-arg callback signature (CLI callers untouched) and
  delegates to `generate_with_logprobs`, discarding the logprob argument.
- `emit_candidate` takes `logprob: Option<&TokenLogprob>` and passes it to `on_token` for the
  token just emitted (baseline loop only; speculative loops pass `None`).
- Baseline loop builds the `TokenLogprob` **before** emitting and hands a reference to the
  callback; it is pushed to `GenResult.logprobs` only if the token was actually emitted
  (same condition as before). Values are bit-identical to the old post-emit construction:
  `logprob = logits[tok] - logsumexp(raw logits)`, `top = top-N (id, logprob)`.
- No change to non-stream results; `GenResult.logprobs` is the same `Vec<TokenLogprob>`.
- `spec_active && params.logprobs` still returns the existing error before any generation:
  `"logprobs are not supported with speculative decoding; run with --spec off"`.

### `server.rs`

- `Event::Token` now carries `logprob: Option<TokenLogprob>`; the worker callback uses
  `generate_with_logprobs` and clones the entry when `params.logprobs` is on (`None` otherwise).
- New shared builders (used by both non-stream and stream paths):
  - `chat_logprob_entry(lp, decode)` / `chat_logprobs_with(&[TokenLogprob], decode)`;
    `chat_logprobs(r, tok)` = `chat_logprobs_with(&r.logprobs, |id| tok.decode(&[id]))`.
  - `completion_logprobs_with(&[TokenLogprob], decode)`; `completion_logprobs(r, tok)` wraps it.
  - `chat_stream_choice` / `completion_stream_choice` build `choices[0]` for content chunks,
    adding the logprobs object only when requested (so non-logprobs shapes are unchanged).
- New `StreamText` state: `prev` visible text + `pending: Vec<TokenLogprob>`.
  - `push(visible, logprob)`: applies `stream_visible` / `stream_delta`, buffers the entry,
    returns the new visible delta or `None` when text is held back / unchanged.
  - `take_entries()` drains the entries for the next content chunk; `has_pending()` gates
    the trailing empty-delta chunk at `Done`.
- Chat handler: removed `logprobs && stream_mode` 400; added `logprobs && stream_mode && tools_on`
  400. Streaming loop emits one chunk per non-empty visible delta with pending entries
  attached; at `Done`, flushes pending entries in `{"delta":{"content":""}, "logprobs":{...}}`
  before the finish chunk. Role chunk gets `logprobs: null` only when requested; finish chunk
  gets `logprobs: null` only when requested (plus `usage`).
- Completions handler: removed the `logprobs && stream_mode` 400. Streaming loop mirrors the
  chat loop with completions chunk shapes; finish chunk still `text:""`, `logprobs:null`,
  `usage`. Non-logprobs path is unchanged.
- Tools non-stream + logprobs and `n>1` non-stream + logprobs are untouched.

## Behavior / error matrix

| Request | Result |
|---|---|
| chat `stream:true`, `logprobs:true`, no tools | 200 SSE; content chunks carry `logprobs.content`; role+finish null; usage on finish |
| chat `stream:true`, `top_logprobs:N` only | 200; `logprobs` implied true; N alternatives per entry |
| chat `stream:true`, `logprobs:N` (number) | 200; existing `build_params` semantics = on with top N |
| chat `stream:true`, `logprobs:true`, `top_logprobs:0` | 200; every entry `top_logprobs: []` |
| chat `stream:true`, `logprobs:true`, `top_logprobs:25` | 200; clamped to 20 per entry (same as non-stream) |
| chat `stream:true`, `logprobs`, tools active | **400** `"logprobs is not supported with tools and stream=true (omit tools or use a non-streaming request)"` |
| chat non-stream, `logprobs`, tools active | 200 unchanged (logprobs over the generated markup; existing r126 behavior) |
| chat `logprobs`, `response_format` json_object/json_schema (stream or not) | **400** `"logprobs is not supported with response_format ..."` (unchanged) |
| chat `stream:true`, `n>1` (with or without logprobs) | **400** `"n>1 is not supported with stream=true ..."` (unchanged) |
| chat non-stream, `n>1`, `logprobs` | 200 unchanged (per-choice `logprobs`) |
| completions `stream:true`, `logprobs:N` | 200 SSE; per-chunk `{tokens, token_logprobs, top_logprobs}`; N honored, >20 clamps 20 |
| completions `stream:true`, `logprobs:0` or absent | 200 unchanged; every chunk `logprobs: null` |
| completions `stream:true`, `n>1` | **400** `"n>1 is not supported with stream=true ..."` (unchanged) |
| completions `logprobs`, constrained JSON (stream or not) | **400** `"logprobs is not supported with response_format ..."` (unchanged) |
| any endpoint, `logprobs`, speculative decoding active (`--spec`) | pre-existing `Session::generate` error `"logprobs are not supported with speculative decoding; run with --spec off"`; non-stream -> 500 JSON error, stream -> SSE error event + `[DONE]`. Unchanged; no wrong logprobs are emitted for spec. |

Rationale for tools+stream 400: `handle_chat_tool_stream` parses raw generated text into
content / `tool_calls` SSE deltas (tool markup is stripped), while logprobs are per raw
generated token. Mapping entries to parsed content/call chunks is a separate design; rejecting
the combination cleanly avoids silently wrong or markup-only logprobs.

## Tests

### New unit/synthetic tests (`server.rs` `mod tests`)

1. `stream_text_buffers_one_logprob_entry_per_token` — drives `StreamText` with synthetic
   cumulative visible texts covering: empty first delta; merged deltas; held-back trailing
   U+FFFD completed by the next token; final stop-trimmed token with no delta. Asserts deltas
   concatenate to the visible text and exactly one entry per generated token appears in order
   (chunk entry counts `[2, 1, 2, 1]`).
2. `chat_stream_logprobs_shape_and_nonstream_parity` — builds chat chunks through
   `StreamText` + `chat_stream_choice` with a fake decoder; asserts the entry shape
   (`token/logprob/bytes:null/top_logprobs`), `bytes:null` everywhere, top-N length/order,
   `top_logprobs:0` -> `[]`, greedy chosen == top-1 consistency, an extra empty-delta final
   chunk for the stop-trimmed token, assembled content, and that assembled
   `logprobs.content` equals `chat_logprobs_with(&entries, ...)` (the same builder non-stream
   uses). Also asserts non-logprobs chat chunks have no `logprobs` key.
3. `completion_stream_logprobs_shape_and_nonstream_parity` — same for completions: parallel
   `tokens` / `token_logprobs` / `top_logprobs` arrays per chunk, top maps (`{token:logprob}`),
   merged chunk carrying two tokens, assembled arrays concatenate to the non-stream object,
   non-logprobs completions chunks keep `"logprobs": null`.

Run: `cargo test --release -p inferdna2-serve` — the 3 new tests PASS. The first workspace
run (14:37) hit 5 `json_grammar::tests::*` failures from serve-schema's then-WIP task-24
work (`schema_const_scalars_and_enum_intersection`, `schema_numeric_bounds_exact`,
`schema_property_counts_min_max`, `schema_string_lengths_count_code_points`,
`schema_token_mask_new_constraints`); none touched streaming/logprobs. After serve-schema
finished, the rerun was fully green.

### `cargo test --release --workspace`

Final run `r132_logprobs_workspace_tests2.log` (exit 0):
- cli `src/main.rs` 0/0, `qwen35_ref` 0/0
- engine 62 passed / 0 failed / 25 ignored
- gguf 10 passed, kernels 0, model 3 passed
- serve **74 passed / 0 failed** (includes the 3 new streaming-logprobs tests)
- tokenizer 11 passed, vulkan 0; doc-tests 0 passed / 1 ignored

First (pre-serve-schema-fix) run preserved as `r132_logprobs_workspace_tests.log`:
serve 69 passed / 5 failed, all in `json_grammar::tests::*`.

### Release build

`cargo build --release -p inferdna2-cli` initially could not replace
`target/release/inferdna2.exe` while other agents' live servers were running it
(`Access is denied (os error 5)`). A fresh release binary with all serve changes was linked
with `cargo rustc --release -p inferdna2-cli --bin inferdna2 -- -o target\release\inferdna2_lp.exe`
(2026-12-25 14:32:22, log `r132_logprobs_rustc.log`) and used for the live runs. Once the
executable was free, the final `cargo build --release -p inferdna2-cli` succeeded at
15:11:02 (`r132_logprobs_final_build.log`, exit 0) and refreshed
`target/release/inferdna2.exe` (10,183,680 bytes).

## Live validation (Qwen3-0.6B-Q4_K_M, real server, `gpu_lock.py`)

Server: `inferdna2_lp.exe serve models\Qwen3-0.6B-Q4_K_M.gguf --host 127.0.0.1 --port <free> --max-tokens 256`.
Requests go non-stream first, then the identical payload with `stream:true`; streamed content
and per-token logprobs are assembled client-side and compared to the non-stream response
(tolerance 1e-3 on logprobs; token texts/order exact; content exact; usage prompt/completion/total
exact; finish reason exact). SSE parsing enforces `data: [DONE]` and no stray lines.

### Live run 2 — full matrix, ALL ASSERTIONS PASSED (15:10:28–15:10:32)

Clean run: `r132_logprobs_live.log` (full stdout), `r132_logprobs_serve.err`, server
`inferdna2_lp.exe`, server up in **1.05 s** (lock free). 22 requests across chat,
completions, 400s and plain streams. Every stream content/token/logprob matched its
non-stream counterpart; **max |dlogprob| = 0.00e+00** on every case (equal JSON numbers,
not just within the 1e-3 tolerance). Entry count == `usage.completion_tokens` on every
logprobs case.

Chat stream logprobs (8 cases; every entry's `top_logprobs` array length == `top_n`):

| case | content | gen | entries | content chunks | top_n | finish |
|---|---|---|---|---|---|---|
| greedy top3 | `'Paris.'` | 2 | 2 | 2 | 3 | stop |
| sample temp0.8 top2 | `'Hello! How can I assist you today?'` | 9 | 9 | 9 | 2 | stop |
| logprobs-only (top0) | `'Yes.'` | 2 | 2 | 2 | 0 (`[]` each) | stop |
| top_logprobs=20 | `'Hello! How'` | 3 | 3 | 3 | 20 | length |
| top_logprobs=25 → clamp 20 | `'Hello! How'` | 3 | 3 | 3 | 20 | length |
| stop-string `"\n"` | cat/dog line 1 only (trimmed at stop) | 24 | 24 | 24 | 2 | stop |
| UTF-8 emoji | `'🚀🌍✨'` | 3 | 3 | 3 | 2 | stop |
| `logprobs: 2` numeric | `'Hello! How'` | 3 | 3 | 3 | 2 | length |

Chunk counts: role + content chunks + finish (e.g. greedy = 1+2+1 = 4); the stop case's
24 entries include the trimmed stop token's buffered entry.

Chat plain stream (no logprobs): content `'Hello! How can I assist'`, 8 chunks, **no
`logprobs` key on any choice** (unchanged shape), content == non-stream.

Chat 400s (observed statuses/messages):

- tools + stream + logprobs → 400 `logprobs is not supported with tools and stream=true (omit tools or use a non-streaming request)`
- tools non-stream + logprobs → 200, 16 entries, marker preserved (unchanged)
- json_object + stream + logprobs → 400 `logprobs is not supported with response_format json_object`
- json_schema + stream + logprobs → 400 `logprobs is not supported with response_format json_schema`
- stream + n=2 + logprobs → 400 `n>1 is not supported with stream=true (use non-streaming requests)`

Completions stream logprobs (6 cases; per chunk `{tokens, token_logprobs, top_logprobs}`,
top maps keyed by decoded token text; assembled `tokens` exact, `token_logprobs`/maps
within 0 and **max |dlogprob| = 0.00e+00**):

| case | text | gen | entries | chunks | top_n | top map lens | finish |
|---|---|---|---|---|---|---|---|
| greedy logprobs=3 | `' Paris. The capital of France is also'` | 8 | 8 | 9 | 3 | 3 | length |
| sample temp0.8 logprobs=2 | `', there were 2000'` | 8 | 8 | 9 | 2 | 2 | length |
| greedy logprobs=1 | `' Tokyo. The capital of Japan'` | 6 | 6 | 7 | 1 | 1 | length |
| logprobs=25 → clamp 20 | `" I'm a"` | 3 | 3 | 4 | 20 | 20 | length |
| stop-string `"\n"` (not hit in 28 tok → length) | one-line text | 28 | 28 | 29 | 2 | 2 | length |
| UTF-8 emoji | `'\n\n**Title:** 🌍🌍✨\n\n**Subtitle'` | 12 | 12 | 12 (11 content + finish) | 2 | 1–2 | length |

The UTF-8 emoji completions case is live evidence of merged deltas and map-key collisions:
`max_entries/chunk = 2` (one chunk carried two entries for two tokens whose visible text
merged) and `map_key_collisions = 2` (two byte-level token ids both decode to U+FFFD, so
the text-keyed top maps collapse — same as non-stream). Streamed `tokens`,
`token_logprobs` and `top_logprobs` still equalled the non-stream object exactly. A
test-only assertion "greedy chosen == top[0] map value" tripped on this collision in the
previous run (parity had already passed); the harness now counts collisions instead of
asserting on them.

Completions off: `logprobs` absent and `logprobs: 0` both 200, text
`' What is the name of the'`, 7 chunks, every chunk `logprobs: null`, content/usage ==
non-stream. Completions 400s: stream n=2+logprobs → 400 `n>1 ...`;
json_object+stream+logprobs → 400 `logprobs is not supported with response_format json_object`.

Note on stop-string coverage: chat stop-string hit live (finish=stop, trimmed text, 24
entries incl. the stop token); the completions stop-string request did not reach `"\n"`
within 28 tokens (finish=length, 28 entries). Completions stop-trim goes through the same
shared `StreamText` + trailing-empty-chunk code path covered by the unit tests.

### Live run 1 — partial window (14:56:38–14:57:15), 6/6 chat cases passed

Before the full run, a first window under heavy lock contention showed server startup
35.46 s (concurrent builds; idle startup is ~1 s) and passed the 6 chat cases then reached
(greedy top3, sample top2, top0, top20, top25-clamp, stop-string) with the same 0.00
dlogprob; the Python harness then crashed printing the emoji reply to a cp1252 console
after that case's assertions had passed. Fixed with `sys.stdout.reconfigure(encoding="utf-8")`.
Preserved as `r132_logprobs_live_run1.log` / `r132_logprobs_serve_run1.err`. The rerun was
blocked by lock contention (r132_ab/muse/femto jobs; `gpu_lock` waits of 900/120/150 s
timed out) until the free window at 15:10:28.

### Lock-contention note

Live validation needed ~20 s of lock + ~10 s of requests but queued behind Qwen4 batch3,
cache, Muse and femto A/B jobs whose wrappers hold `gpu.lock` for whole groups, with
non-FIFO polling handoffs. One 35 s and several 10 s windows were obtained; no unrelated
PIDs were killed; all server children were ours and terminated in `finally`.

## SSE trace (captured)

Chat greedy `logprobs:true, top_logprobs:3` (full body: `r132_logprobs_chat_sse.txt`):

```
data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0,"logprobs":null}],"created":1798171034,"id":"chatcmpl-1798171034908434","model":"m","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"Paris"},"finish_reason":null,"index":0,"logprobs":{"content":[{"bytes":null,"logprob":-0.7154214978218079,"token":"Paris","top_logprobs":[{"bytes":null,"logprob":-0.7154214978218079,"token":"Paris"},{"bytes":null,"logprob":-0.8643205761909485,"token":"France"},{"bytes":null,"logprob":-3.5622403621673584,"token":"capital"}]}]}}],"created":1798171034,"id":"chatcmpl-1798171034908434","model":"m","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"."},"finish_reason":null,"index":0,"logprobs":{"content":[{"bytes":null,"logprob":-0.5089733004570007,"token":".","top_logprobs":[{"bytes":null,"logprob":-0.5089733004570007,"token":"."},{"bytes":null,"logprob":-0.9218513369560242,"token":"<|im_end|>"},{"bytes":null,"logprob":-8.740471839904785,"token":","}]}]}}],"created":1798171034,"id":"chatcmpl-1798171034908434","model":"m","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{},"finish_reason":"stop","index":0,"logprobs":null}],"created":1798171034,"id":"chatcmpl-1798171034908434","model":"m","object":"chat.completion.chunk","usage":{"completion_tokens":2,"prompt_tokens":23,"prompt_tokens_details":{"cached_tokens":22},"total_tokens":25}}

data: [DONE]
```

Completions greedy `logprobs:3` first chunk + finish (full body:
`r132_logprobs_completions_sse.txt`, 9 chunks):

```
data: {"choices":[{"finish_reason":null,"index":0,"logprobs":{"token_logprobs":[-0.33509668707847595],"tokens":[" Paris"],"top_logprobs":[{" Lyon":-4.286514759063721," Paris":-0.33509668707847595,"...":-3.9742319583892822}]},"text":" Paris"}],"created":1798171830,"id":"cmpl-1798171830929496","model":"m","object":"text_completion"}

data: {"choices":[{"finish_reason":"length","index":0,"logprobs":null,"text":""}],"created":1798171830,"id":"cmpl-1798171830929496","model":"m","object":"text_completion","usage":{"completion_tokens":8,"prompt_tokens":5,"prompt_tokens_details":{"cached_tokens":4},"total_tokens":13}}

data: [DONE]
```

## Limits / notes

- `logprobs` is exact and streamed only for the baseline (non-spec) loop. Speculative decoding
  with `logprobs` remains rejected in `Session::generate` (no silent approximations).
- Constrained JSON (`json_object`/`json_schema`) + logprobs remains rejected (existing).
- Tools + `stream:true` + logprobs is a clean 400 (see above); tools non-stream + logprobs is
  unchanged.
- `n>1` + stream remains rejected; non-stream `n>1` + logprobs is unchanged per-choice.
- One `Event::Token` == one generated token == one logprob entry. A content chunk normally
  carries one entry; it carries >1 only when earlier tokens produced no visible text yet
  (held-back multi-byte char / stop-string trim). A final empty-content chunk is emitted only
  when the last generated token(s) contributed no further visible text, so the number of
  streamed entries always equals `usage.completion_tokens` (baseline) and the non-stream
  `logprobs` count.
- Completions `top_logprobs` maps are keyed by decoded token text (existing non-stream shape);
  if two top token ids decode to the same text the map has fewer keys (same as non-stream;
  chunk entries are built per token so assembled maps still match non-stream).
- `cached_tokens` in `usage.prompt_tokens_details` can differ between the non-stream and stream
  request because the second request reuses the prompt prefix KV; prompt/completion/total
  tokens, finish reason and content/logprobs match.
- Qwen4 live was not run: Qwen4-35B is slow/heavy and the GPU lock was contended by cache,
  batch and Muse jobs; the streaming-logprobs code is in the arch-independent serve/session
  baseline path exercised by Qwen3-0.6B (and by synthetic tests), not in qwen4 engine code.
- The historical `tools/ref/scan_work/serve121.py` expected the old stream+logprobs 400; it is
  a round-121 artifact and was not edited. `r132_streamlogprobs_live.py` is the current live
  coverage.
- Harness note: the first live run (14:56:39–14:57:15) passed 6 chat cases then crashed in the
  Python harness itself on a cp1252 console print of an emoji reply (not a server failure);
  fixed with `sys.stdout.reconfigure(encoding="utf-8")` and rerun.
