# Round 131 — true incremental tool-call streaming (`stream:true` + active tools)

**Status: DONE.** `handle_chat_tool_stream` in `crates/inferdna2-serve/src/server.rs` no longer
buffers the generation. The old `chat_buffered_stream_chunks` + buffered handler were removed and
replaced by an incremental `ToolStreamParser` + SSE writer. Non-stream chat, no-tools streaming,
`tool_choice:"none"` and `n>1` stream rejection are unchanged.

Final workspace run: **151 passed / 0 failed / 25 ignored** (+1 ignored serve doctest), exit 0
(`cargo test --release --workspace`; engine 62/25 ignored, gguf 10, model 3, serve 65,
tokenizer 11). Serve's 65 = 24 `server::tests` (13 `tool_stream_*`), 35 `json_grammar`, and 6
`history::tests` from concurrent task-18 work; an intermediate run before that work landed was
141/24 ignored, and one run failed only in `history::tests` while that file was mid-edit
(12:43), then went green after it settled. Our `server::tests` were green in every run (24/24).
Live: Qwen3-0.6B-Q4_K_M and Qwen4-35B-A3B both pass all assertions, including prose+tool,
two-call, plain prose+tools, no-tools, `tool_choice:none`, and stream/non-stream equality.

---

## 1. Files / diff

Only `crates/inferdna2-serve/src/server.rs` was edited (no docs, no commit, no other crate files):

- `+1979 / -416` lines (LF preserved).
- `tool_call_id(stamp_us, index)` extracted (same `call_<stamp:016x><index:04x>` format);
  `tool_calls_json` (non-stream path) now calls it — wire output identical.
- Old `chat_buffered_stream_chunks` + `handle_chat_tool_stream` (lines ~1374–1537) replaced by:
  `ToolStreamEvent`, `ToolStreamParser` + JSON incremental scanners, `split_args_fragments`,
  `tool_stream_chunk`, `write_tool_stream_events`, and the new `handle_chat_tool_stream`.
- Streaming+tools tests (~lines 3507+) replaced by 13 `tool_stream_*` tests (below).
- `handle_chat` comment updated (`incremental streaming` instead of `buffering`).
- Stderr log line: `[serve] chat <id> (stream, tools): ... [tool_calls=N]` (was `(stream, buffered)`).
- Scan-work artifacts: `r131_tools_stream_live.py`, `r131_{qwen3,qwen4}_stream_live.log`,
  `r131_{qwen3,qwen4}_serve.{err,out}`, `r131_qwen4_stream_live_run1.log` (+ run1 err),
  `r131_tools_serve_tests.log`, `r131_tools_workspace_tests.log`, this report.

Non-stream parsing (`parse_tool_response` / `parse_tool_call_body` / `parse_json_tool_call` /
`parse_xml_tool_calls`) is untouched and remains the authority the stream validates against.

---

## 2. Behavior

Wire format: role chunk once (`{"role":"assistant","content":null}`, lazily written before the
first content/tool delta or before finish for an empty generation; errors before any output emit
only the SSE error event + `[DONE]`, as before), then:

- prose: `{"delta":{"content":"..."}}` chunks as soon as they are safe (only a suffix that could be
  a partial `<tool_call>`/`</think>` tag, plus trailing whitespace that may be trimmed before a
  block, is held);
- call start: `{"delta":{"tool_calls":[{"index":i,"id":"call_<stamp:016x><i:04x>","type":"function","function":{"name":"...","arguments":""}}]}}`;
- arguments: `{"delta":{"tool_calls":[{"index":i,"function":{"arguments":"<fragment>"}}]}}`
  (continuation chunks carry only `index` + `function.arguments`);
- finish: `{"delta":{},"finish_reason":"tool_calls"|r.finish_reason,"usage":{...}}` on the last
  choice chunk, then `data: [DONE]`.
- `index` is global across blocks/calls (`0,1,2,...`); ids are unique per response and distinct
  per index (`call_<stamp:016x><index:04x>`); `finish_reason` is `tool_calls` iff any call chunk
  was emitted, else the engine's `finish_reason`. `usage` is `usage_of(r)` as before.

Emission rules by format:

| markup | call start (id/name) | arguments | block close |
|---|---|---|---|
| Qwen3 JSON object `<tool_call>{"name":...,"arguments":{...}}</tool_call>` | as soon as `"name"` value is parsed (incremental JSON scan, including `{"function":{...}}` wrapper when the nested object is the source) | as soon as the top-level object's `}` is seen (canonical `arguments_string()`, split into fragments at top-level commas), typically on the token before `</tool_call>` and before generation ends | validated against authoritative `parse_tool_call_body`; no new delta |
| Qwen4 XML `<tool_call><function=...><parameter=...>` | when the block's `</tool_call>` closes (one or more `<function=...>` per block) | full canonical JSON with the start at block close | one block emitted atomically in call order |
| JSON array `[{...},{...}]` | at block close (all calls, global indices) | full canonical JSON each | emitted in order |

Step-by-step state machine in `ToolStreamParser`: `Start` (detect leading think) → `Think` /
`ThinkAfter` (hold leading think block) → `Prose` (hold suffix, emit content / enter block) →
`Block` (`Unknown` → `JsonSingle` / `JsonArray` / `Xml`; per-block incremental JSON scan or
close-time parse) → `RawFallback` (malformed: remaining bytes are content). `finish()` flushes:
unclosed `<tool_call>` → raw span as content; held trailing whitespace → dropped when a call was
emitted, kept for plain fallback; pending think prefix with no call → raw text as content.

Fallback and whitespace:

- Malformed before any call chunk was emitted (bad/unknown block body, missing/empty name, XML
  parse failure, unclosed block without a parsed name, trailing garbage around a valid JSON
  object): the raw `<tool_call>...</tool_call>` span (restoring whitespace trimmed before it) plus
  the rest of the response is delivered as content; assembled content equals `r.text`
  byte-for-byte for first-block / plain cases, no tool chunks, `finish_reason = r.finish_reason`.
- Plain generation with tools active is byte-exact `r.text` (leading/trailing whitespace kept;
  only trailing U+FFFD is held back like no-tools streaming).
- Successful parse: prose pieces are trimmed at piece ends and joined with `\n` exactly like the
  non-stream parser (`pieces.join("\n")`); pure markup yields no content delta; markup never
  appears in a content delta.
- Leading think: a generation starting with `<think>` (what Qwen3 emits with `enable_thinking`) or a
  leading `</think>` is held; if a `<tool_call>` follows, everything through the last think close
  before the call is dropped (`rfind` semantics, matching `parse_tool_response`); if no call
  follows, the raw text (reasoning + tags) is emitted as content at finish, matching the
  non-stream fallback.

---

## 3. Live verification

Commands (each starts its own `inferdna2 serve` child and terminates only that child):

```
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r131_tools_stream_live.py qwen3
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r131_tools_stream_live.py qwen4
```

Models: `models\Qwen3-0.6B-Q4_K_M.gguf`; `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`.

Per model the script checks:

1. **weather tool, `stream:true`** (system directive as r129: "You are a weather assistant … you
   MUST call the get_weather function with the city name", user "What's the weather in Paris?
   Call get_weather now."): 200, `[DONE]`, no `<tool_call>`/`</tool_call>`/`<function=`/`<parameter=`
   anywhere in the SSE lines or content deltas; role chunk shape/id/created/model; tool call
   index/type/id shape; finish chunk is the last choice chunk with `finish_reason:"tool_calls"` +
   `usage` (prompt/completion/total/cached); assembled content and assembled `function.arguments`
   **exactly equal** the non-stream response for the same request; arguments parse as JSON and
   equal the non-stream object; finish/prose/tool deltas arrive before the finish chunk.
2. **plain prose with tools active** ("Reply with exactly: hello"): content streams as multiple
   deltas before finish, no `tool_calls`, content equals non-stream content, finish `stop`.
3. **no tools stream** and **tools + `tool_choice:"none"`** ("Count from 1 to 5…"): unchanged
   token-delta streaming, no `tool_calls`, both produce the same 13/30 deltas.
4. **two tools / two calls** ("What's the weather in Paris and what time is it in UTC? Call both
   tools."): both models emitted two calls; streamed list equals non-stream list in order,
   indices 0 then 1, distinct ids, args exact; content (empty) matches.

Results (both models): `ALL QWEN3 ASSERTIONS PASSED`, `ALL QWEN4 ASSERTIONS PASSED`.
Full traces: `tools/ref/scan_work/r131_qwen3_stream_live.log`, `r131_qwen4_stream_live.log`
(run1 at ~9 tok/s: `r131_qwen4_stream_live_run1.log`; both runs passed).

### 3.1 After: Qwen3-0.6B weather (pure JSON markup, 19 gen tok, prompt 175, prefill 105 ms, decode 140 ms)

```
+179.1ms event[0]: delta {"content":null,"role":"assistant"}
+179.1ms event[1]: delta {"tool_calls":[{"function":{"arguments":"","name":"get_weather"},
                   "id":"call_0006636b68b9d62d0000","index":0,"type":"function"}]}
+244.3ms event[2]: delta {"tool_calls":[{"function":{"arguments":"{\"city\":\"Paris\"}"},"index":0}]}
+258.0ms event[3]: delta {} finish_reason "tool_calls" usage {prompt 175, completion 19, total 194}
```
Name/start at 179 ms (**79 ms before the finish chunk**); canonical args at 244 ms (**14 ms before
finish**, before the `</tool_call>` token is complete). Non-stream wall 169 ms; streamed content
`""` == non-stream `content:null`; streamed args `{"city":"Paris"}` == non-stream.

### 3.2 After: Qwen4-35B weather (prose + XML, 37 gen tok, prompt 197; prefill 6269 ms, decode 1214 ms)

```
+6317.9ms role
+6318.0ms content "I"
+6357.1ms content "'ll"
+6387.5ms content " check"
... (12 content deltas in all: "I'll check the weather in Paris for you right away.")
+6672.1ms content "."
+7499.2ms tool_calls start index 0 id call_0006636b6a2295f50000 type function name get_weather args ""
+7499.3ms tool_calls args fragment index 0 "{\"city\":\"Paris\"}"
+7568.8ms finish_reason "tool_calls" usage {prompt 197, completion 37, total 234}
```
First content arrives at 6.318 s (prefill ends 6.269 s → **~49 ms after decode starts**), i.e.
**1.25 s before the finish chunk**; the XML call is emitted at its `</tool_call>` close at
7.499 s (**70 ms before finish**) — not at end of generation. Assembled content and args equal
non-stream exactly (`content`: "I'll check the weather in Paris for you right away.";
args `{"city":"Paris"}`). Run 1 at ~9 tok/s showed the same shape: content 9.519–10.361 s, call
12.530 s, finish 12.931 s (content **3.4 s** before finish, call **0.40 s** before finish).

### 3.3 After: two calls, Qwen3 JSON (two blocks) / Qwen4 XML (two blocks)

Qwen3 (39 gen tok): role+name0 200.3 ms, args0 266.6 ms, name1 344.3 ms, args1 408.6 ms,
finish 423.0 ms. Global indices 0/1, ids `…0000`/`…0001`; args `{"city":"Paris"}`,
`{"tz":"UTC"}`; content `""`; both match non-stream.
Qwen4 (50 gen tok): call 0 (start+args) at 6164 ms, call 1 at 6961 ms, finish 7028 ms; global
indices 0/1, distinct ids; args match non-stream.

### 3.4 After: prose-only with tools active

- Qwen3: 12 content deltas, first at 103.3 ms, finish at 183.8 ms; `"Hello! Let me know if
  there's anything you need."` == non-stream; finish `stop`.
- Qwen4: content `"hello"` at 1208 ms, finish 1278 ms (1 token); == non-stream; finish `stop`.
- Qwen3 no-tools / `tool_choice:"none"`: 30 content deltas each, identical content; Qwen4:
  13 deltas each, identical content `"1, 2, 3, 4, 5"`.

### 3.5 Before (buffered handler, r127/r129 logs)

The old handler discarded every `Event::Token`, waited for `Done(r)`, then wrote all chunks at
once. So the first non-role delta (and the role chunk itself) arrived **at generation end**, and
there was exactly one prose delta and one `tool_calls` delta carrying name+full arguments:

- Qwen3 r127 (`tools/ref/scan_work/r127_live.log`, weather, 19 gen tok): 3 events — role, one
  `tool_calls` chunk `{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}`, finish — all
  emitted after the 19 tokens finished (~140 ms of decode this round) → first-tool latency ≈
  finish time.
- Qwen4 r129 (`tools/ref/scan_work/r129_q4tools_live.log`, weather, 37 gen tok, 1244 ms gen):
  4 events — role, one prose delta, one `tool_calls` chunk (name+full args), finish — all at
  Done → first-content and first-tool latency ≈ 1.2–1.4 s (generation end), and prose could not
  be seen until the tool call had also finished.

### 3.6 Latency before/after summary

"Before" is structural (old handler wrote only on `Done`): first content/tool delta == finish
time; historical logs confirm all chunks were emitted together. "After" is measured per-event
arrival in `r131_*_stream_live.log`; the finish chunk is still the last choice chunk, so
`finish - first_delta` is the latency removed from the first-delta path.

| case | before: first delta | after: first content | after: first tool start | after: first args | after: finish | first-delta earlier by |
|---|---|---|---|---|---|---|
| Qwen3 weather (pure markup, 19 tok) | ≈ finish (258 ms) | — | 179 ms | 244 ms | 258 ms | 79 ms (name), 14 ms (args) |
| Qwen3 prose+tools (12 tok) | ≈ finish (184 ms) | 103 ms | — | — | 184 ms | 80 ms |
| Qwen3 two calls (39 tok) | ≈ finish (423 ms) | — | 200 ms | 267 ms | 423 ms | 223 ms (call 0 start), 156 ms (args 0) |
| Qwen4 weather run2 (30 tok/s; prefill 6.27 s, dec 1.21 s) | ≈ finish (7.57 s) | 6.32 s | 7.50 s | 7.50 s | 7.57 s | 1.25 s (content), 70 ms (XML call) |
| Qwen4 weather run1 (9 tok/s; prefill 9.25 s, dec 3.11 s) | ≈ finish (12.93 s) | 9.52 s | 12.53 s | 12.53 s | 12.93 s | 3.41 s (content), 400 ms (XML call) |
| Qwen4 two calls run2 (50 tok) | ≈ finish (7.03 s) | — | 6.16 s | 6.16 s | 7.03 s | 865 ms (call 0), 66 ms (call 1) |

(For pure-markup Qwen3, "first content" does not exist — no content delta is emitted, as required.)

---

## 4. Tests added/updated in `server.rs` (`server::tests`)

Replaced the 7 old `buffered_stream_*` tests (which asserted the buffered/whole-response shape)
with new semantics tests; existing `parse_tool_calls_*` / `parse_tool_response_*` /
`tool_calls_json_encodes_openai_shape` / `parse_tools_*` / `parse_tool_choice_*` are unchanged and
still pass (non-stream parser behavior unchanged).

| test | covers |
|---|---|
| `tool_stream_json_emits_name_then_args_before_close` | split `<tool_`/tag/name/args; start chunk right after name (piece 2), arg fragment(s) at args close (piece 3), close (piece 4) validates only; args == non-stream `arguments_string()`; no markup in content |
| `tool_stream_prose_streams_before_and_after_call` | prose deltas before any tool event and after call; `\n` piece join; content == non-stream |
| `tool_stream_multiple_json_calls_canonical_args_and_global_indices` | two JSON blocks, prose before/between/after; out-of-order argument keys (`unit,city` / `tz,format`) still produce canonical sorted-key `arguments_string()`; global indices 0/1; event order (content → call0 args → prose → call1 → prose) |
| `tool_stream_xml_blocks_emit_when_each_block_closes` | XML block 1 starts emitting only in the piece where `</tool_` completes; multiple `<function=...>` per block; block 2 calls in order; content == non-stream |
| `tool_stream_json_array_and_function_wrapper_blocks` | `{"function":{...}}` wrapper streams nested name early + args; JSON array block emits all calls at close in order |
| `tool_stream_malformed_falls_back_to_exact_raw_content` | malformed block after prose, missing `name`, unclosed literal `<tool_call>` in prose, plain text with whitespace, dropped-whitespace-before-block restoration: content == raw exactly, no tool chunks |
| `tool_stream_malformed_after_name_keeps_start_and_delivers_raw_span` | documented streaming limit: start kept (args `""`), no arg fragments emitted, raw malformed span + rest delivered as content |
| `tool_stream_think_prefix_is_dropped_before_calls` | leading `<think>` + call (held, dropped, no leak), leading `</think>` + call, leading `<think>` with no call → raw text incl. think as content |
| `tool_stream_error_event_matches_sse_convention` | existing error event shape preserved |
| `tool_stream_handler_emits_incremental_sse_for_json_call` | loopback SSE: role/content/start/args/finish order, id format, chunk shapes, usage, `[DONE]`, no markup, assembled == non-stream |
| `tool_stream_handler_emits_xml_calls_as_each_block_closes` | loopback SSE: two XML calls across split `</tool_call>` tokens, ids/index order 0,0,1,1, content before/after, finish `tool_calls`, usage |
| `tool_stream_handler_plain_prose_and_empty_generation` | plain prose+tools streams deltas and equals non-stream; empty generation → role + finish only, content `""` |
| `tool_stream_handler_malformed_fallback_and_errors` | malformed fallback through SSE; error before any output → error+`[DONE]` only; error after output → role+content+error+`[DONE]`, no finish chunk |

All tests are deterministic and network-free except the existing loopback-socket pattern
(preloaded mpsc channel, no threads/timing assertions); the suite finishes in ~0.02 s.

Run results:

- `cargo test --release -p inferdna2-serve server::tests` → 24 passed (13 `tool_stream_*` + 11
  existing server tests; filter also selects nothing else).
- `cargo test --release -p inferdna2-serve` → 65 passed / 0 failed, 1 ignored doctest
  (log: `r131_tools_serve_tests.log`; includes concurrent `history::tests`/`json_grammar`).
- `cargo test --release --workspace` → exit 0: engine 62 passed/25 ignored, gguf 10, model 3,
  serve 65, tokenizer 11 (151 passed / 25 ignored, +1 ignored serve doctest; log:
  `r131_tools_workspace_tests.log`).

---

## 5. Limits / deviations (deliberate or inherent to streaming)

1. **JSON arguments arrive at the argument value's close, not per-character during argument
   generation.** `function.arguments` must equal the non-stream `arguments_string()`, which is
   `serde_json::to_string` of the parsed value: compact and with object keys sorted (serde_json
   `Map` = BTreeMap). That canonical order is only known when the top-level `}` closes (a later
   key can always sort before earlier ones). Emitting raw compact fragments early would match
   only when the model happens to emit keys in sorted order and would break exactness otherwise.
   So the parser emits the call **start (id/type/name) as soon as `"name"` is parsed**, and the
   **canonical argument fragments at top-level `}`** (normally the token before `</tool_call>`,
   before generation ends). Fragments are split at top-level commas (strings/nested values
   respected); their concatenation is exactly `arguments_string()` for any key order, and the
   close-time validation against `parse_tool_call_body` guarantees it. (If the model emits a
   number/string/array arguments value, the same rule applies; JSON array blocks emit at close.)
2. **XML calls emit at block close** (as required minimum): per-parameter incremental XML
   arguments would need the full `<function>` body for canonical JSON and the non-stream parser's
   all-or-nothing block semantics, so each `<function=...>` is emitted when its `</tool_call>`
   closes; multiple `<function>` entries in one block emit in order at that point.
3. **Malformed only after a valid `"name"` was streamed**: the start chunk is already on the wire
   (streaming cannot retract it). The parser emits no argument fragments, keeps the start with
   `arguments: ""`, delivers the raw malformed block span (plus rest) as content, and finishes
   with `tool_calls` (any call emitted rule). A non-stream request for the same text would
   return raw content with no `tool_calls` and `r.finish_reason`. Malformed conditions detectable
   before a name is emitted (bad body, missing/empty name, XML errors, unclosed block) fall back
   to exact raw content with `r.finish_reason`. This is tested/documented in
   `tool_stream_malformed_after_name_keeps_start_and_delivers_raw_span`.
4. **Mid-stream `</think>` without a leading think block**: if prose was already streamed and a
   bare `</think>` + `<tool_call>` follows later, the prefix cannot be retracted; the tag itself
   is dropped and later prose/call stream normally (non-stream `rfind("</think>")` would drop the
   already-streamed prefix). A leading `<think>` / leading `</think>` block is handled exactly (held,
   dropped when a call follows, kept as raw content when none follows). With
   `enable_thinking=true` Qwen3 emits a leading `<think>`, so the real think+tool path is handled.
5. **Whitespace**: leading whitespace of the *first* prose piece is streamed raw (needed for
   byte-exact plain fallback), so if a tool call later makes the response a "tool response", the
   non-stream parser would trim that leading whitespace while the stream keeps it; trailing
   whitespace before a block is held and dropped, leading whitespace of pieces after a block /
   think close is dropped, and pieces are joined with `\n` — all matching non-stream. Pure plain
   generation is byte-exact raw (including trailing whitespace) and equals non-stream content.
6. **Wrapper/duplicate-key edge cases**: `{"function":{...}}` streams when the nested object is
   the source (the normal `type` then `function` order, or `function` first). If a top-level
   `"name"` is emitted before a later `"function"` object appears, the close-time validation
   detects the mismatch and falls back to raw content for that block (start kept, as in limit 3).
   Duplicate `name`/`arguments` keys: the incremental scan uses the first name; validation
   catches a mismatch and falls back.
7. **Role chunk** is `{"role":"assistant","content":null}` for both tool and plain cases now
   (old buffered plain fallback used `{"role":"assistant"}` without content; both are valid
   OpenAI; `content:null` matches the old buffered tool case). It is written lazily so an early
   worker error still yields only the error event + `[DONE]`.
8. `n=1` only: `stream:true` + `n>1` still 400; `logprobs`+stream, constrained formats+tools
   still 400 (unchanged). No docs were updated (per scope).

---

## 6. Reproduce

```
cargo test --release -p inferdna2-serve
cargo test --release --workspace
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r131_tools_stream_live.py qwen3
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r131_tools_stream_live.py qwen4
```

Artifacts in `tools/ref/scan_work/`:
- `r131_tools_stream_report.md` (this file)
- `r131_tools_stream_live.py` (live harness; writes per-model logs/err/out)
- `r131_qwen3_stream_live.log`, `r131_qwen4_stream_live.log` (+ run1 copy), `r131_qwen{3,4}_serve.{err,out}`
- `r131_tools_serve_tests.log`, `r131_tools_workspace_tests.log`
