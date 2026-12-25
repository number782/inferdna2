# Round 133 — Serving remaining (serve-mega, task-29)

**HALTED mid-live-validation by user order** ("stop all GPU/build runs NOW"). No GPU process or
`gpu.lock` is held by this work; the second live attempt was waiting on another agent's lock
and was killed/finished before running. Report is written from data already collected.

Files changed (only these; no docs/commit):

- `crates/inferdna2-serve/src/server.rs` — n>1 streaming, tool_choice enforcement, echo,
  tool-call-turn token-id history + tests (+1818/−281 total vs HEAD, includes tests).
- `crates/inferdna2-serve/src/session.rs` — femto GPU replay fix (+12/−0).
- Scratch: `tools/ref/scan_work/r133_serve_live.py` (Qwen3 matrix, full script but **not
  completed live**), `r133_serve_qwen4_live.py` (Qwen4 tool-history + enforcement, **not run**),
  `r133_serve_live.log`, `r133_serve_chat_n2_sse.txt`, `r133_serve_live_serve.err`,
  `r133_serve_tests.log`, `r133_serve_build.log`.

## Status summary

| # | Item | Status | Evidence |
|---|------|--------|----------|
| 1 | `n>1` + `stream:true` (chat + completions) | **DONE (code + unit tests); live PARTIAL** | chat n=2 greedy streamed SSE + non-stream parity passed before harness bug; trace saved. Sampled/n=3+logprobs/tools/completions/invalid-n live cases scripted but not run (HALT). |
| 2 | `tool_choice` `required`/named enforcement (non-stream + stream; JSON + XML; auto/none unchanged) | **DONE (code + unit tests); live BLOCKED-BY-HALT** | enforcement/retry/directive/XML+JSON validation unit tests pass; retry log lines added. Qwen3 + Qwen4 live matrix scripted, not run. |
| 3 | `echo` on completions (+ 400 with `logprobs`) | **DONE (code); unit-test coverage indirect; live BLOCKED-BY-HALT** | non-stream prefix, streaming echo chunk per choice, n>1, stop, matrix scripted; no dedicated echo unit test. |
| 4 | Token-id history for tools/think shapes | **DONE for Qwen4 effort-off tool-call turns (code + unit tests); think-enabled turns BLOCKED (unsafe — concrete reason below); live BLOCKED-BY-HALT** | key/sanitize/order-safety unit tests pass; Qwen4 ON/OFF measurement script ready, not run. |
| 5 | Femto GPU replay bug (lead's request) | **DONE (code, compiled); live rerun pending (root)** | `no_rewind_state` forces `reuse=0`/reset/cached=0 for `inkling2*` when `!supports_state_snapshot()`; CPU femto/others unchanged. |
| — | 400 matrix coherence | **DONE (code)** | tools+stream+logprobs, constrained+logprobs, spec+logprobs retained; n>1+stream 400 removed; echo+logprobs 400 added. Live matrix scripted, not run. |

### Verification state at HALT (exact)

- **Unit tests:** `cargo test --release -p inferdna2-serve` → **84 passed / 0 failed / 1 ignored**
  (doctest), log `r133_serve_tests.log`. That is the pre-HALT code **except** the final
  `forced_tools` change in `handle_chat` (named `tool_choice` renders only the forced tool):
  added after that run; no unit test exercises `handle_chat`, so the 84 result still applies to
  all other code.
- **Release build:** final source compiled and linked with
  `cargo rustc --release -p inferdna2-cli --bin inferdna2 -- -o target\release\inferdna2_r133.exe`
  → `Finished release profile`, `inferdna2_r133.exe` 10,490,880 bytes, mtime 20:24:38
  (`r133_serve_build.log`); this binary includes the `forced_tools` change. The default
  `target/release/inferdna2.exe` was **not** overwritten (other agents' servers held it);
  workspace/CLI build was not run after the last edit.
- **Workspace tests:** `cargo test --release --workspace` was **not** completed (shared tree hit
  repeated other-agent WIP compile errors in `qwen35moe.rs` / `qwen4_gpu.rs` / `json_grammar.rs`,
  then HALT). Run when tree is quiet.
- **Live Qwen3-0.6B:** only run 1's first case completed (see item 1). Run 2 of
  `r133_serve_live.py` waited in `gpu.lock` behind other agents and did not start; HALT.
- **Live Qwen4 / femto:** not run by me (HALT / root reruns femto).

## 1. `n>1` streaming — DONE (code + unit tests), live partial

Removed the `n>1 + stream:true` 400 on both endpoints; `parse_n` remains `1..=8` (invalid 400
unchanged). `n == 1` without enforced tool_choice keeps the legacy code path byte-for-byte
(submit before SSE head for 500 JSON on worker error, role chunk, per-token content/`logprobs`
deltas, pending flush, finish chunk with `usage`, `[DONE]`).

`n > 1` (chat, `server.rs` `// ---------- multi-choice / enforced streaming ----------`):
choices generated **sequentially** from the same prompt; choice `i` gets seed `seed+i` when
`temperature > 0` (same as non-stream); each choice is submitted only after the previous choice
finished (client disconnect/write error stops before queuing later choices). SSE shape:

- per choice `i` (ascending, grouped): role chunk `{index:i, delta:{role:"assistant"}, finish_reason:null}`
  (+`logprobs:null` if logprobs requested) → content/tool delta chunks with `index:i` → one finish
  chunk `{index:i, delta:{}, finish_reason, logprobs:null if requested}`;
- chat content/logprobs chunks carry `choices[0]`-equivalent builders with `index:i`
  (`chat_stream_choice_at`/`completion_stream_choice_at`); logprobs entries/per-token pending
  buffering identical to `n=1`;
- tools (`auto`): each choice is streamed with the incremental tool parser; tool-call ids use
  `stamp+i` (same scheme as non-stream `tool_calls_json(stamp+i)`), so ids differ per choice;
- after all choices: final usage chunk `{object:"chat.completion.chunk"|"text_completion",
  id, created, model, choices:[], usage}` where `usage = usage_of_many(&results)` (prompt once,
  completion summed, cached from first choice), then `[DONE]`. `n=1` never emits this extra
  chunk (`usage` stays on its finish chunk);
- generation error mid-stream: SSE error event (`data: {"error":...}`) + `[DONE]`, no usage
  chunk for incomplete choices; HTTP 200 (SSE already started).

Completions: per choice echo chunk (if `echo`) → content chunks with `index:i` → pending
logprobs flush → finish chunk `{text:"", index:i, logprobs:null, finish_reason}`; aggregate usage
chunk for `n>1`; `n=1` submits before head and puts usage on finish as before.

Tests added (`server::tests`):
`parse_n_accepts_one_to_eight_and_rejects_others`,
`multi_choice_stream_helpers_carry_choice_index`,
`usage_of_many_aggregates_n_choices_like_nonstream`
(+ existing logprobs tests still green).

### Live evidence collected (Qwen3-0.6B-Q4_K_M, run 1, 20:11–20:12)

`r133_serve_chat_n2_sse.txt` — request `{messages:[user "The capital of France is"],
max_tokens:8, temperature:0, n:2, stream:true}`; non-stream `n=2` first, then stream. The script's
checks that ran before its own harness bug (a bad `len(choice["tokens"])` expression after the
usage checks) all passed: per-choice content equal to non-stream, per-choice finish equal
(`length`), greedy choices identical, `usage` equal. Saved SSE (21 chunks + `[DONE]`):

- choice 0: role `index:0`; content deltas `The| capital| of| France| is| **|Paris|**` (9 chunks);
  finish `{"delta":{},"finish_reason":"length","index":0}`;
- choice 1: same with `index:1`; finish `length` `index:1`;
- final usage chunk: `"choices":[]`, `usage={prompt_tokens:17, completion_tokens:16,
  total_tokens:33, prompt_tokens_details:{cached_tokens:16}}`;
- `data: [DONE]`.

Server stderr (`r133_serve_live_serve.err`): non-stream `[n=2]` lines choice0 `17 prompt (0
cached, 17 new), 8 gen`, choice1 `17 prompt (16 cached, 1 new), 8 gen`; stream `[n=2]` lines
choice0/1 `17 prompt (16 cached, 1 new), 8 gen`.

**Not live-verified (HALT):** sampled n=2 equal to non-stream; n=3 + logprobs parity; n=2 tools
auto (per-choice deltas/ids); n=2 enforced tools; completions n=2/n=3, sampled and logprobs;
n=1 unchanged live; invalid n 400 live. All are in `r133_serve_live.py` sections 2–8, 19; rerun
with `INF_LIVE_EXE=target\release\inferdna2_r133.exe python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r133_serve_live.py`.

## 2. `tool_choice` enforcement — DONE (code + unit tests), live pending

Engine exposes no tool-call grammar hook (and engine edits are out of scope), so enforcement is
**constrained prompt + validate + bounded retries**:

- `ToolChoice::Required`: ≥1 call and every emitted call must name a supplied tool.
- `ToolChoice::Function(name)`: ≥1 call and every emitted call must be `name`; additionally the
  prompt's `tools` list is reduced to just the forced tool (`forced_tools`,
  `server.rs:3648`) — other supplied tools cannot be called. `auto`/absent/`none` prompt
  rendering and behavior are unchanged (all tools / no tools).
- Up to `TOOL_ENFORCE_ATTEMPTS = 3` attempts (`server.rs:1293`). Attempt 0 is the normal
  request; attempts 1–2 append a directive to the last `user` message (`messages_with_directive`,
  `tool_choice_directive`): attempt 1 asks for the required/named call, attempt 2 is the stronger
  "entire response must be a tool call to `name`" variant. If no user message exists, a user
  directive message is appended. History sanitizer still runs before variant rendering.
- Validation: `check_tool_choice` (`server.rs:1332`); non-stream parse `parse_tool_response`
  (Qwen3 JSON + Qwen4 XML). Streaming enforced choices are **buffered per attempt**: tokens are
  collected, parsed with `parse_tool_response`, and replayed through the streaming tool parser
  (`tool_stream_events_for_generation`); the streamed `ToolStart` names must equal the non-stream
  parsed names, else it retries. Chunks are emitted only after validation (retries cannot retract
  SSE). `auto` tool streaming remains incremental.
- Failure: non-stream → **500** JSON `{"error":{code:500,message,...}}` with
  `tool_choice 'required' was not satisfied after 3 attempts (last failure: ...)` or
  `tool_choice function '<name>' was not satisfied after 3 attempts (...)`; stream → SSE
  `{"error":...}` event + `[DONE]` (no finish/usage for the failed choice; choices already
  completed remain). Worker/generation errors during enforcement are reported the same way
  (non-stream 500 / stream error event). Each failed attempt logs
  `[serve] tool_choice enforcement: attempt k/3 failed (...); retrying` (unless `--quiet`).
- `n>1` + enforced choice: applied per choice independently (each choice up to 3 attempts).
- Limits: prompt-based, not a token-level guarantee — a model that never complies yields the
  500/SSE error after 3 attempts (e.g. `max_tokens:1`); retries add up to 2 extra generations
  and the retry prompt differs (directive appended, named tool list filtered); `auto`/`none`
  semantics unchanged; no retry when `auto` emits no call.

Tests: `check_tool_choice_enforces_required_and_named` (JSON + XML, unknown names, mixed/multi
calls), `enforcement_directives_are_bounded_and_name_the_required_tool`,
`enforcement_directive_is_appended_to_last_user_message_only`,
`buffered_tool_events_replay_matches_incremental_parser` (Qwen3 JSON/Qwen4 XML buffered replay
equals incremental parser and call names equal non-stream parse). Live required/named/auto/none
+ failure cases are scripted in `r133_serve_live.py` §9–15 and `r133_serve_qwen4_live.py`; not run.

## 3. `echo` (completions) — DONE (code), live pending

- `echo:true`: prompt text is the supplied prompt string (or first string of an array), or
  `tok.decode(prompt_ids)` for a token-id array (`prompt_echo` computed before prompt ids move).
- Non-stream: each choice `text = prompt_echo + generated text`; `usage` unchanged
  (prompt tokens counted in `prompt_tokens`, completion tokens are generated only).
- Stream: each choice emits an echo chunk first `{text: prompt_echo, index:i, logprobs:null,
  finish_reason:null}` (skipped only if the decoded prompt echo is empty, e.g. all-control-token
  prompt), then generated content chunks; `n=1` usage stays on finish, `n>1` aggregate usage
  chunk. Works with `n>1`, stop strings (`echo` prefix + stop-trimmed generated text), `stream`.
- `echo:true` + `logprobs`/`top_logprobs` (i.e. `params.logprobs`) → **400**:
  `echo is not supported together with logprobs (prompt-position logits are not available; omit echo or omit logprobs)`
  (stream and non-stream). `echo:true, logprobs:0` allowed; `echo:false` + logprobs unchanged.
- Prompt logprobs are **not implemented**: `GenResult`/`Session::generate_with_logprobs` expose
  only generated-token `TokenLogprob`; prompt-position logits are not retained/exposed by the
  runner (engine hooks out of scope), so faking them was rejected. Documented as a hard 400.
- No dedicated unit test (inline in `handle_completions`); live cases scripted §16–18.

## 4. Token-id history for tools/think shapes — tool-call turns DONE, think turns BLOCKED

### Tool-call turns (Qwen4 effort off) — implemented in `server.rs` (history.rs untouched, not in scope)

New separate `Shared::tool_history: Arc<TokenHistory>` (enabled only for `qwen4exp`, gated by
`INF_TOKEN_HISTORY` cap; `INF_TOKEN_HISTORY=0` disables; `INF_TOKEN_HISTORY_DEBUG` logs
`[history] record tool` / `[history] tool sanitize`).

- **Why Qwen4 only:** Qwen4 renders an assistant turn as `assistant\n thinking` + effort-off
  ` response` + content + rendered tool-call XML + `<|im_end|>`, and its generation prompt ended
  with the same `assistant\n` + ` thinking` + ` r` (`effort == 'off'`), so the exact raw
  generated ids (prose + XML markup as the model emitted them) splice back at the assistant
  content position and extend the cached prefix through the tool call. Qwen3 non-think
  generation prompts append a think scaffold (`\n\n`) that history rendering omits, so raw ids
  cannot splice safely/beneficially (same blocker as round-132 Qwen3 finding).
- **Record** (`maybe_record_tool_history`, `server.rs:1968`): on tool-active, non-thinking,
  `n==1`, image-free, stop-string-free responses that parse into tool calls; key is canonical
  `(content, ordered calls[name, canonical arguments])` (call ids ignored — template never
  renders them); ids from `derive_content_ids(tok, tokens, text, "stop")` (exact raw decode, or
  EOS/EOT tail); for streamed responses the streamed parser call names must equal the non-stream
  parse. Plain prose replies inside tool-active requests are recorded in the plain history too
  (`record_plain_history`; `history_ok` no longer excludes `tools_on` — a response that parsed
  into `tool_calls` is not recorded as plain content).
- **Replay** (`sanitize_tool_history`, `server.rs:1896`): assistant messages with non-empty
  `tool_calls`, not the final message, no images, recorded key match → content replaced by a
  unique PUA sentinel (`U+E000 DSHTOOL{nonce}_{k} U+E001`, collision-checked against every field
  of every message including plain-history sentinels), `tool_calls` cleared, override appends
  recorded ids. Applies both before the last user and after it — the common tool-result
  follow-up `[user, assistant(tool_calls), tool]` has the call after the last user, and replaying
  raw generated markup there is the main win. Not-final-message only (a trailing assistant call
  is a continuation shape).
- **Safety:** caller-edited content/arguments/order/name or different call order never match
  (key); ids only ever replay for a response we generated for that exact semantic turn.
  Order-safety (`tool_history_order_safe`, `server.rs:1863`): clearing `tool_calls` changes the
  Qwen4 template's tool-result sorting only when all following contiguous `tool` messages
  resolve to call ids AND their matched positions are not non-decreasing; that case is skipped.
  Unresolvable/missing ids or already-ordered results keep the original order in both cases.
- Tests: `tool_history_keys_match_response_and_echoed_request` (JSON + XML + call-order/edited
  args negatives + call-id independence), `tool_history_sanitize_rewrites_matching_tool_turns_with_sentinels`
  (rewrite, edited negatives, tool-result follow-up rewrite, final-message skip, sentinel
  collision nonce increment, disabled no-op), `tool_history_order_safe_matches_qwen4_tool_result_reordering`.

### Think-enabled plain turns — BLOCKED (unsafe; not implemented)

Concrete blocker: no template replays raw thinking text in place. Qwen3 history rendering strips
`...` reasoning and re-renders `assistant\n` + answer content without the generation-time
`\n\n` think scaffold, so raw reasoning tokens are not part of the replayed assistant turn.
Qwen4 effort-high generation prompt ends `assistant\n` + `` and the generated raw text is
`reasoning +  réponse + content`; history rendering always inserts `assistant\n` + ` r` before
reasoning/content and only accepts a separate `reasoning_content` field (which this API never
returns/accepts). Splicing raw ids at the content position would duplicate/relocate the think
close and corrupt the prompt; recording only the answer suffix cannot match the generation
prefix either. Therefore think turns stay excluded (`!think` gate on both record and the use of
tool history) — existing plain/tool history is unchanged for think requests.

### Measurement — not done (HALT)

`r133_serve_qwen4_live.py` is ready (not run): 3-turn weather tool conversation on
`S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (Qwen4, XML tools,
effort off), history ON (`INF_TOKEN_HISTORY_DEBUG=1`) vs OFF (`INF_TOKEN_HISTORY=0`), recording
cached/prompt/new per turn and asserting identical answers, `[history] record tool` +
`[history] tool sanitize` lines, plus Qwen4 required/named/auto/none enforcement (non-stream +
stream). Expected if raw generated XML/prose differs from the template rendering: ON cached >
OFF on the tool-result follow-up and later turns; if the generation is byte-canonical the delta
is 0 (same canonical caveat as plain history).

## 5. Femto GPU replay bug — DONE in `session.rs` (compiled); root rerun pending

Lead's live finding: `INF_FEMTO_GPU=1 serve` repeated identical chat reused cached KV via
`set_pos(reuse)` but the GPU femto forward's per-slot K/V + short-conv state is not restored by
`set_pos` (its `set_pos(pos != gpu.pos())` resets the GPU state; `supports_state_snapshot()` is
`false` when GPU). With `reuse = prompt.len()-1` on an identical repeat, `set_pos(reuse)` reset
the state and only the last token was prefilled → wrong greedy output (`The user asks
"And France` → `The user asks: "What`).

Fix (`session.rs:1534–1550`): `no_rewind_state = matches!(arch, "inkling2_loop" | "inkling2")
&& !runner.supports_state_snapshot()`; when true force `reuse = 0` → existing path does
`runner.reset()`, clears `kv_tokens`, full prefill, `cached_tokens = 0`. CPU femto
(`supports_state_snapshot() == true`, snapshot/hybrid path) and all other engines keep their
existing reuse behavior. No dedicated unit test; compiled into `inferdna2_r133.exe`; root's
`r133_femto_serve.py` rerun pending.

## 400 / behavior matrix (code state)

| Request | Result |
|---|---|
| chat/completions `n` 1..=8 (stream + non-stream) | 200; `n=1` legacy chunk shape; `n>1` per-choice indexed chunks + final `choices:[]` usage chunk |
| invalid `n` (0, >8, non-int, string, float) | 400 `n must be an integer between 1 and 8` |
| chat `stream:true` + tools + `logprobs` | **400** unchanged (`logprobs is not supported with tools and stream=true ...`) |
| `response_format` json_object/json_schema + `logprobs` (stream+non-stream) | **400** unchanged |
| constrained + tools | **400** unchanged (unless `tool_choice:"none"`) |
| speculative decoding + `logprobs` / constrained | existing session error unchanged (500 / SSE error) |
| completions `echo:true` + `logprobs`/`top_logprobs` | **400** new (`echo is not supported together with logprobs ...`) |
| completions `echo:true` + `logprobs:0`/false | 200 (echo on, logprobs off) |
| `tool_choice:"required"` / named without tools or unknown name | **400** unchanged |
| enforced tool_choice not satisfied after 3 attempts | non-stream **500** JSON error; stream HTTP 200 + SSE error event + `[DONE]` |
| `tool_choice` auto/absent/`none` | unchanged behavior/prompt (all tools / no tools); no retries |
| `n=1` stream chat/tools/completions | unchanged chunk shape/order and usage placement |

## Resume checklist (when allowed)

1. `cargo test --release --workspace` (tree quiet) — expect serve 84+ tests incl. 9 new ones
   (total 10 added: `parse_n`, muli-choice helpers, `usage_of_many`, `check_tool_choice`,
   directives, directive append, buffered replay, tool keys, tool sanitize, order-safety).
2. Rebuild `target/release/inferdna2.exe` (or use `inferdna2_r133.exe`) and run
   `INF_LIVE_EXE=... python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r133_serve_live.py`
   (Qwen3: n>1 chat/completions, logprobs, tools, invalid n, required/named/auto/none, failure
   500/SSE, echo matrix, 400s). Fixes since run 1: bad `tokens` check removed; `forced_tools`
   named filtering added.
3. Qwen4: `python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r133_serve_qwen4_live.py`
   (tool history ON/OFF cached numbers + Qwen4 XML enforcement).
4. Root rerun of `r133_femto_serve.py` with `INF_FEMTO_GPU=1`: repeated identical request should
   now show `cached_tokens=0` and identical output; CPU femto unchanged.
5. Docs (`OPERATIONS.md`/`STATUS.md`) still list n>1 stream 400, tool_choice not enforced,
   echo/prompt logprobs, token-id history limits: lead must update (not in my write scope).

## Live artifacts

- `r133_serve_chat_n2_sse.txt` — full chat n=2 greedy SSE trace (21 chunks + `[DONE]`).
- `r133_serve_live_serve.err` — server stderr for that run (non-stream + stream `[n=2]` lines).
- `r133_serve_live.log` / `r133_serve_live_stdout.log` — run-1 log and harness bug traceback
  (`KeyError: 'tokens'` in the script's extra check, after parity checks passed).
- `r133_serve_tests.log` — 84 passed / 0 failed / 1 ignored doctest.
- `r133_serve_build.log` — final `Finished release` (20:24:38).
