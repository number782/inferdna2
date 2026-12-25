# Round 134 — Serving: prompt-position logprobs, think-turn history, donor cost (task-36)

Owner: `serving`. Repo `S:\work\inf`, base HEAD `9936388` (main). No commits, no docs edits.
Files changed (only these; `json_grammar.rs` / `Cargo.*` are other agents' concurrent work):

- `crates/inferdna2-serve/src/session.rs` — `GenParams::prompt_logprobs`, `GenResult::prompt_logprobs`,
  `prompt_token_logprob`, forced token-by-token prompt replay in `generate_capture` (+ `generate_with_prompt_logprobs`),
  session math unit test.
- `crates/inferdna2-serve/src/server.rs` — `Event::PromptLogprobs`, echo+logprobs response builders and
  non-stream/stream emission, `think_history` map, think-turn record/sanitize/fallback, tests; kept 400 matrix.
- `crates/inferdna2-serve/src/history.rs` — `sanitize_messages_allow_think`, `think_history_answer`,
  `think_template_compatible`, think-history tests.
- Scratch (`tools/ref` is gitignored): `r134_serve_live.py` (Qwen3: prompt logprobs + think history),
  `r134_serve_donor.py` (Qwen4: donor snapshot restore/copy measurement + echo parity),
  updated `r133_serve_live.py` §18 (old echo+logprobs 400 expectation replaced with 200/prompt-logprobs shape),
  `r134_gguf_template.py` + `r134_tmpl_qwen3.txt` / `r134_tmpl_qwen3_30b.txt` / `r134_tmpl_qwen4.txt` /
  `r134_tmpl_qwen35_4b.txt`, logs `r134_serve_*.log`, `r134_serve_*.err`.

## Status summary

| Item | Status | Evidence |
|---|---|---|
| A. Prompt-position logprobs for completions `echo:true` + `logprobs`/`top_logprobs` | **DONE (code + unit tests + live Qwen3/Qwen4)** | `cargo test --release -p inferdna2-serve` 116 passed / 0 failed; `r134_serve_live.py` A1–A9 PASS; `r134_serve_donor.py` Qwen4 echo parity PASS |
| B. Think-turn raw full-turn token history | **DONE for Qwen3/Qwen3-MoE thinking turns + canonical fallback + live; Qwen4 effort-high and Qwen3.5 blocked by template evidence (below)** | unit tests + `r134_serve_live.py` B ON/OFF PASS (ON cached 168 vs OFF 22; replay + fallback) |
| C. Donor snapshot sharing decision | **MEASURED; NOT WORTH IT (no code)** | `r134_serve_donor.py` PASS: 9 restores, median 14.8 ms / 63.9 MiB (~4.5 GB/s), 4.4% of median full-reuse wall, 0.6–1.3% of cold/turn-2 wall; rest of request is prefill/generation |
| Kept 400 matrix / unchanged paths | **DONE** | constrained+logprobs 400, chat tools+stream+logprobs 400, echo:false+logprobs generated-only, echo+logprobs:0 off, chat untouched |

Tests (non-GPU, full shared tree at 23:47):
- `cargo test --release -p inferdna2-serve` → **116 passed, 0 failed, 0 ignored** (1 ignored doctest), exit 0 (`r134_serve_tests10.log`).
- `cargo test --release --workspace` → **exit 0**: engine 62 passed/25 ignored, gguf 10, model 3, serve 116, tokenizer 11; doc-tests ok (`r134_serve_workspace_tests3.log`).
  (Note: an earlier snapshot of the shared tree at 23:11 had 6 failing `json_grammar` tests from the schema agent's WIP; they were fixed by the schema agent and the final runs above are green.)
- r134 binary: `cargo rustc --release -p inferdna2-cli --bin inferdna2 -- -o target\release\inferdna2_r134.exe` → `target\release\inferdna2_r134.exe` (10,567,680 bytes, 23:20:23); `target\release\inferdna2.exe` not overwritten by me (`r134_serve_build2.log`).

---

## A. Prompt-position logprobs for completions `echo:true` + `logprobs`

### Feasibility (validated in code; live parity numbers below when GPU free)

`Runner::decode_token(tok)` + `runner.logits()` works for every backend variant (`Runner` dispatch:
Dense/MoE/Qwen35/Qwen35Moe/MuseCpu/Qwen4/FemtoCpu), so the session can run the prompt
token-by-token and capture logits after each prompt token. Batched prefill (`chunk`/`batch`)
only exposes the final position's logits (Qwen4 explicitly skips the 248k-head for non-final
prompt tokens), so prompt-position logprobs require this replay. The hypothesis is:

- prompt token `0` has no preceding context → **`null`** logprob;
- prompt token `j >= 1` → `logprob = log_softmax(logits after prompt[j-1])[prompt[j]]`
  (`f64` logsumexp, stored `f32`, same as generated entries); `top_logprobs` from the same
  vector (`top_n = GenParams::top_logprobs`, ascending `top_n` as today);
- the logits after the final prompt token drive generation exactly like a normal prefill
  (the replay loop's last `runner.logits()` becomes `logits` for the baseline loop);
- `TOKEN 0` entry text is still the decoded token text, and `token_logprobs[0]` /
  `top_logprobs[0]` are `null`, so all three parallel arrays are 1:1 with `tokens`
  (`prompt_tokens + completion_tokens` entries).

This is real model scoring, not fabricated: `prompt_token_logprob` (session.rs:233) reuses
`log_softmax_topk`; no prompt-position values are synthesized. `logit_bias` is a decoding-time
reweighting and is applied only to the generated-token loop (as today, after prompt logprobs
are captured); prompt-position logprobs are raw model log-softmax. Speculative decoding +
`logprobs`/`prompt_logprobs` stays rejected by the session (existing error), constrained
JSON + logprobs stays 400 at the HTTP layer, and `LogitBias`+spec unchanged. `n>1` replays
the prompt per choice (correct, cost `n × prompt`).

### Forced full replay / cost (session.rs:1612–1874)

When `GenParams::prompt_logprobs` is set (`echo && params.logprobs` in `handle_completions`):

- `reuse = 0` regardless of LCP / `no_rewind_state`; `runner.reset()` and draft reset run;
- the hybrid multi-track snapshot restore block is skipped (no restore);
- `snap_points` is empty (no boundary snapshots); the post-prefill snapshot save is skipped;
- the end-state snapshot save is skipped (past-prompt loop ends) — the request neither reads
  nor populates the snapshot pool;
- the prompt is replayed token-by-token: for each prompt token `t` (and the draft model, if
  attached, one `decode_token` per token) `runner.decode_token(t)` then `runner.logits()`;
  before decoding token `j` (`j>=1`) the logprob of `j` is computed from the previous step's
  logits; after the last token the logits are handed to the generation loop;
- `prefill_ms` measures the replay; `cached_tokens = 0`, `prefill_tokens = prompt.len()`.

Cost is therefore `prompt_len` single-token decode steps instead of one batched prefill (and
it also forgoes cross-turn snapshot/KV reuse). This is the price of honest prompt logprobs
with the current engine API (no engine edits in scope); `echo:false` + logprobs still uses the
normal fast prefill/reuse path. Measured (Qwen3-0.6B, 44-token prompt; `r134_serve_live.log`):
baseline `echo:false` server prompt time **28 ms** vs echo+logprobs **278 ms** (~9.9× prompt,
token replay ≈ decode speed; 272–278 ms over runs); wall 53 ms vs 303 ms (5.7×, includes
generation and HTTP). On a 5-token prompt it is 20 vs 28 ms prompt.

### Parity criterion vs normal prefill (Qwen3-0.6B + Qwen4)

What "parity" can and cannot mean here: token-by-token replay and batched prefill use
different numeric accumulation paths (different GEMM/attention batch shapes; Qwen3 dense
`prefill_chunk` vs `decode_token`; Qwen4 layer-major batch vs single-token step). They are
**not bit-identical**, so a sound criterion is:

1. **Greedy parity**: identical generated token ids and text between echo+logprobs (replay)
   and normal prefill (`echo:false`). ASSERTED.
2. **Top-1 parity**: at every generated step the highest-probability alternative matches
   (token text and logprob within a bounded numeric drift). ASSERTED.
3. **Bounded logprob drift**: generated-token logprobs differ only by the numeric path
   difference. Probed on Qwen3-0.6B (`r134_echo_probe.log`, `r134_echo_probe2.log`):
   - prompt `The capital of France is`, fresh server baseline (batched prefill) vs echo
     replay, 8 tokens: greedy tokens identical, top-1 identical at all 8 positions; first
     token |Δlogprob| = 0.003858, max = 0.036059 (at ` France`, top-1 margin 0.51); top-1
     tokens/margins agree (` Paris`, `.`, ` The`, ...).
   - `echo:false` after the replay (KV from replay state, `reuse=4` + single-token prefill)
     vs replay: greedy identical, max |Δ| = 0.010203; first token Δ = 0.000487. This
     isolates the residual batched-vs-single-token prefill difference.
   - prompt `The quick brown fox jumps over the lazy dog.`: greedy identical; first Δ =
     0.004342, max Δ = 0.010203 (near-tie ` fox` margin 0.02–0.03); 10-token prompt
     logprobs identical across `max_tokens` 1 vs 8 (arrays byte-equal).
   - Replay itself is deterministic: two identical echo+logprobs requests return
     byte-identical `tokens`/`token_logprobs`/`top_logprobs` (asserted in live A1 and probe).
   - Generated continuation is consistent with the replay logits that produced it: the
     prompt logprobs and generated logprobs in one response all come from the same
     token-by-token state; baseline response logprobs are consistent with its own prefill
     state. Neither is fabricated.
   Live A1 asserts greedy tokens, top-1 equality, first-token Δ ≤ 0.02, max Δ ≤ 0.05 (observed
   0.003858 / 0.036059), and replay determinism. The probe logs are the justification for
   these bounds; the bound was not loosened to hide a token/top-1 mismatch (there is none).
   Qwen4 (`r134_serve_donor.log`): short `<24 tok` prompt (token path for both) → exact
   `tokens_equal=True text_equal=True max_logprob_diff=0`; long 39-token prompt (baseline
   layer-major batch prefill vs replay) → greedy tokens/text identical, top-1 identical,
   `max_logprob_diff=0.001982`.

API validation/error behavior:

- `echo:true` + `logprobs` (number `N>=1`, or `logprobs:true`) or `top_logprobs` (which sets
  `logprobs=true` in `build_params`), non-stream or stream: **200** with prompt entries;
- `echo:true` + `logprobs:0`/false: 200, echo text prefix, `logprobs: null` (unchanged);
- `echo:false` + logprobs: unchanged, generated-token entries only (no null);
- `echo:true` without logprobs: unchanged (text prefix, `logprobs: null`);
- `response_format` json_object/json_schema + logprobs (with or without echo): **400**
  `logprobs is not supported with response_format ...` (unchanged, before echo handling);
- chat `tools` + `stream` + `logprobs`: **400** unchanged; chat endpoint unaffected;
- `--spec <non-off>` + echo+logprobs: session 500
  `logprobs are not supported with speculative decoding; run with --spec off` (existing rule;
  not a 400).

### Exact response shapes

Non-stream (`echo:true` + `logprobs:N`, `N = max(top_logprobs, 0)`; completions `logprobs:N`
sets `top_logprobs=N`; `logprobs:true` sets `top_logprobs=0`):

```json
{"id":"cmpl-…","object":"text_completion","created":…,"model":"…",
 "choices":[{"text":"<prompt_echo><generated text>","index":0,
   "logprobs":{
     "tokens":["<decoded prompt tok 0>",…,"<decoded prompt tok P-1>","<gen tok 0>",…],
     "token_logprobs":[null,<lp 1>,…,<lp P-1>,<gen lp 0>,…],
     "top_logprobs":[null,{"<alt text>":<lp>,…},…,{…},{…},…]},
   "finish_reason":"stop"|"length"}],
 "usage":{"prompt_tokens":P,"completion_tokens":G,"total_tokens":P+G,
          "prompt_tokens_details":{"cached_tokens":0}}}
```

- `tokens` = decoded prompt token ids (in prompt order) then decoded generated token ids;
  `text` remains `prompt_echo + generated` (`prompt_echo` = supplied prompt string, or
  `decode(prompt_ids)` for a token-id prompt) — exactly the old echo behavior;
- `token_logprobs` / `top_logprobs`: `null` at index 0; for `j>=1` prompt positions the
  computed prompt logprob / top-N map; generated positions exactly as before
  (`completion_logprobs_with`; `{}` top map when top=0);
- arrays lengths are all `P+G`; `tokens` length aligns with `text` tokens (for token-id
  prompts `"".join(tokens[:P]) == decode(prompt_ids)` for ordinary text tokens).

Streaming (`stream:true`, `echo:true`, logprobs), per choice `i` (choices sequential, ascending):

1. **echo chunk** (emitted as soon as the worker sends `Event::PromptLogprobs`, before any
   generated content chunk; emitted even if `prompt_echo` is empty so prompt entries are never
   lost):
   `{"text": prompt_echo, "index": i, "logprobs": {tokens:[P prompt tokens],
   token_logprobs:[null,…], top_logprobs:[null,…]}, "finish_reason": null}`
2. **content chunks** as before (`completion_stream_choice_at`): text delta + generated
   entries of tokens first visible in the chunk; empty-delta/pending behavior unchanged;
3. pending flush chunk (empty text) if any, then **finish chunk**
   `{"text":"","index":i,"logprobs":null,"finish_reason":…}` (`usage` on finish for `n=1`);
   `n>1` ends with the aggregate `choices:[]` usage chunk; `[DONE]`.
   Concatenating the echo chunk's arrays with the generated chunks' arrays reproduces the
   non-stream object 1:1 (same builder code, unit-tested).

### Unit tests added

- `session::spec_tests::prompt_token_logprob_uses_log_softmax_of_preceding_logits` — log-softmax
  value, top-N order, chosen token outside top-N, full-vocab probability sum ≈ 1, first-token
  null, entry `j` scores `prompt[j]` from logits after `prompt[j-1]`.
- `server::tests::completion_echo_logprobs_shape_first_null_and_alignment` — full echo object
  shape (`tokens`/`token_logprobs`/`top_logprobs`), first null, `{}` top=0, prompt-only echo
  payload + generated payload concatenation == non-stream.
- `server::tests::prompt_logprobs_align_checks_count_first_null_and_tokens` — defensive
  alignment check (count, first null, later `Some` with matching token id, single-token
  prompt `[null]`).
- Existing streaming/logprobs/n>1/tool tests still pass (115 total).

### Live verification (Qwen3-0.6B-Q4_K_M, `r134_serve_live.py`)

**PASS** (`r134_serve_live.log`, stdout `r134_serve_live_stdout.log`, server stderr
`r134_serve_on.err` / `r134_serve_off.err`, SSE `r134_echo_sse.txt` / `r134_echo_n2_sse.txt`;
r134 binary, server ready 1.05 s):

- A1: prompt 5 tok / gen 8 tok; echo `The capital of France is Paris. The capital of France is
  also`; 13 entries; greedy tokens equal; first-token Δ 0.003858, max Δ 0.036059; top-1 equal
  at all 8; repeat echo arrays byte-identical; wall 76 vs 84 ms.
- A2: `logprobs:1` vs `logprobs:5` → all token_logprobs identical (≤1e-6), top-1 map = top-1
  of top-5 map, maps size 1 vs 5.
- A3: `logprobs:true` (top=0) → 13 entries, `top_logprobs` `{}` everywhere except first null.
- A4: token-id prompt `[785,6722,315,9625,374]` → pieces join to `The capital of France is`,
  first null + 4 scored; single-token prompt `[6023]` (`hi`) → prompt part `[null]` + 4 gen
  entries, text `hi` + generated (`>\n<file>`).
- A5: `echo+logprobs:0` 200 logprobs null; `echo:false+logprobs` generated only (no null);
  `echo+top_logprobs:2` 200 prompt+gen with top-2 maps.
- A6: streaming n=1: echo chunk with prompt 5 entries (first null) then 8 generated chunks;
  assembled text/arrays equal non-stream; usage on finish; `[DONE]`; `r134_echo_sse.txt`.
- A7: streaming n=2: per-choice echo chunk + content chunks + finish; per-choice assembled
  equal non-stream; aggregate usage chunk (12 gen); `r134_echo_n2_sse.txt`.
- A8: `response_format` json_object + `echo` + `logprobs` → 400 (stream + non-stream);
  chat tools+stream+logprobs → 400.
- A9: 44-token prompt: server prompt time 28 ms (batched) vs 278 ms (replay), wall 53 vs
  303 ms; `cached_tokens=0` asserted.
- `r133_serve_live.py` (updated §18) rerun with the r134 binary:
  **ALL ROUND-133 SERVE LIVE ASSERTIONS PASSED** (`r133_serve_live_r134rerun.log`); §18 now
  asserts echo+logprobs 200 (prompt+generated arrays, first null, stream+non-stream),
  echo+top_logprobs 200, echo+logprobs:0 allowed, echo:false+logprobs unchanged; §19 400
  matrix kept. (First attempt failed in the script itself because the stream payload was
  parsed with `post_json`; fixed to use `post_stream` in §18 and rerun.)

---

## B. Think-turn token history

### What exists before round 134

`history_ok = !think && …` and `tool_history_ok = tools_on && !think && …` excluded every
thinking request from both token-id maps; `sanitize_messages` also skips assistant contents
containing ``/``. Round 133 report said think turns were blocked without inspecting the
actual Qwen3 template render path end-to-end.

### Template inspection (evidence files)

`r134_gguf_template.py` extracts `tokenizer.chat_template` from GGUF metadata (CPU/file only):

- **Qwen3-0.6B** → `r134_tmpl_qwen3.txt` (4,906 chars). **Qwen3-30B-A3B** →
  `r134_tmpl_qwen3_30b.txt`: **byte-identical** (`identical: True`).
  - Generation prompt (`add_generation_prompt`): `<|im_start|>assistant\n`, and if
    `enable_thinking is false` it appends `\n\n\n`; with `enable_thinking=true` the prompt
    ends exactly at `<|im_start|>assistant\n` (no scaffold).
  - Assistant history for `loop.index0 <= last_query_index` (all ordinary history before the
    last user): `assistant\n` + `content`, where
    `content = m_content.split('')[last].lstrip('\n')` and `reasoning_content` comes from the
    part before the first `..` — i.e. **reasoning is stripped from history**, and the
    template calls Python `str.split` on any assistant content containing ``.
  - Because the template uses `m_content.split(...)`, and `render_chat_template` only installs
    `py_compat_method` (Python string methods) when `tool_mode` is true (tools supplied or
    tool messages present), plain non-tool Qwen3 chat with think-tagged assistant history
    currently fails at render: `chat template render error: unknown method: string has no
    method named split`. Verified in unit test (line 48 of the template). Tool-mode renders
    work and strip reasoning (tested vs fallback).
- **Qwen4-35B-A3B** (`S:\qwen4\qwen4-35b-iq3\…-00001-of-00002.gguf`) → `r134_tmpl_qwen4.txt`.
  `enable_thinking` / `reasoning_effort` default: `think=false` → effort `off`;
  `think=true` → effort `high` (`reasoning_effort` is not injected by
  `chat_template_context`). History assistant emits
  `<|im_start|>assistant\n thinking` + `think_completion` + content, where with no
  `reasoning_content`/`reasoning` message field `think_completion = ' réponse'` for high
  effort (and `''` with `effort=off and not reasoning`, which is why r133's effort-off tool
  history worked). The high-effort generation prompt ends `<|im_start|>assistant\n` + ` `.
  Raw generation is `reasoning +  réponse + content`, so history inserts a fixed
  ` réponse` **before** content while the generation KV has reasoning then ` réponse`. A
  content-position raw splice would produce `… réponse` + `reasoning +  réponse + content`
  (duplicate close, reasoning after it), never the generation prefix. Replaying would need
  the template's `reasoning_content` field (not in `ChatMessage`/tokenizer `Msg`/API) or a
  template change — **blocked; Qwen4 think stays excluded** (effort-off plain/tool history
  unchanged).
- **Qwen3.5-4B** (`S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf`) → `r134_tmpl_qwen35_4b.txt`
  (inspected for completeness; not enabled). With thinking enabled the generation prompt ends
  `assistant\n` + `\n`; history before the last user renders `assistant\n` + trimmed answer
  (reasoning stripped). Raw ids at the content position would omit the generation-time
  `` + newline prefix, so the previous KV prefix is not reproduced (it could be reproduced
  by recording the post-header prompt suffix and prepending it to the raw ids, which is
  template-specific and not implemented/validated — Qwen3.5 stays excluded; qwen35 agent is
  in a separate worktree).

### Implemented: Qwen3/Qwen3-MoE thinking-turn raw full-turn history

For Qwen3 thinking turns the generation prefix ends at the assistant header (no scaffold),
and history renders `assistant\n` + content. Recording the **raw full-turn generated ids**
(reasoning + close + answer; `derive_content_ids` on `r.tokens`/`r.text`) and replaying them
at the assistant content position makes the history span `assistant\n` + raw generated ids =
the exact previous prompt + generated tokens, so cached prefix reuse extends through the
entire hidden reasoning turn. The template's `<|im_end|>\n` follows and is prefilled normally.

- `Shared::think_history: Arc<TokenHistory>` (server.rs:313): separate map (key = full raw
  generated text including think tags), enabled only when
  `arch.starts_with("qwen3")` **and** `history::think_template_compatible(&tok)` passes.
  `think_template_compatible` (history.rs:416) behaviorally renders: (1) think=true
  generation prompt must end `<|im_start|>assistant\n`; (2) in tool mode (so Python methods
  are enabled) a synthetic think-tagged history message must render `assistant\nanswer` with
  the raw `reasoning` absent and a think-enabled generation prompt still ending at the
  header. Any error/mismatch disables the map (canonical fallback remains). Gated by
  `INF_TOKEN_HISTORY` cap (`0` disables) like the other maps.
- **Record** (`maybe_record_think_history`, server.rs:2168): only `think` requests, no tools,
  `n==1`, no images, empty stop strings, non-empty text; records `derive_content_ids(...)`
  under `r.text` (the exactly returned content string) — raw ids include hidden reasoning.
  Debug: `[history] record think: ids=… reencode=… equal=… content=…` with
  `INF_TOKEN_HISTORY_DEBUG=1`. Recorded for non-stream and streaming plain chat (non-stream
  loop + n=1 stream path); `n>1`/tool requests are excluded.
- **Replay** (`sanitize_think_history`, server.rs:2197; `TokenHistory::sanitize_messages_allow_think`,
  history.rs:223): only when the current request has `think=true`, no tools, no images, and
  the rendered messages contain assistant messages before the last user whose content
  exactly matches a recorded think turn (no trim requirement; content may contain think
  tags), no tool_calls/images. Those messages' content is replaced by a unique PUA sentinel
  (`\u{E000}DSHTOK{nonce}_{k}\u{E001}`, collision-checked against all message fields incl.
  plain-history sentinels) and the raw ids are appended to `encode_with_overrides` overrides.
  Template renders `assistant\n` + sentinel; override inserts raw ids. A request that
  switches `enable_thinking` off does **not** replay think history (canonical stripped
  history, below). Plain and tool history maps are unchanged and still applied first.
- **Unmatched-think fallback** (`normalize_unmatched_think_history`, server.rs:2225): because
  the plain Qwen3 template render errors on `split` for non-tool think-tagged history, any
  assistant history message before the last user that still contains a close tag after
  replay is rewritten to the answer the template's history branch would have rendered
  (`think_history_answer`: text after the last ``, leading `\n` stripped; history.rs:396).
  This makes non-replayed thinking history (history disabled/restart/edited content, and
  think=false follow-ups) render canonically instead of 500. Skipped in template tool mode
  (tools supplied / tool messages/tool_calls present), where minijinja's Python methods work
  natively. Trailing assistant think messages after the last user are left untouched
  (pre-existing continuation-template limitation; the scaffold branch cannot be reproduced
  by a content rewrite).
- **Semantics/limits (documented deliberately):** replaying raw full-turn ids makes history
  include the hidden reasoning tokens where the Qwen3 template would normally strip them
  (equivalent to preserving the exact assistant turn that was generated and returned as
  `content`). This is the mechanism that yields prefix reuse; it is gated to exact echoed
  content, thinking requests, no tools/images/stops, single choice. It changes prompt tokens
  vs a canonical stripped render; a cold/edited/unrecorded conversation falls back to the
  canonical stripped prompt, and a `think=false` follow-up does not replay. Qwen4 high-effort
  / Qwen3.5 remain excluded (template blockers above).

### Unit tests added

- `history::tests::sanitize_allow_think_replays_full_think_turn_only_for_think_map` —
  plain map skips think-tagged content; think map rewrites only pre-last-user assistant
  messages; trailing assistant untouched; exact match incl. untrimmed content; whitespace
  rules for plain map intact.
- `history::tests::qwen3_think_history_extends_prefix_through_raw_reasoning` — with the real
  Qwen3-0.6B tokenizer: think generation prompt ends at the header; raw ids derive from the
  full turn; canonical (fallback-normalized) history strips reasoning and cannot reuse the
  prefix; sentinel + override prompt **starts with** `prompt1_ids + raw_ids`; suffix after
  the replayed turn is the normal `<|im_end|>\n…` remainder; plain map never splits it.
- `history::tests::qwen3_think_fallback_matches_tool_mode_canonical_history` — raw think
  history currently errors with `split`; tool-mode template renders `assistant\nanswer` and
  strips reasoning; fallback normalization produces the same assistant span/user turn;
  `think_history_answer` edge cases (no close, multiple closes, leading newlines);
  `think_template_compatible(&tok)` is true for the stock Qwen3 template.
- Recording/sanitize wiring and fallback are exercised live (`r134_serve_live.py` §B).

### Live verification

**PASS** (`r134_serve_live.log` B ON / B OFF sections; prompts probed in
`r134_think_probe.log`):

- Prompt `What is 2 + 2? Answer with the number only.` (Qwen3-0.6B, think=true): turn1
  prompt=22, gen=146, finish=stop, content has `\n...\n\n4` (closed think block; `17 * 23`
  did not close within 420 tokens — `r134_think_probe_run.log`).
- ON server (`INF_TOKEN_HISTORY_DEBUG=1`): turn2 with echoed think content (3 messages):
  prompt=188, **cached=168**, gen=24. 168 = prompt1 22 + generated 146: the entire hidden
  reasoning turn is reused (`expect_min=22+146` asserted). Debug lines:
  `[history] record think: ids=146 reencode=146 equal=true`, `[history] sanitize:
  overrides=1`, `[history] think sanitize: enabled=true total_overrides=1`.
- ON edited content (`content + " (edited)"`): prompt=46, cached=22, 200 — no raw replay,
  canonical fallback applies (think sanitize total_overrides=0).
- ON think=false follow-up after the think turn: prompt=47, cached=23, 200, answer `8` —
  think replay skipped, fallback strips reasoning to canonical history.
- OFF server (`INF_TOKEN_HISTORY=0`): same turn2 → prompt=43, **cached=22**, 200; fallback
  normalizes the think content (previously this would hit the `split` render error); no
  `[history]` debug lines. ON cached 168 > OFF cached 22; ON prompt 188 vs OFF 43 because
  ON replays the reasoning in history and OFF strips it. Turn2 answers:
  ON `\nOkay, so the user wants me to double...` vs OFF `\nOkay, let's see. The user first
  asked...` (prompt histories differ by design; both 200).
- Note: the unit test proves the raw-id prefix identity on the real template; live proves
  `cached_tokens` gains the full 146-token think turn on the server path.

---

## C. Donor snapshot sharing decision

Multi-track snapshot reuse is already implemented: a serialized full-state snapshot
(`runner.snapshot_state()`, byte blob) is stored in the session pool keyed by token prefix,
and a later request restores the longest matching snapshot (`runner.restore_state`) instead
of re-prefilling. "Donor-slot sharing" (llama.cpp PR #32358 style) would avoid a state copy
by letting a new request run in/on a donor slot's live KV. In our single-session,
single-flight runner a restore is a plain byte copy into the active runner; the relevant
question is whether that copy (or snapshot save) is material.

Measurement: `r134_serve_donor.py` — Qwen4-35B-A3B, `--ctx 1024` (snapshots ~66 MiB same as
r118/r120), `INF_SNAP_DEBUG=1`; long prompts A/B (~62 tok), repeated A/B (track switch),
follow-up turn-2 on both tracks and repeated turn-2. Parses `[snap] restore pos=… X ms
(N bytes; K tracked)`, `[snap] prefill save`, `[snap] end save` and `[serve] chat` prompt/gen
ms; repeats are A1,B1,A2,B2,A3,B3,A_t2,B_t2,A_t2_repeat,B_t2_repeat.

**Measurement (PASS, `r134_serve_donor.log` / `r134_serve_donor_res.json`; Qwen4 server ready
48.6 s, parity server 12.0 s):**

| request | prompt | cached | new | gen | wall | notes |
|---|---|---|---|---|---|---|
| A1 (cold) | 62 | 0 | 62 | 7 | 2656 ms | prefill 2291 ms; `Paris, Berlin, Rome, Madrid` |
| B1 (cold, other track) | 62 | 16 | 46 | 8 | 1808 ms | restored A boundary snapshot pos=16 (14.5 ms, 63.3 MiB, 6 tracked); prefill 1436 ms |
| A2 (repeat A) | 62 | 62 | 0 | 7 | 342 ms | restore pos=62, 14.7 ms, 63.9 MiB |
| B2 (repeat B) | 62 | 62 | 0 | 8 | 325 ms | restore pos=62, 14.9 ms |
| A3 (switch back A) | 62 | 62 | 0 | 7 | 306 ms | restore pos=62, 14.7 ms |
| B3 (switch back B) | 62 | 62 | 0 | 8 | 305 ms | restore pos=62, 14.7 ms |
| A_t2 (follow-up A) | 89 | 69 | 20 | 7 | 1301 ms | restore pos=69 (end snapshot), 14.8 ms; prefill 950 ms; `Madrid, Rome, Berlin, Paris` |
| B_t2 (follow-up B) | 91 | 69 | 22 | 8 | 1088 ms | restore pos=69, 15.1 ms; prefill 724 ms; `Neptune, Uranus, Saturn,` |
| A_t2 repeat | 89 | 89 | 0 | 7 | 314 ms | restore pos=89, 14.8 ms; server prompt_ms 0 |
| B_t2 repeat | 91 | 91 | 0 | 8 | 303 ms | restore pos=91, 14.8 ms; server prompt_ms 0 |

- `[snap] restore`: **n=9, median 14.8 ms (14.5–15.1), median 63.9 MiB (63.3–64.2), ~4.5 GB/s
  (4.4–4.6)**. `[snap] prefill save`: median 53.2 ms (47.5–57.2); `[snap] end save`: median
  53.1 ms (40.2–59.4).
- Server prompt ms: full-reuse (0 new tokens) = `[0,0,0,0,0,0]`; partial-reuse =
  `[2291, 1436, 950, 724]` for new tokens `[62, 46, 20, 22]`.
- Median request wall over all 10 = 334 ms; restore share of wall = 4.44 % (full-reuse
  requests are 303–342 ms, mostly 7–8 generated tokens + HTTP; the restore itself 14.5–15.1 ms
  ≈ 4.4–4.8 %). On cold/turn-2 requests (1.1–2.7 s) restore is 0.6–1.3 %.
- **Decision: donor-slot sharing NOT worth implementing** (a multi-slot architecture change
  could at best remove the ~15 ms state copy; the single-runner API still has to materialize
  state into the active runner, and cross-track prefix reuse already happens via the
  snapshot pool — B1 even reused A's boundary snapshot). Closed with numbers, **no code**.
  Snapshot save cost (~53 ms each) is part of the existing prefill/end bookkeeping and is
  unchanged by this round.

Pre-existing reference numbers (r118/r120 logs, Qwen4 ctx 1024, INF_SNAP_DEBUG): restore
~14.7–17.9 ms for ~66.4–66.9 MB; prefill save ~37–55 ms; end save ~37–55 ms; prefill of
28–53 new tokens ~0.9–1.7 s (r133 snapshot log: 46 new tokens = 1,747 ms prompt). Expected
decision: restore is a ~14–18 ms memcpy out of a 1–2 s request (<1–2%), so donor-slot
sharing is not worth a multi-slot architecture rewrite; close with numbers, **no code**.

---

## Kept/unchanged behavior matrix (HTTP)

| Request | Result |
|---|---|
| completions `echo:true` + `logprobs:N` (N>=1) / `logprobs:true` / `top_logprobs:N` | **200**; prompt entries (first null) + generated entries, arrays aligned P+G |
| completions `echo:false` + `logprobs` | **200** generated-only (unchanged) |
| completions `echo:true` + `logprobs:0`/false | **200**, echo text prefix, `logprobs:null` (unchanged) |
| completions `echo:true` (no logprobs) | **200**, old echo chunk / text, `logprobs:null` (unchanged; even if prompt echo empty, no echo chunk as before) |
| completions `echo:true` + `top_logprobs` (no `logprobs`) | **200** (top_logprobs implies logprobs in `build_params`); previously 400 |
| completions `response_format` constrained + `logprobs` (± echo) | **400** `logprobs is not supported with response_format …` (kept) |
| chat `tools` + `stream` + `logprobs` | **400** (kept) |
| chat constrained + `logprobs` | **400** (kept) |
| `--spec` non-off + logprobs/echo+logprobs | session error (500 non-stream / SSE error) as before |
| chat endpoint | unaffected by prompt logprobs (`prompt_logprobs=false`); history maps unchanged for non-think |
| `INF_TOKEN_HISTORY=0` / unknown arch | think/plain/tool history disabled, canonical prompts (think fallback still avoids the split 500) |

## Commands

```
cargo test --release -p inferdna2-serve
cargo test --release --workspace
cargo rustc --release -p inferdna2-cli --bin inferdna2 -- -o target\release\inferdna2_r134.exe

# live (each under gpu_lock, one at a time, when GPU free):
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r134_serve_live.py
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r134_serve_donor.py
INF_LIVE_EXE=target\release\inferdna2_r134.exe  (env for both scripts; default target\release\inferdna2.exe)
# rerun r133 live matrix (section 18 updated for prompt logprobs):
INF_LIVE_EXE=target\release\inferdna2_r134.exe python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r133_serve_live.py
```

## Live results

All live runs were executed with `INF_LIVE_EXE=S:\work\inf\target\release\inferdna2_r134.exe`
under `python tools\ref\scan_work\gpu_lock.py 900 -- <cmd>`, one at a time, after the GPU
window opened (Muse finished). The r133 rerun, donor and probe runs were done inside that
window and the lock was released afterwards. No other agent's processes were killed; the
r133 rerun was run before Qwen35's timing-sensitive ABBA window was announced (it completed
and released the lock); the subsequent root message to hold the GPU was honoured — no
further inferdna2 runs after that, including no re-run of donor after adding the
long-prompt `max_diff <= 0.05` assertion (the observed value from the completed run is
0.001982).

```
# Qwen3: prompt logprobs A1-A9 + think history B ON/OFF (both servers started by script)
$env:INF_LIVE_EXE='S:\work\inf\target\release\inferdna2_r134.exe'
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r134_serve_live.py
# => ALL ROUND-134 SERVE LIVE ASSERTIONS PASSED (exit 0)
# logs: r134_serve_live.log, r134_serve_live_stdout.log, r134_serve_on.err,
#       r134_serve_off.err, r134_echo_sse.txt, r134_echo_n2_sse.txt

# Qwen4: donor snapshot cost (A/B switch, turn-2) + echo parity (second server)
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r134_serve_donor.py
# => RESULT: PASS (exit 0); decision NOT WORTH IT
# logs: r134_serve_donor.log, r134_serve_donor_stdout.log, r134_serve_donor.err,
#       r134_serve_donor_res.json, r134_serve_parity.err

# r133 matrix rerun with §18 updated to prompt-logprobs behaviour
$env:INF_LIVE_TAG='r133_serve_live_r134rerun'
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r133_serve_live.py
# => ALL ROUND-133 SERVE LIVE ASSERTIONS PASSED (exit 0)
# logs: r133_serve_live_r134rerun.log, r133_serve_live_r134_stdout.log,
#       r133_serve_live_r134rerun_serve.err

# parity probes (diagnostic; not part of pass/fail acceptance)
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r134_echo_probe.py
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r134_echo_probe2.py
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r134_think_probe.py
# logs: r134_echo_probe.log, r134_echo_probe2.log, r134_think_probe.log,
#       r134_think_probe_run.log (CLI run --think: 17*23 did not close within 420 tokens)
```

### Artifacts / logs

- `r134_serve_live.log` / `r134_serve_live_stdout.log` — Qwen3 live pass log.
- `r134_serve_on.err`, `r134_serve_off.err` — Qwen3 server stderr (history debug, completion
  `[serve] completion` prompt/gen ms lines).
- `r134_echo_sse.txt`, `r134_echo_n2_sse.txt` — full echo+logprobs SSE traces (n=1, n=2).
- `r134_serve_donor.log` / `r134_serve_donor_stdout.log` / `r134_serve_donor_res.json` —
  Qwen4 donor measurement + echo parity; `r134_serve_donor.err`,
  `r134_serve_parity.err` — server stderr with `[snap]` lines.
- `r134_echo_probe.log`, `r134_echo_probe2.log` — parity probe evidence.
- `r134_think_probe.log`, `r134_think_probe_run.log` — think prompt selection evidence.
- `r133_serve_live_r134rerun.log`, `r133_serve_live_r134_stdout.log`,
  `r133_serve_live_r134rerun_serve.err` — r133 matrix rerun with updated §18.
- `r134_tmpl_qwen3.txt`, `r134_tmpl_qwen3_30b.txt`, `r134_tmpl_qwen4.txt`,
  `r134_tmpl_qwen35_4b.txt`, `r134_gguf_template.py` — template inspection evidence.
- `r134_serve_tests10.log` (serve 116), `r134_serve_workspace_tests3.log` (workspace),
  `r134_serve_build2.log` (r134 binary).

### Remaining / caveats

- Prompt-logprobs numeric parity caveat documented above (greedy/top-1 equal; logprob drift
  ≤0.036 Qwen3 / ≤0.002 Qwen4 on probed prompts; paths differ by accumulation order).
  Prompt logprobs themselves are exact model log-softmax on the replay path; not
  bit-identical to a hypothetical batched-prefill prompt-logits path (no such path exists in
  the engine API; Qwen4 skips non-final head).
- Echo+logprobs forces full replay: no KV/snapshot reuse for that request; cost measured
  (44-token Qwen3 prompt: 28 ms batched vs 278 ms replay).
- Qwen4 effort-high and Qwen3.5 think turns remain excluded (template evidence above);
  Qwen4 effort-off plain/tool history unchanged. Qwen3.5 could in principle be supported by
  also recording the post-header generation prompt suffix, but that is template-specific and
  was not implemented/validated.
- The Qwen3 template `split` failure for non-tool think-tagged history is pre-existing; the
  new fallback normalizes unmatched think content to the template's canonical answer so
  think history renders instead of 500. Trailing assistant think messages after the last
  user (continuation shape) remain subject to the pre-existing limitation.
- `r134_serve_donor.py` long-prompt `max_diff <= 0.05` assertion was added after the
  completed run (observed 0.001982).
- Shared-tree `Cargo.lock` / `crates/inferdna2-serve/Cargo.toml` / `json_grammar.rs` changes
  are other agents' work, not mine; no commits made; docs not updated (lead's scope).
