# Round 127 handoff — serving polish (streaming tools + logit_bias); Qwen4 validation blocked by VRAM

Follow-up to round 126 (`da14247`). This round was a short serving-focused
round because the Qwen4 GPU path could not allocate while desktop/game apps
held VRAM (`vkAllocateMemory` failed even at `--ctx 512`; retried twice).

## What landed

### 1. Streaming tool calls (`stream:true` + active `tools`)

Previously 400 with tools; now supported **buffered** in
`crates/inferdna2-serve/src/server.rs` (`handle_chat_tool_stream` +
`chat_buffered_stream_chunks`):

- Tool-active stream requests discard token deltas while generating, parse
  `<tool_call>` with the existing parser at `Done(r)`, then emit:
  1. role chunk `delta:{"role":"assistant","content":null}`;
  2. one `delta.tool_calls` chunk per call:
     `{"index":i,"id":"call_<hex>","type":"function","function":{"name":…, "arguments":"<json string>"}}`;
  3. finish chunk `delta:{}`, `finish_reason:"tool_calls"`, `usage`;
  4. `data: [DONE]`.
- Raw `<tool_call>` markup never reaches the wire.
- Plain content (no parsed calls): role chunk + one content delta with the
  whole `r.text` (byte-identical to non-stream content) + original finish
  reason (`stop`/`length`) + usage + `[DONE]`.
- Error while buffering: SSE `{"error":{...}}` event + `[DONE]` (no finish
  chunk; no leaked text); head is already 200 like existing streaming errors.
- Unchanged: no-tools streaming (real per-token deltas), `tool_choice:"none"`
  (normal stream), `json_object`+tools (400), `logprobs`+stream (400),
  non-stream tools (round 126).
- Limits: **buffered** — first chunk arrives only after full generation;
  tool calls aren't incremental; plain tools+stream is one content delta;
  `finish_reason` for parsed calls is always `tool_calls` even on `length`;
  malformed markup falls back to plain content.

Live Qwen3-0.6B Q4 (own server child; `gpu_lock.py 600`):
- weather + `stream:true` -> 3 events: role chunk; tool call
  `get_weather` `{"city":"Paris"}` (`call_0006635e0d12895d0000`); finish
  `tool_calls` + usage (148 prompt / 19 completion / 167 total); `[DONE]`; no
  markup in SSE.
- plain prompt "Reply with exactly: hello" + tools + stream -> role chunk,
  content `"Hello! Let me know if there's anything you need."`, finish `stop`,
  usage; equal to non-stream content.
- no-tools stream -> 32 events = role + 30 real content deltas + finish +
  usage + `[DONE]`.
- stream + tools + `json_object` -> 400.
- stream + tools + `tool_choice:"none"` -> normal real-token stream (30 deltas).

### 2. `logit_bias`

- `crates/inferdna2-serve/src/session.rs`: `GenParams.logit_bias:
  Vec<(u32, f32)>`; `pub fn apply_logit_bias(logits, bias)` adds each entry to
  the raw logits in place (unknown ids ignored); applied at the start of every
  baseline decode step before `logprobs`, JSON-constraint mask and sampling;
  rejected when speculative decoding is active
  (`logit_bias is not supported with speculative decoding; run with --spec off`).
- `crates/inferdna2-serve/src/server.rs`: `parse_logit_bias(&Value)` accepts
  object mapping token-id strings to numbers in `-100..=100`; absent/null/`{}`
  => empty; bad key (non-u32), non-number, out-of-range => 400. Wired into
  `build_params` for chat and completions.
- Live Qwen3-0.6B Q4 (token 59604 = `"Paris"`, 12095 = `" Paris"`):
  - baseline chat `"The capital of France is **Paris**"`;
  - ban both (`{"59604": -100, "12095": -100}`) -> `"The capital of France is
    **Borde"` (diverges);
  - boost `{"59604": 100}` -> `"ParisParisParisParisParisParisParisParis"`;
  - completions baseline `" Paris. The capital of France is also"`; ban both ->
    `"...? A) Rome B) Rome"`;
  - `stream:true` + ban -> SSE content `"The capital of France is **Borde"`,
    finish `length`, 10 events, `[DONE]`;
  - `logprobs:true, top_logprobs:3` + ban -> 200, content `"**Borde"`, 8
    logprob entries, first token `"The"`;
  - 5 invalid `logit_bias` shapes (`"abc"`, 101, -101, `"1"`, array) -> 400;
    `logit_bias:null` -> normal 200.
- Notes: bias is applied before raw-logit log-softmax so logprobs reflect the
  biased distribution; works with `json_object`/`tools`; `--spec` active
  rejects (500); CLI has no flag (API only).
- Unit tests: `parse_logit_bias_accepts_and_validates` (server) and
  `logit_bias_adds_in_place_and_ignores_unknown_ids` (session).

## Not done / blocked

- **Qwen4 rows 4096/8k A/B + 16k/32k e2e:** NOT run. Qwen4 GPU init failed
  `vkAllocateMemory failed (size=11408 bytes...)` twice on a tiny probe
  (`--ctx 512`) and on the 4096 A/B attempt (6 retries all CPU fallback);
  desktop Chrome/Steam/Guild Wars 2 were holding VRAM. Row kernel remains
  default OFF; 2058 A/B from r126 stands (52,134→50,905 ms, decode
  30.1→29.4 ms).
- **Prefetch longer-trace/held-out follow-up (partial salvage):** 64-slot
  cache failed allocation under VRAM pressure and auto-shrank; three
  **160-decode-token** traces at 52/51 slots/layer were captured and replayed
  with the verified r126 script (the unverified rewrite was reverted; WIP
  patch saved under `scan_work/`). At default full contention, xlayer_all/N8
  admits 2.25–2.56 / 1.73–1.94 / 3.08–3.34 per tok at 61.9–63.0 / 61.6–62.0 /
  55.6–56.0% precision → **+0.146–0.179 / +0.109–0.129 / +0.094–0.118 ms/tok**
  (half-contention +0.23–0.40; zero +0.76–1.29; raw useful precision
  42.1/36.0/35.5%). Sign flips vs r126 (−0.15), but correct/tok 1.1–1.9 (<2)
  and realized <+0.5 ms/tok, LOO + reduced cache → **still TUNE / do not
  wire** (`tools/ref/prefetch_replay.md` §11).
- No new Qwen4 `dsh web`/process-kill issues: this round only touched own
  server child PIDs via `Popen.terminate()`.

## Tests / build

- `cargo test --release --workspace`: exit 0 — engine **61 passed + 19
  ignored**, gguf 10, model 3, **serve 37** (30 r126 + 5 streaming + 2
  logit_bias), tokenizer 7; **118 passed / 19 ignored**. Log
  `tools/ref/r127_tests.txt`.
- `cargo build --release`: green; log `tools/ref/r127_build.txt`.
- Live: `tools/ref/scan_work/r127_tools_stream_live.py` (log `r127_live.log`)
  and `r127_logit_bias_live.py` (log `r127_logit_live.log`).

## Files changed

- `crates/inferdna2-serve/src/server.rs` — buffered tool SSE + `logit_bias`
  parse/build; +5 streaming-tool tests, +1 parse_logit_bias test.
- `crates/inferdna2-serve/src/session.rs` — `GenParams.logit_bias`,
  `apply_logit_bias`, spec rejection; +1 test.
- Docs: README, STATUS, OPERATIONS, ARCHITECTURE, PLAN, qwen3, qwen4, ROUNDS,
  tools/ref README, this handoff.
- Scratch (ignored): `tools/ref/scan_work/r127_*`, `tools/ref/r127_*`.

## Next

1. **Qwen4 rows 4096/8k A/B + 16k/32k e2e** when GPU is free (blocked only by
   VRAM); decide rows default; batched prefill B=16 still top perf item.
2. Serving: `json_schema`/tool-call grammar, incremental tool-call deltas,
   `tool_choice` enforcement, token-id history.
3. Prefetch: longer multi-prompt trace/held-out evaluation when GPU free.
4. Femto engine wiring; Muse GPU verify.
