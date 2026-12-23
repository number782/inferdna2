# Round 121 handoff — non-streaming `logprobs` / `top_logprobs`

Follow-up to round 120 (`a45532d`): filled the OpenAI `logprobs` gap on chat
completions and legacy completions, without touching engine math.

## Request surface

- **Chat** (`POST /v1/chat/completions`): `logprobs: true`, optional
  `top_logprobs: 0..20` (clamped to 20). `top_logprobs > 0` implies logprobs.
- **Completions** (`POST /v1/completions`): `logprobs: N` (0 = off; N top
  alternatives per token; also accepts `true` → chosen token only).
- **Not supported:** `stream: true` + logprobs → 400 JSON error; speculative
  decoding + logprobs → generation error (`--spec off` required). If
  `--spec auto` resolves to an active spec path, the request fails with that
  message.

## Response shape

- Chat: `choices[0].logprobs = {"content":[{ "token": str, "logprob": f32,
  "bytes": null, "top_logprobs":[{ "token": str, "logprob": f32,
  "bytes": null }] }]}` — one entry per emitted token; `top_logprobs: []`
  when only `logprobs: true` was requested.
- Completions: `choices[0].logprobs = {"tokens":[str], "token_logprobs":[f32],
  "top_logprobs":[{token: logprob}]}` — the map array has one entry per token
  (empty maps when no alternatives were requested).
- Values are **raw-model-logit log-softmax** (`logit - logsumexp`), computed
  before temperature/penalties; a greedy top-1 token therefore has a negative
  logprob (not 0). `bytes` is always `null`.

## Implementation

- `session.rs`: `GenParams` adds `logprobs: bool`, `top_logprobs: usize`;
  `GenResult` adds `logprobs: Vec<TokenLogprob>`; `TokenLogprob { token,
  logprob, top: Vec<(u32, f32)> }`; helper `log_softmax_topk` (stable max/sum,
  top-N insertion sorted desc; returns `(lse, [(id, logprob)])`). Baseline loop
  computes it only when requested; records one entry per token that entered
  `generated` (stop-string trimmed tokens included; EOS/stop tokens that never
  enter `tokens` excluded). Spec-active + logprobs rejected before prefill.
- `server.rs`: `build_params` parses `logprobs` (bool or number) and
  `top_logprobs`; `chat_logprobs`/`completion_logprobs` build JSON using
  `tok.decode(&[id])`; chat/completions non-stream responses include the
  object (or `null` when off); streaming + logprobs → 400.
- `inferdna2-cli`: four `GenParams` literals updated (`..Default::default()`).
- Tests: `log_softmax_topk_orders_and_normalizes` (ties/ordering, logprob =
  logit − lse, probabilities sum to 1, `top_n=0`, overflow clamped). Serve tests
  **10 → 11**.

## Live test — Qwen4 q8, ctx 1024, real template

- Chat greedy 4 gen (`"The capital of France is"`, `logprobs:true,
  top_logprobs:3`): content `The capital of France`; logprobs `The`
  **−0.074114**, ` capital` **−6.37e-5**, ` of` **−2.15e-4**, ` France`
  **−1.19e-3**; chosen = top-1 on each; top-3 alternatives finite
  (`**`, `Paris`, ` answer`, ` Capital`, ` city`, ` is`, …).
- Chat `logprobs:true` with no `top_logprobs`: `top_logprobs: []`.
- Completions `logprobs:2`, 4 gen: `[" Paris", ".", " The", " capital"]`,
  logprobs −1.0979 / −0.4964 / −1.6099 / −0.2356, two alternatives per token
  (`","` −1.203 vs `"."` −0.496; etc.).
- `stream:true` + `logprobs:true` → **400** `logprobs is not supported with
  stream=true (use a non-streaming request)`.
- Temp 0.7 seed 7 with logprobs: returned content + logprobs; on this prompt
  chosen still top-1. (`top_logprobs` values are raw-logit; sampling uses
  temperature/penalties separately, so a low-prob chosen token would have a
  lower rank than top-1 in general.)

## Limits / not done

- Streaming logprobs not implemented (SSE `Event::Token` carries text only);
  rejected with 400.
- Speculative decoding paths don't compute per-token logprobs; rejected.
- Raw-logit logprob convention (not temperature-scaled); `bytes` always null;
  no `echo`, no prompt logprobs, no `logit_bias`.
- First-token prompt logprobs not returned (only generated tokens).
- No schema/JSON constraint yet.

## Docs

OPERATIONS (request fields, response shapes, raw-logit caveat, stream/spec
limits; not-implemented list updated), README serving paragraph, ARCHITECTURE
server section, qwen4 limitations/source, STATUS milestone 121 + row + next
steps, PLAN P3, tools/ref README, ROUNDS 121, this handoff.
`check_links.py --all`: 36 files, 0 problems.

## Tests

`cargo test --release --workspace`: engine 60 passed + 13 ignored, gguf 10,
model 3, **serve 11**, tokenizer 4 (all green). Release binary rebuilt.

## Files changed

- `crates/inferdna2-serve/src/session.rs` (types, helper, loop recording,
  logprobs rejection with spec, test)
- `crates/inferdna2-serve/src/server.rs` (params parsing, response builders,
  stream rejection)
- `crates/inferdna2-cli/src/main.rs` (GenParams literals)
- docs: `README.md`, `docs/OPERATIONS.md`, `docs/ARCHITECTURE.md`,
  `docs/STATUS.md`, `docs/MODELS/qwen4.md`, `docs/IMPLEMENTATION_PLAN.md`,
  `docs/HISTORY/ROUNDS.md`, `tools/ref/README.md`,
  `tools/ref/round121_handoff.md`
- scripts: `tools/ref/r121_docs.py`, `r121_docs2.py`; scratch
  `tools/ref/scan_work/serve121.py` + logs (ignored)

## Next

- P3: `tools`/function-calling pass-through, `response_format`/JSON mode
  (constrained decoding), token-id history for assistant-boundary multi-turn
  reuse; prompt logprobs/`echo` if needed.
- P2: Qwen4 batched prefill / row-oriented QSA attention / tiled-radix select;
  MTP vs DFlash2 after batched verify.
- P7: Magnitude-style prefetch offline replay; femto phase-2 Vulkan PTQ1_0 +
  32-wide FWHT.
